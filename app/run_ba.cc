// MIT License
//
// Copyright (c) 2026 hsiaochuan
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <glog/logging.h>
#include <pcl/console/print.h>
#include <pcl/io/ply_io.h>
#include <pcl/point_types.h>
#include <yaml-cpp/yaml.h>
#include <boost/program_options.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>

#include "ba/ba_data.h"
#include "ba/balm3.h"
#include "pgo/plane_cloud.h"
#include "pose_io.h"

namespace fs = std::filesystem;
namespace po = boost::program_options;
using namespace kuma_lio;

namespace {

struct BaParam {
    double downsample = 0.1;      // [m] voxel size used to thin every scan (0: off)
    double min_range = 1.0;       // [m] drop the points closer than this (the carrier itself)
    double min_constraint = 0.0;  // scans whose PlaneConstraint is below it are removed (0: off)
    ba::VoxelMapOptions voxel;
    ba::BAOptions opt;
};

void LoadParam(const std::string& file, BaParam* p) {
    const YAML::Node y = YAML::LoadFile(file);
    auto get = [&](const char* key, auto* v) {
        if (y[key]) *v = y[key].as<std::decay_t<decltype(*v)>>();
    };
    get("downsample", &p->downsample);
    get("min_range", &p->min_range);
    get("min_constraint", &p->min_constraint);
    get("voxel_size", &p->voxel.voxel_size);
    get("plane_eigen_ratio", &p->voxel.plane_eigen_ratio);
    get("min_plane_size", &p->voxel.min_plane_size);
    get("min_points", &p->voxel.min_points);
    get("max_outer", &p->opt.max_outer);
    get("max_inner", &p->opt.max_inner);
    get("eps", &p->opt.eps);
    get("verbose", &p->opt.verbose);
}

// The points of a .ply file; false if it cannot be read.
bool LoadPly(const fs::path& file, std::vector<Vec3>* points) {
    pcl::PointCloud<pcl::PointXYZ> cloud;
    if (pcl::io::loadPLYFile(file.string(), cloud) < 0) return false;
    points->clear();
    points->reserve(cloud.size());
    for (const auto& q : cloud.points) points->emplace_back(q.x, q.y, q.z);
    return true;
}

// The points of a scan that go into the BA: the far enough ones, thinned.
std::vector<Vec3> PreprocessScan(const std::vector<Vec3>& points, const BaParam& prm) {
    std::vector<Vec3> kept;
    kept.reserve(points.size());
    for (const Vec3& p : points)
        if (p.allFinite() && p.norm() >= prm.min_range) kept.push_back(p);
    return prm.downsample > 0 ? pgo::UniformSample(kept, prm.downsample) : kept;
}

// How firmly the planes hold each scan in place, by pose id: the smallest eigenvalue of sum N_ij u u^T over
// the planes the scan shares with another scan, N_ij its points on plane i and u the plane normal at the input
// poses.  It counts the plane points that push back along the scan's weakest direction, so it is 0 when every
// plane it sees is parallel (a drone sitting on the apron sees the ground only) or it shares no plane, and such
// a scan slides freely in the BA.  A scan in no shared plane is absent, i.e. 0.
std::map<ba::IndexT, double> PlaneConstraint(const std::vector<ba::PlaneFeature>& planes, const ba::Poses& poses) {
    std::map<ba::IndexT, Mat3> info;
    PointCluster world, tr;
    for (const ba::PlaneFeature& plane : planes) {
        if (plane.clus.size() < 2) continue;  // the BA drops it too
        world.SetZero();
        for (const ba::FrameCluster& o : plane.clus) {
            const Eigen::Isometry3d& pose = poses.at(o.xid);
            tr.Transform(o.clu, pose.linear(), pose.translation());
            world += tr;
        }
        const Vec3 u = Eigen::SelfAdjointEigenSolver<Mat3>(world.Cov()).eigenvectors().col(0);
        for (const ba::FrameCluster& o : plane.clus) {
            auto it = info.try_emplace(o.xid, Mat3::Zero()).first;
            it->second += o.clu.N * u * u.transpose();
        }
    }
    std::map<ba::IndexT, double> constraint;
    for (const auto& it : info)
        constraint[it.first] = Eigen::SelfAdjointEigenSolver<Mat3>(it.second, Eigen::EigenvaluesOnly).eigenvalues()[0];
    return constraint;
}

// Remove the frames that the planes do not hold, PlaneConstraint below min_constraint: the scan, its plane
// observations and its pose all leave sfm_data.  Left in, the BA moves them along their free directions, tens of
// meters for a drone taking off.
// <out>/scan_constraint.txt gets "<name> <PlaneConstraint>" for every scan, to choose the threshold.
void RemoveWeakScans(ba::BaData& sfm_data, std::vector<ba::PlaneFeature>* planes, double min_constraint,
                     const fs::path& out) {
    const std::map<ba::IndexT, double> constraint = PlaneConstraint(*planes, sfm_data.poses);
    std::ofstream dump(out / "scan_constraint.txt");
    std::set<ba::IndexT> weak;
    std::ostringstream names;
    for (auto it = sfm_data.scans.begin(); it != sfm_data.scans.end();) {
        const auto c_it = constraint.find(it->second->id_pose);
        const double c = c_it == constraint.end() ? 0.0 : c_it->second;
        const std::string name = fs::path(it->second->path).stem().string();
        dump << name << ' ' << c << '\n';
        if (min_constraint > 0.0 && c < min_constraint) {
            weak.insert(it->second->id_pose);
            if (weak.size() <= 20) names << ' ' << name << '(' << std::lround(c) << ')';
            it = sfm_data.scans.erase(it);
        } else {
            ++it;
        }
    }
    if (weak.empty()) return;
    for (ba::PlaneFeature& plane : *planes)
        plane.clus.erase(std::remove_if(plane.clus.begin(), plane.clus.end(),
                                        [&](const ba::FrameCluster& o) { return weak.count(o.xid) > 0; }),
                         plane.clus.end());
    for (const ba::IndexT id : weak) sfm_data.poses.erase(id);
    LOG(INFO) << "removed " << weak.size() << " frames with a plane constraint below " << min_constraint << ":"
              << names.str() << (weak.size() > 20 ? " ..." : "");
}

// Optimize the poses associated to a laser frame (Scan::id_pose) with the point-to-plane bundle adjustment of
// BALM3.  Only these poses move; false, with the poses untouched, if no plane ties two scans together.
// `plane_map` holds the thinned points of the scans of sfm_data, put there by main.
bool BAOptimize(ba::BaData& sfm_data, ba::PlaneMap&& plane_map, const BaParam& prm, const fs::path& out) {
    // Plane association.  The map is only needed to find the planes, and is the largest thing in memory, so it
    // is gone before the optimization.
    ba::BundleAdjuster adjuster;
    adjuster.opt = prm.opt;
    {
        ba::PlaneMap map = std::move(plane_map);
        std::vector<ba::PlaneFeature> planes = map.ExtractPlanes(sfm_data.poses);
        RemoveWeakScans(sfm_data, &planes, prm.min_constraint, out);
        adjuster.Load(std::move(planes));
    }
    LOG(INFO) << "plane features: " << adjuster.NumFeatures() << ", observations: " << adjuster.NumObservations()
              << ", poses in the BA: " << adjuster.Nx << "/" << sfm_data.poses.size();
    if (adjuster.NumFeatures() == 0) {
        LOG(WARNING) << "no plane feature found (try a larger voxel_size or a looser plane_eigen_ratio)";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    adjuster.Optimize(sfm_data.poses);
    LOG(INFO) << "BALM3 took " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s";
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = true;
    pcl::console::setVerbosityLevel(pcl::console::L_ERROR);
    std::string scans_dir, pose_fname, config_fname, out_dir;
    po::options_description desc("run_ba --scans_dir <dir> --pose_fname <file> [options]");
    // clang-format off
    desc.add_options()
        ("help,h", "show this help")
        ("scans_dir", po::value<std::string>(&scans_dir),"folder with the <name>.ply scans")
        ("pose_fname", po::value<std::string>(&pose_fname), "pose file, one \"<name> x y z qx qy qz qw\" per line")
        ("config,c", po::value<std::string>(&config_fname),"yaml with the BA parameters (see config/ba.yaml); defaults if absent")
        ("out,o", po::value<std::string>(&out_dir), "output folder; default <scans_dir>/ba");
    // clang-format on
    po::variables_map vm;
    try {
        po::store(po::command_line_parser(argc, argv).options(desc).run(), vm);
        po::notify(vm);
    } catch (const po::error& e) {
        std::cerr << e.what() << "\n" << desc << std::endl;
        return 1;
    }
    if (vm.count("help") || !vm.count("scans_dir") || !vm.count("pose_fname")) {
        std::cerr << desc << std::endl;
        return vm.count("help") ? 0 : 1;
    }
    const fs::path dir = scans_dir;
    if (!fs::is_directory(dir)) LOG(FATAL) << "not a folder: " << dir;
    const fs::path out = out_dir.empty() ? dir / "ba" : fs::path(out_dir);
    fs::create_directories(out);

    // Parameters of the lidar BA
    BaParam prm;
    if (!config_fname.empty()) LoadParam(config_fname, &prm);

    // Load the poses
    const std::vector<PoseLine> named_poses = LoadPoses(pose_fname);
    if (named_poses.empty()) LOG(FATAL) << "no poses in " << pose_fname;
    LOG(INFO) << "loaded " << named_poses.size() << " poses from " << pose_fname;

    // Poses are indexed by their line rank in the pose file.
    std::map<std::string, ba::IndexT> name_id_map;
    for (size_t i = 0; i < named_poses.size(); ++i)
        if (!name_id_map.emplace(named_poses[i].name, static_cast<ba::IndexT>(i)).second)
            LOG(FATAL) << "duplicated pose name in the pose file: " << named_poses[i].name;
    ba::BaData ba_data;
    // The id of the pose with this name (kUndefinedIndex if none), registered in sfm_data.poses.
    auto FindPoseId = [&](const std::string& name) -> ba::IndexT {
        const auto it = name_id_map.find(name);
        if (it == name_id_map.end()) return ba::kUndefinedIndex;
        ba_data.poses[it->second] = named_poses[it->second].pose;
        return it->second;
    };

    // Load the laser frames and associate them to the poses
    std::vector<fs::path> ply_files;
    for (const auto& entry : fs::directory_iterator(dir))
        if (entry.is_regular_file() && entry.path().extension() == ".ply") ply_files.push_back(entry.path());
    std::sort(ply_files.begin(), ply_files.end());
    std::vector<std::shared_ptr<ba::Scan>> loaded;
    size_t scan_without_pose = 0;
    for (const fs::path& points_fname : ply_files) {
        // A laser frame without pose is dropped
        const ba::IndexT id_pose = FindPoseId(points_fname.stem().string());
        if (id_pose == ba::kUndefinedIndex) {
            LOG(WARNING) << "no pose for point cloud, it is removed: " << points_fname;
            ++scan_without_pose;
            continue;
        }
        auto scan = std::make_shared<ba::Scan>();
        scan->path = points_fname.string();
        scan->id_pose = id_pose;
        loaded.push_back(std::move(scan));
    }
    ba::PlaneMap plane_map(prm.voxel);
    size_t total_pts = 0;
    ba::IndexT scan_id = 0;
    const size_t kBatch = 256;
    for (size_t b0 = 0; b0 < loaded.size(); b0 += kBatch) {
        const size_t nb = std::min(kBatch, loaded.size() - b0);
        std::vector<char> readable(nb);
        std::vector<std::vector<Vec3>> pts(nb);
#pragma omp parallel for schedule(dynamic, 1)
        for (long i = 0; i < (long)nb; ++i) {
            std::vector<Vec3> raw;
            readable[i] = LoadPly(loaded[b0 + i]->path, &raw);
            if (!readable[i]) continue;
            pts[i] = PreprocessScan(raw, prm);
        }
        for (size_t i = 0; i < nb; ++i) {
            std::shared_ptr<ba::Scan>& scan = loaded[b0 + i];
            if (!readable[i]) {
                LOG(WARNING) << "cannot read point cloud: " << scan->path;
                continue;
            }
            const Eigen::Isometry3d& pose = ba_data.poses.at(scan->id_pose);
            plane_map.AddScan(scan->id_pose, pose.linear(), pose.translation(), pts[i]);
            total_pts += pts[i].size();
            std::vector<Vec3>().swap(pts[i]);
            ba_data.scans[scan_id++] = std::move(scan);
        }
    }
    LOG(INFO) << "laser frames loaded: " << ba_data.scans.size() << " (removed without pose: " << scan_without_pose
              << ")";
    LOG(INFO) << "inserted " << total_pts << " points from " << ba_data.scans.size() << " laser frames into "
              << plane_map.NumVoxels() << " voxels";

    // Optimize the poses associated to a laser frame
    if (!BAOptimize(ba_data, std::move(plane_map), prm, out)) LOG(WARNING) << "poses unchanged";

    const fs::path traj = out / "traj_ba.txt";
    if (!ba_data.SaveTumPoses(traj.string())) LOG(FATAL) << "cannot write " << traj;
    LOG(INFO) << "wrote " << traj << ": " << ba_data.scans.size() << " poses";
    return 0;
}
