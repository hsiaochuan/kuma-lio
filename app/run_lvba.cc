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

// The photometric visual bundle adjustment of LVBA on a fixed LiDAR map: refines the camera poses of a trajectory.
// The inputs are those of run_sfm without the database.

#include <glog/logging.h>
#include <pcl/console/print.h>
#include <boost/program_options.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

#include "cameras/camera_calib.h"
#include "pose_io.h"
#include "sfm/lidar_map.h"
#include "sfm/lvba.h"

namespace fs = std::filesystem;
namespace po = boost::program_options;
using namespace kuma_lio;

namespace {

// The pose at the time, interpolated linearly and by SLERP between the two poses around it; false outside of the
// trajectory or if they are more than max_gap [s] apart.
bool Interpolate(const std::vector<PoseLine>& poses, double time, double max_gap, Eigen::Isometry3d* pose) {
    const auto it = std::lower_bound(poses.begin(), poses.end(), time,
                                     [](const PoseLine& p, double t) { return p.time < t; });
    if (it != poses.end() && std::abs(it->time - time) < 1e-6) {
        *pose = it->pose;
        return true;
    }
    if (it == poses.begin() || it == poses.end()) return false;
    const PoseLine &a = *(it - 1), &b = *it;
    if (b.time - a.time > max_gap) return false;
    const double alpha = (time - a.time) / (b.time - a.time);
    *pose = Eigen::Isometry3d::Identity();
    pose->linear() =
        Eigen::Quaterniond(a.pose.linear()).slerp(alpha, Eigen::Quaterniond(b.pose.linear())).toRotationMatrix();
    pose->translation() = (1.0 - alpha) * a.pose.translation() + alpha * b.pose.translation();
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = true;
    pcl::console::setVerbosityLevel(pcl::console::L_ERROR);
    std::string pose_fname, map_fname, images_dir, calib_fname, out_dir;
    double map_voxel_size = 0.0, normal_voxel = 0.2, max_pose_gap = 0.5;
    sfm::LvbaOptions o;
    po::options_description desc("run_lvba --pose_fname <file> --map_fname <file> --images_dir <dir> "
                                 "--calib_fname <file> [options]");
    // clang-format off
    desc.add_options()
        ("help,h", "show this help")
        ("pose_fname", po::value(&pose_fname), "trajectory of the body poses T_world_body, one \"<timestamp> x y z qx qy qz qw\" per line; the initial pose of the image <timestamp>.<ext> is interpolated")
        ("map_fname", po::value(&map_fname), "point cloud in the world frame, fixed")
        ("images_dir", po::value(&images_dir), "folder of the images")
        ("calib_fname", po::value(&calib_fname), "camera yaml: a pinhole camera without distortion and T_body_cam")
        ("out,o", po::value(&out_dir), "output folder; default <images_dir>/../lvba")
        ("max_pose_gap", po::value(&max_pose_gap)->default_value(max_pose_gap), "[s] no pose is interpolated between two poses that are farther apart")
        ("map_voxel_size", po::value(&map_voxel_size)->default_value(map_voxel_size), "[m] downsampling of the map (0: off)")
        ("normal_voxel", po::value(&normal_voxel)->default_value(normal_voxel), "[m] normals of a map without them are fitted over 3x3x3 voxels of this size; points without a planar neighborhood are no scene points")
        ("num_levels", po::value(&o.num_levels)->default_value(o.num_levels), "of the image pyramid")
        ("patch_size", po::value(&o.patch_size)->default_value(o.patch_size), "[px] odd, 3 to 9")
        ("grid_cells", po::value(&o.grid_cells)->default_value(o.grid_cells), "cells per image side, one local scene point each")
        ("min_score", po::value(&o.min_score)->default_value(o.min_score), "[gray levels] minimum |DoG| of a scene point")
        ("alpha0", po::value(&o.alpha0)->default_value(o.alpha0), "minimum |cos| of the normal and the view direction of the reference frame")
        ("alpha1", po::value(&o.alpha1)->default_value(o.alpha1), "minimum |cos| of the view direction and the optical axis of a target frame")
        ("alpha2", po::value(&o.alpha2)->default_value(o.alpha2), "minimum |cos| of the view direction of a target frame and the normal")
        ("alpha3", po::value(&o.alpha3)->default_value(o.alpha3), "minimum NCC of the patches of a target frame and the reference frame")
        ("window", po::value(&o.window)->default_value(o.window), "local visibility: frames at most this many before or after the reference frame")
        ("visibility_voxel", po::value(&o.visibility_voxel)->default_value(o.visibility_voxel), "[m] voxel of the global visibility map")
        ("max_global_targets", po::value(&o.max_global_targets)->default_value(o.max_global_targets), "of a global scene point")
        ("max_range", po::value(&o.max_range)->default_value(o.max_range), "[m] map points farther from a camera are not seen")
        ("huber", po::value(&o.huber)->default_value(o.huber), "[gray levels] RMS residual of a patch where the Huber loss starts")
        ("max_num_iterations", po::value(&o.max_num_iterations)->default_value(o.max_num_iterations), "per pyramid level")
        ("estimate_exposure", po::value(&o.estimate_exposure)->default_value(o.estimate_exposure), "estimate the relative exposure times");
    // clang-format on
    po::variables_map vm;
    try {
        po::store(po::command_line_parser(argc, argv).options(desc).run(), vm);
        po::notify(vm);
    } catch (const po::error& e) {
        std::cerr << e.what() << "\n" << desc << std::endl;
        return 1;
    }
    if (vm.count("help") || pose_fname.empty() || map_fname.empty() || images_dir.empty() || calib_fname.empty()) {
        std::cerr << desc << std::endl;
        return vm.count("help") ? 0 : 1;
    }
    if (!fs::is_directory(images_dir)) LOG(FATAL) << "not a folder: " << images_dir;
    if (out_dir.empty()) {
        fs::path images = fs::absolute(images_dir).lexically_normal();
        if (!images.has_filename()) images = images.parent_path();
        out_dir = (images.parent_path() / "lvba").string();
    }
    const fs::path out = out_dir;
    fs::create_directories(out);
    const auto start = std::chrono::steady_clock::now();

    Eigen::Isometry3d T_body_cam;
    const CamModel::Ptr camera = LoadCamera(calib_fname, &T_body_cam);
    std::vector<PoseLine> poses = LoadPoses(pose_fname);
    std::sort(poses.begin(), poses.end(), [](const PoseLine& a, const PoseLine& b) { return a.time < b.time; });

    // the images <timestamp>.<ext> with a pose, by time
    std::vector<std::pair<double, sfm::LvbaFrame>> timed;
    size_t num_images = 0;
    for (const auto& entry : fs::directory_iterator(images_dir)) {
        const std::string ext = entry.path().extension().string();
        if (!entry.is_regular_file() || (ext != ".png" && ext != ".jpg" && ext != ".jpeg")) continue;
        ++num_images;
        const std::string stem = entry.path().stem().string();
        char* end = nullptr;
        const double time = std::strtod(stem.c_str(), &end);
        Eigen::Isometry3d T_world_body;
        if (stem.empty() || *end != '\0' || !Interpolate(poses, time, max_pose_gap, &T_world_body)) continue;
        const Eigen::Isometry3d T_world_cam = T_world_body * T_body_cam;
        sfm::LvbaFrame frame;
        frame.image_fname = entry.path().string();
        frame.q_world_cam = Eigen::Quaterniond(T_world_cam.linear());
        frame.t_world_cam = T_world_cam.translation();
        timed.emplace_back(time, frame);
    }
    std::sort(timed.begin(), timed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<sfm::LvbaFrame> frames;
    for (const auto& [time, frame] : timed) frames.push_back(frame);
    LOG(INFO) << num_images << " images, " << frames.size() << " with a pose";

    sfm::LidarMap map;
    map.Load(map_fname, map_voxel_size, normal_voxel);
    sfm::RunLvba(o, map, *camera, &frames);

    const fs::path traj_fname = out / "traj_lvba.txt", exposure_fname = out / "exposure.txt";
    std::ofstream traj(traj_fname), exposure(exposure_fname);
    traj << std::fixed << std::setprecision(9);
    exposure << "# <image> <relative exposure time>\n";
    for (const sfm::LvbaFrame& frame : frames) {
        const Eigen::Isometry3d T =
            Eigen::Translation3d(frame.t_world_cam) * frame.q_world_cam * T_body_cam.inverse();
        const Eigen::Quaterniond q(T.linear());
        const Vec3 t = T.translation();
        const std::string name = fs::path(frame.image_fname).stem().string();
        traj << name << ' ' << t.x() << ' ' << t.y() << ' ' << t.z() << ' ' << q.x() << ' ' << q.y() << ' ' << q.z()
             << ' ' << q.w() << '\n';
        exposure << name << ' ' << frame.exposure << '\n';
    }
    traj.close();
    exposure.close();
    if (!traj.good() || !exposure.good()) LOG(FATAL) << "cannot write " << out;
    LOG(INFO) << "wrote " << traj_fname << " and " << exposure_fname;
    LOG(INFO) << "run_lvba took " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
              << " s";
    return 0;
}
