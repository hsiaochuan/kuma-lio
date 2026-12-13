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

// Structure from motion with known initial poses, tied to the LiDAR map: refines the image poses of a trajectory and
// the camera intrinsics.  Follows `colmap lidar_ba` (RunLidarBundleAdjuster), without COLMAP.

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
#include <map>

#include "cameras/camera_calib.h"
#include "pose_io.h"
#include "sfm/database.h"
#include "sfm/lidar_ba.h"
#include "sfm/lidar_map.h"
#include "sfm/triangulator.h"

namespace fs = std::filesystem;
namespace po = boost::program_options;
using namespace kuma_lio;

namespace {

// The images of the database that have a pose, <pose name>.jpg for the pose <pose name> (names are compared as
// text), and a match with another one.  T_body_cam is the camera in the body frame of the poses.
sfm::Reconstruction LoadReconstruction(const sfm::Database& database, const std::vector<PoseLine>& poses,
                                       const Eigen::Isometry3d& T_body_cam, const CamModel::Ptr& camera,
                                       int min_num_matches) {
    std::map<std::string, const PoseLine*> pose_of;
    for (const PoseLine& pose : poses)
        if (!pose_of.emplace(pose.name, &pose).second) LOG(FATAL) << "duplicated name in the pose file: " << pose.name;

    const std::vector<sfm::DatabaseImage> db_images = database.ReadImages();
    std::map<uint32_t, const PoseLine*> posed;  // by database image id
    for (const sfm::DatabaseImage& image : db_images) {
        const auto it = pose_of.find(fs::path(image.name).stem().string());
        if (it == pose_of.end()) continue;
        CHECK(image.width == camera->w() && image.height == camera->h())
            << image.name << " is " << image.width << "x" << image.height << " in the database, the calibration "
            << camera->w() << "x" << camera->h();
        posed.emplace(image.id, it->second);
    }

    std::vector<sfm::DatabaseMatches> db_pairs = database.ReadInlierMatches(min_num_matches);
    db_pairs.erase(std::remove_if(db_pairs.begin(), db_pairs.end(),
                                  [&](const sfm::DatabaseMatches& p) {
                                      return !posed.count(p.image_id1) || !posed.count(p.image_id2);
                                  }),
                   db_pairs.end());
    std::map<uint32_t, uint32_t> index_of;  // database image id -> index in `images`
    for (const sfm::DatabaseMatches& pair : db_pairs) {
        index_of[pair.image_id1] = 0;
        index_of[pair.image_id2] = 0;
    }
    LOG(INFO) << "images: " << db_images.size() << " in the database, " << posed.size() << " with a pose, "
              << index_of.size() << " of them matched by " << db_pairs.size() << " pairs";
    CHECK_GE(index_of.size(), 2u) << "no two matched images have a pose: an image <name>.jpg takes the pose <name>";

    std::vector<sfm::Image> images;
    for (const sfm::DatabaseImage& db_image : db_images) {
        const auto it = index_of.find(db_image.id);
        if (it == index_of.end()) continue;
        it->second = static_cast<uint32_t>(images.size());
        sfm::Image image;
        image.id = db_image.id;
        image.name = db_image.name;
        const Eigen::Isometry3d cam_from_world = (posed.at(db_image.id)->pose * T_body_cam).inverse();
        image.SetCamFromWorld(Eigen::Quaterniond(cam_from_world.linear()), cam_from_world.translation());
        for (const Vec2& xy : database.ReadKeypoints(db_image.id)) {
            sfm::Point2D point;
            point.xy = xy;
            image.points2D.push_back(point);
        }
        images.push_back(std::move(image));
    }

    std::vector<sfm::CorrespondenceGraph::PairMatches> pairs;
    for (sfm::DatabaseMatches& pair : db_pairs)
        pairs.push_back({index_of.at(pair.image_id1), index_of.at(pair.image_id2), std::move(pair.matches)});
    return sfm::Reconstruction(camera, std::move(images), std::move(pairs));
}

// The intrinsics that the optimization must not reach, COLMAP's HasBogusParams.
void CheckCamera(const CamModel& camera, const CamModel& initial) {
    const sfm::CameraParamGroups groups = sfm::GetParamGroups(camera);
    const std::vector<double>& p = camera.params();
    bool plausible = std::all_of(p.begin(), p.end(), [](double v) { return std::isfinite(v); });
    const double size = std::max(camera.w(), camera.h());
    for (const int i : groups.focal) plausible = plausible && p[i] > 0.1 * size && p[i] < 10.0 * size;
    plausible = plausible && p[groups.principal_point[0]] >= 0 && p[groups.principal_point[0]] <= camera.w() &&
                p[groups.principal_point[1]] >= 0 && p[groups.principal_point[1]] <= camera.h();
    for (const int i : groups.extra)
        plausible = plausible && std::abs(p[i]) <= std::max(1.0, 2.0 * std::abs(initial.params()[i]));
    std::ostringstream params;
    for (const double v : p) params << ' ' << v;
    LOG(INFO) << "camera " << camera.model_name() << " (" << camera.params_info() << "):" << params.str();
    CHECK(plausible) << "the intrinsics diverged: check the poses and the calibration, or keep the intrinsics fixed "
                        "(--refine_principal_point 0 --refine_extra_params 0)";
}

bool SaveTum(const fs::path& fname, const sfm::Reconstruction& rec, const Eigen::Isometry3d& T_body_cam) {
    std::ofstream ofs(fname);
    ofs << std::fixed << std::setprecision(9);
    for (const sfm::Image& image : rec.images()) {
        if (image.num_points3D == 0) continue;
        const Eigen::Isometry3d T = image.CamFromWorld().inverse() * T_body_cam.inverse();
        const Eigen::Quaterniond q(T.linear());
        const Vec3 t = T.translation();
        ofs << fs::path(image.name).stem().string() << ' ' << t.x() << ' ' << t.y() << ' ' << t.z() << ' ' << q.x()
            << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
    }
    ofs.close();
    return ofs.good();
}

// The calibration yaml that LoadCameraCalib reads, with the refined intrinsics.
bool SaveCalib(const fs::path& fname, const CamModel& camera, const Eigen::Isometry3d& T_body_cam) {
    std::ofstream ofs(fname);
    ofs << std::setprecision(17);
    const Mat3 R = T_body_cam.linear();
    const Vec3 t = T_body_cam.translation();
    ofs << "# run_sfm: the input T_body_cam (P_body = R P_cam + t) and the refined intrinsics\n";
    ofs << "extrin_R: [" << R(0, 0) << ", " << R(0, 1) << ", " << R(0, 2) << ",\n           " << R(1, 0) << ", "
        << R(1, 1) << ", " << R(1, 2) << ",\n           " << R(2, 0) << ", " << R(2, 1) << ", " << R(2, 2) << "]\n";
    ofs << "extrin_t: [" << t.x() << ", " << t.y() << ", " << t.z() << "]  # [m]\n";
    ofs << "# COLMAP cameras.txt line: CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n"
        << "# " << camera.model_name() << ": " << camera.params_info() << "\n"
        << "camera: |\n  1 " << camera.model_name() << ' ' << camera.w() << ' ' << camera.h();
    for (const double p : camera.params()) ofs << ' ' << p;
    ofs << '\n';
    ofs.close();
    return ofs.good();
}

std::string Summary(const sfm::Reconstruction& recon) {
    std::ostringstream oss;
    oss << recon.NumPoints3D() << " points, mean track length " << recon.MeanTrackLength()
        << ", mean reprojection error " << recon.MeanReprojectionError() << " px";
    return oss.str();
}

}  // namespace

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = true;
    pcl::console::setVerbosityLevel(pcl::console::L_ERROR);
    std::string pose_fname, map_fname, images_dir, database_fname, calib_fname, out_dir;
    double map_voxel_size = 0.0, normal_voxel = 0.2;
    int num_iterations = 5, min_num_matches = 15;
    double initial_max_reproj_error = 16.0, max_reproj_error = 4.0, min_tri_angle = 1.5;
    sfm::LidarBaOptions ba;
    po::options_description desc("run_sfm --pose_fname <file> --map_fname <file> --images_dir <dir> "
                                 "--database_fname <file> --calib_fname <file> [options]");
    // clang-format off
    desc.add_options()
        ("help,h", "show this help")
        ("pose_fname", po::value(&pose_fname), "body poses T_world_body (run_ba's traj_ba.txt), one \"<name> x y z qx qy qz qw\" per line; the image <name>.jpg takes the pose <name>, compared as text")
        ("map_fname", po::value(&map_fname), "merged point cloud in the world frame (run_merge's or run_mls's)")
        ("images_dir", po::value(&images_dir), "folder of the images")
        ("database_fname", po::value(&database_fname), "COLMAP database.db with the features and the verified matches of the images")
        ("calib_fname", po::value(&calib_fname), "camera yaml like config/camera/mars_lvig_hk.yaml: the intrinsics and T_body_cam")
        ("out,o", po::value(&out_dir), "output folder; default <images_dir>/../sfm")
        ("map_voxel_size", po::value(&map_voxel_size)->default_value(map_voxel_size), "[m] downsampling of the map (0: off)")
        ("normal_voxel", po::value(&normal_voxel)->default_value(normal_voxel), "[m] normals of a map without them are fitted over 3x3x3 voxels of this size")
        ("min_num_matches", po::value(&min_num_matches)->default_value(min_num_matches), "image pairs with fewer verified matches are ignored")
        ("num_iterations", po::value(&num_iterations)->default_value(num_iterations), "rounds of triangulation, bundle adjustment and filtering")
        ("initial_max_reproj_error", po::value(&initial_max_reproj_error)->default_value(initial_max_reproj_error), "[px] threshold of the first round, halved at every round down to max_reproj_error")
        ("max_reproj_error", po::value(&max_reproj_error)->default_value(max_reproj_error), "[px] final threshold")
        ("min_tri_angle", po::value(&min_tri_angle)->default_value(min_tri_angle), "[deg] points with smaller triangulation angles are removed")
        ("max_correspondence_distance", po::value(&ba.max_correspondence_distance)->default_value(ba.max_correspondence_distance), "[m] points farther than this from the map get no point-to-plane residual")
        ("plane_sigma", po::value(&ba.plane_sigma)->default_value(ba.plane_sigma), "[m] point-to-plane distance that costs as much as 1 px of reprojection error")
        ("plane_loss_scale", po::value(&ba.plane_loss_scale)->default_value(ba.plane_loss_scale), "Huber threshold of the point-to-plane residuals, in plane_sigma")
        ("refine_focal_length", po::value(&ba.refine_focal_length)->default_value(ba.refine_focal_length), "")
        ("refine_principal_point", po::value(&ba.refine_principal_point)->default_value(ba.refine_principal_point), "")
        ("refine_extra_params", po::value(&ba.refine_extra_params)->default_value(ba.refine_extra_params), "the distortion");
    // clang-format on
    po::variables_map vm;
    try {
        po::store(po::command_line_parser(argc, argv).options(desc).run(), vm);
        po::notify(vm);
    } catch (const po::error& e) {
        std::cerr << e.what() << "\n" << desc << std::endl;
        return 1;
    }
    if (vm.count("help") || pose_fname.empty() || map_fname.empty() || images_dir.empty() || database_fname.empty() ||
        calib_fname.empty()) {
        std::cerr << desc << std::endl;
        return vm.count("help") ? 0 : 1;
    }
    if (!fs::is_directory(images_dir)) LOG(FATAL) << "not a folder: " << images_dir;
    CHECK_GE(num_iterations, 1);
    CHECK_GT(max_reproj_error, 0.0);
    CHECK_GE(initial_max_reproj_error, max_reproj_error);
    CHECK_GT(ba.max_correspondence_distance, 0.0);
    CHECK_GT(ba.plane_sigma, 0.0);
    CHECK_GT(ba.plane_loss_scale, 0.0);
    if (out_dir.empty()) {
        fs::path images = fs::absolute(images_dir).lexically_normal();
        if (!images.has_filename()) images = images.parent_path();  // "images/" ends with a separator
        out_dir = (images.parent_path() / "sfm").string();
    }
    const fs::path out = out_dir;
    fs::create_directories(out);
    const auto start = std::chrono::steady_clock::now();

    const CameraCalib calib = LoadCameraCalib(calib_fname);
    CHECK_EQ(calib.cameras.size(), 1u) << calib_fname << " must have the one camera of the images";
    const CamModel::Ptr initial_camera = calib.cameras.begin()->second;

    sfm::Reconstruction recon = LoadReconstruction(sfm::Database(database_fname), LoadPoses(pose_fname),
                                                 calib.T_imu_cam, initial_camera, min_num_matches);
    sfm::LidarMap map;
    map.Load(map_fname, map_voxel_size, normal_voxel);
    map.BuildPlaneIndex();

    // The input poses can be off by many pixels, and the matches that a tight threshold would reject with them are what
    // ties far apart images together.  So the first round triangulates and filters with a loose threshold, and every
    // next one, after the poses moved, completes and merges the tracks with a tighter one.
    std::vector<int> num_retrials;  // per image pair, over all the rounds
    double threshold = initial_max_reproj_error;
    for (int round = 0; round < num_iterations; ++round) {
        LOG(INFO) << "---- round " << round + 1 << " / " << num_iterations << ", max reprojection error " << threshold
                  << " px";
        sfm::TriangulatorOptions tri;
        tri.merge_max_reproj_error = threshold;
        tri.complete_max_reproj_error = threshold;
        if (round == 0) {
            for (uint32_t i = 0; i < recon.images().size(); ++i) sfm::TriangulateImage(tri, i, &recon);
        } else {
            const size_t num_retriangulated = sfm::Retriangulate(tri, &num_retrials, &recon);
            const size_t num_completed = sfm::CompleteAllTracks(tri, &recon);
            const size_t num_merged = sfm::MergeAllTracks(tri, &recon);
            LOG(INFO) << "observations: " << num_retriangulated << " retriangulated, " << num_completed
                      << " completed, " << num_merged << " merged";
        }
        LOG(INFO) << "triangulated: " << Summary(recon);
        CHECK_GT(recon.NumPoints3D(), 0u) << "nothing could be triangulated: check the poses, T_body_cam and the "
                                           "intrinsics";
        sfm::LidarBundleAdjust(ba, map, &recon);
        CheckCamera(recon.camera(), *initial_camera);
        const size_t num_filtered = recon.FilterPoints3D(threshold, min_tri_angle);
        LOG(INFO) << "filtered " << num_filtered << " observations: " << Summary(recon);
        threshold = std::max(max_reproj_error, 0.5 * threshold);
    }

    size_t num_refined = 0;
    for (const sfm::Image& image : recon.images()) {
        if (image.num_points3D > 0) {
            ++num_refined;
        } else {
            LOG(WARNING) << "no 3D point in " << image.name << ", it gets no pose";
        }
    }
    const fs::path traj_fname = out / "traj_sfm.txt", camera = out / "camera.yaml", sparse = out / "sparse";
    if (!SaveTum(traj_fname, recon, calib.T_imu_cam)) LOG(FATAL) << "cannot write " << traj_fname;
    LOG(INFO) << "wrote " << traj_fname << ": the body poses of " << num_refined << " images";
    if (!SaveCalib(camera, recon.camera(), calib.T_imu_cam)) LOG(FATAL) << "cannot write " << camera;
    LOG(INFO) << "wrote " << camera << ": the refined intrinsics";
    recon.ExtractColors(images_dir);
    if (!recon.WriteColmapText(sparse.string())) LOG(FATAL) << "cannot write " << sparse;
    LOG(INFO) << "wrote " << sparse << ": cameras.txt, images.txt, points3D.txt";
    LOG(INFO) << "run_sfm took " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
              << " s";
    return 0;
}
