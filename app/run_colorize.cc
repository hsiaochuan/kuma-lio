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

// Colors the LiDAR map with the images.  Follows `colmap lidar_colorize` (RunLidarColorizer), without COLMAP.

#include <glog/logging.h>
#include <pcl/console/print.h>
#include <boost/program_options.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <map>

#include "cameras/camera_calib.h"
#include "pose_io.h"
#include "sfm/lidar_colorizer.h"
#include "sfm/lidar_map.h"

namespace fs = std::filesystem;
namespace po = boost::program_options;
using namespace kuma_lio;

namespace {

// The formats that sfm::ReadImage decodes.
bool IsImageFile(const fs::path& file) {
    std::string ext = file.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png";
}

}  // namespace

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = true;
    pcl::console::setVerbosityLevel(pcl::console::L_ERROR);
    std::string pose_fname, map_fname, images_dir, calib_fname, out_fname;
    double map_voxel_size = 0.0, normal_voxel = 0.2;
    sfm::ColorizerOptions opt;
    po::options_description desc("run_colorize --pose_fname <file> --map_fname <file> --images_dir <dir> "
                                 "--calib_fname <file> --out <file.ply> [options]");
    // clang-format off
    desc.add_options()
        ("help,h", "show this help")
        ("pose_fname", po::value(&pose_fname), "body poses T_world_body of the images (run_sfm's traj_sfm.txt), one \"<name> x y z qx qy qz qw\" per line; the image <name>.jpg takes the pose <name>, compared as text")
        ("map_fname", po::value(&map_fname), "merged point cloud in the world frame (run_merge's or run_mls's)")
        ("images_dir", po::value(&images_dir), "folder of the images; those without a pose are not used")
        ("calib_fname", po::value(&calib_fname), "camera yaml with the intrinsics and T_body_cam (run_sfm's camera.yaml has the refined intrinsics)")
        ("out,o", po::value(&out_fname), "output colored PLY, only the points that an image sees")
        ("mask_fname", po::value(&opt.mask_fname), "mask of all the images, nothing is colored from its black parts (the vehicle)")
        ("map_voxel_size", po::value(&map_voxel_size)->default_value(map_voxel_size), "[m] downsampling of the map (0: off)")
        ("normal_voxel", po::value(&normal_voxel)->default_value(normal_voxel), "[m] normals of a map without them are fitted over 3x3x3 voxels of this size")
        ("min_range", po::value(&opt.min_range)->default_value(opt.min_range), "[m] points nearer than this to a camera are not colored by it")
        ("max_range", po::value(&opt.max_range)->default_value(opt.max_range), "[m] points farther than this from a camera are not colored by it")
        ("depth_tolerance", po::value(&opt.depth_tolerance)->default_value(opt.depth_tolerance), "[m] a point this far behind the nearest one of its pixel is occluded")
        ("splat_radius", po::value(&opt.splat_radius)->default_value(opt.splat_radius), "[px] half size of a point in the depth image")
        ("consensus_tolerance", po::value(&opt.consensus_tolerance)->default_value(opt.consensus_tolerance), "[gray levels] a view this far from the median of the views of a point does not color it (0: no vote)")
        ("normalize_exposure", po::value(&opt.normalize_exposure)->default_value(opt.normalize_exposure), "map the colors into the mean exposure of all the images and compress the highlights that exceed it")
        ("saturation_level", po::value(&opt.saturation_level)->default_value(opt.saturation_level), "[gray levels] a channel this bright is only a lower bound of the radiance")
        ("view_smoothness", po::value(&opt.view_smoothness)->default_value(opt.view_smoothness), "how much the points follow the choice of view of their neighbors (0: not)")
        ("highlight_knee", po::value(&opt.highlight_knee)->default_value(opt.highlight_knee), "[gray levels] colors above this are compressed, if any exceeds 255")
        ("border_margin", po::value(&opt.border_margin)->default_value(opt.border_margin), "fraction of the image over which views near the border are damped")
        ("max_incidence_angle", po::value(&opt.max_incidence_angle)->default_value(opt.max_incidence_angle), "[deg] more oblique views are ignored")
        ("max_samples_per_point", po::value(&opt.max_samples_per_point)->default_value(opt.max_samples_per_point), "views kept per point, 10 bytes each");
    // clang-format on
    po::variables_map vm;
    try {
        po::store(po::command_line_parser(argc, argv).options(desc).run(), vm);
        po::notify(vm);
    } catch (const po::error& e) {
        std::cerr << e.what() << "\n" << desc << std::endl;
        return 1;
    }
    if (vm.count("help") || pose_fname.empty() || map_fname.empty() || images_dir.empty() || calib_fname.empty() ||
        out_fname.empty()) {
        std::cerr << desc << std::endl;
        return vm.count("help") ? 0 : 1;
    }
    if (!fs::is_directory(images_dir)) LOG(FATAL) << "not a folder: " << images_dir;
    const auto start = std::chrono::steady_clock::now();

    Eigen::Isometry3d T_body_cam;
    const CamModel::Ptr camera = LoadCamera(calib_fname, &T_body_cam);

    std::map<std::string, fs::path> image_of;
    for (const auto& entry : fs::recursive_directory_iterator(images_dir))
        if (entry.is_regular_file() && IsImageFile(entry.path()))
            image_of.emplace(entry.path().stem().string(), entry.path());
    std::vector<sfm::ColorView> views;
    for (const PoseLine& pose : LoadPoses(pose_fname)) {
        const auto it = image_of.find(pose.name);
        if (it == image_of.end()) continue;
        views.push_back({it->second.string(), (pose.pose * T_body_cam).inverse()});
    }
    LOG(INFO) << views.size() << " / " << image_of.size() << " images have a pose";
    CHECK(!views.empty()) << "an image <name>.jpg takes the pose <name>";

    sfm::LidarMap map;
    map.Load(map_fname, map_voxel_size, normal_voxel);
    const std::vector<sfm::ColoredPoint> points =
        sfm::ColorizeLidarMap(opt, map, *camera, views);
    if (points.empty()) LOG(FATAL) << "no point was colored, " << out_fname << " is not written";
    if (!sfm::WriteColoredPly(out_fname, points)) LOG(FATAL) << "cannot write " << out_fname;
    LOG(INFO) << "wrote " << out_fname << ": " << points.size() << " points, in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s";
    return 0;
}
