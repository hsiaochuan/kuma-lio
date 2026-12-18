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
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>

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

// The body poses T_world_body of a pose file at any time: the position is interpolated linearly, the rotation by SLERP.
class Trajectory {
   public:
    // max_gap [s]: there is no pose between two poses that are farther apart.
    Trajectory(std::vector<PoseLine> poses, double max_gap) : poses_(std::move(poses)), max_gap_(max_gap) {
        CHECK_GE(poses_.size(), 2u) << "the pose file has less than two poses";
        std::sort(poses_.begin(), poses_.end(), [](const PoseLine& a, const PoseLine& b) { return a.time < b.time; });
        for (size_t i = 1; i < poses_.size(); ++i)
            if (poses_[i].time == poses_[i - 1].time) LOG(FATAL) << "two poses at the same time: " << poses_[i].name;
    }

    // There is a pose at all the times from begin to end.
    bool Covers(double begin, double end) const {
        if (begin < poses_.front().time || end > poses_.back().time) return false;
        for (size_t i = LastPoseUntil(begin); i + 1 < poses_.size() && poses_[i].time < end; ++i)
            if (poses_[i + 1].time - poses_[i].time > max_gap_) return false;
        return true;
    }

    // false if there is no pose at this time; at the time of a pose it is that one, whatever the gaps next to it.
    bool Interpolate(double time, Eigen::Isometry3d* pose) const {
        if (!(time >= poses_.front().time && time <= poses_.back().time)) return false;
        const PoseLine& a = poses_[LastPoseUntil(time)];
        *pose = a.pose;
        if (a.time == time) return true;
        const PoseLine& b = *(&a + 1);
        if (b.time - a.time > max_gap_) return false;
        const double alpha = (time - a.time) / (b.time - a.time);
        pose->linear() = Eigen::Quaterniond(a.pose.linear())
                             .slerp(alpha, Eigen::Quaterniond(b.pose.linear()))
                             .toRotationMatrix();
        pose->translation() = (1.0 - alpha) * a.pose.translation() + alpha * b.pose.translation();
        return true;
    }

   private:
    // Index of the last pose that is not after the time, which must not be before the first pose.
    size_t LastPoseUntil(double time) const {
        const auto it = std::upper_bound(poses_.begin(), poses_.end(), time,
                                         [](double t, const PoseLine& pose) { return t < pose.time; });
        return static_cast<size_t>(it - poses_.begin()) - 1;
    }

    std::vector<PoseLine> poses_;  // by time
    double max_gap_;
};

// The timestamp [s] of the image <timestamp>.jpg; false if the name is not a number.
bool TimeOfImage(const std::string& image_name, double* time) {
    const std::string stem = fs::path(image_name).stem().string();
    char* end = nullptr;
    *time = std::strtod(stem.c_str(), &end);
    return !stem.empty() && *end == '\0' && std::isfinite(*time);
}

/**
 * @brief Constant offset [s] of the image timestamps: the image stamped s was taken at the time s + offset of the
 * trajectory.  The matches of two images must lie on the epipolar lines that the trajectory predicts for the offset.
 * This needs neither 3D points nor an initial guess: the cost, the mean over the image pairs of the truncated squared
 * Sampson distances, is searched exhaustively in +- max_offset, which is enlarged if the minimum is not inside.
 * Fatal if there is no clear minimum.
 */
class TimeOffsetEstimator {
   public:
    TimeOffsetEstimator(const sfm::Database& database, const Trajectory& trajectory,
                        const Eigen::Isometry3d& T_body_cam, const CamModel& camera)
        : trajectory_(trajectory), T_body_cam_(T_body_cam) {
        constexpr int kMinNumMatches = 30;
        constexpr size_t kMaxNumMatches = 100;   // a random subset of the matches of a pair is enough
        constexpr double kMaxTimeBetween = 20.0;  // [s] between the images of a pair: the trajectory drifts

        const bool is_spherical = IsSpherical(camera.model_id());
        if (is_spherical) {
            focal_length_ = camera.w() / (2.0 * M_PI);
        } else {
            const std::vector<int> focal = sfm::GetParamGroups(camera).focal;
            CHECK(!focal.empty()) << camera.model_name() << " has no focal length";
            focal_length_ = camera.params()[focal[0]];
        }
        // homogeneous coordinates in the camera frame: the unit ray of a spherical camera, else (x / z, y / z, 1)
        auto to_camera = [&](const Vec2& xy, Vec3* x) {
            if (is_spherical) return camera.CamRayFromImg(xy, x) && x->allFinite();
            Vec2 normalized;
            if (!camera.CamFromImg(xy, &normalized) || !normalized.allFinite()) return false;
            *x = normalized.homogeneous();
            return true;
        };
        std::map<uint32_t, double> time_of;
        for (const sfm::DatabaseImage& image : database.ReadImages()) {
            double time;
            if (TimeOfImage(image.name, &time)) time_of.emplace(image.id, time);
        }
        std::map<uint32_t, std::vector<Vec2>> keypoints;  // of the images read so far
        auto keypoints_of = [&](uint32_t image) -> const std::vector<Vec2>& {
            const auto [it, is_new] = keypoints.try_emplace(image);
            if (is_new) it->second = database.ReadKeypoints(image);
            return it->second;
        };
        std::mt19937 random(0);
        for (sfm::DatabaseMatches& pair : database.ReadInlierMatches(kMinNumMatches)) {
            const auto time1 = time_of.find(pair.image_id1), time2 = time_of.find(pair.image_id2);
            if (time1 == time_of.end() || time2 == time_of.end()) continue;
            if (std::abs(time1->second - time2->second) > kMaxTimeBetween) continue;
            const std::vector<Vec2>&keypoints1 = keypoints_of(pair.image_id1),
                                  &keypoints2 = keypoints_of(pair.image_id2);
            std::shuffle(pair.matches.begin(), pair.matches.end(), random);
            ImagePair result{time1->second, time2->second, {}};
            for (const auto& [k1, k2] : pair.matches) {
                if (result.matches.size() == kMaxNumMatches) break;
                Vec3 x1, x2;
                if (k1 < keypoints1.size() && k2 < keypoints2.size() && to_camera(keypoints1[k1], &x1) &&
                    to_camera(keypoints2[k2], &x2))
                    result.matches.emplace_back(x1, x2);
            }
            if (!result.matches.empty()) pairs_.push_back(std::move(result));
        }
    }

    double Estimate(double max_offset) const {
        constexpr double kCoarseStep = 0.02, kFineStep = 0.002;  // [s]
        constexpr int kMaxNumSearches = 4;                       // each over twice the interval of the last one
        constexpr int kBorder = 5;             // a minimum this many coarse steps from the border may be outside
        constexpr double kMaxCostRatio = 0.85;  // of the minimum to the median of the curve: about 0.7 for a true one
        constexpr size_t kMinNumPairs = 20;

        for (int search = 0; search < kMaxNumSearches; ++search, max_offset *= 2.0) {
            // the same pairs for all the offsets, otherwise a change of the set could move the minimum
            const std::vector<const ImagePair*> pairs = SelectPairs(max_offset);
            if (pairs.size() < kMinNumPairs) {
                LOG(WARNING) << "time offset: only " << pairs.size() << " of " << pairs_.size()
                             << " image pairs can be used in +-" << max_offset << " s";
                break;
            }
            const int n = static_cast<int>(std::ceil(max_offset / kCoarseStep));
            std::vector<double> costs;
            for (int i = -n; i <= n; ++i)
                costs.push_back(Cost(pairs, std::clamp(i * kCoarseStep, -max_offset, max_offset)));
            const int best = static_cast<int>(std::min_element(costs.begin(), costs.end()) - costs.begin());
            const double min_cost = costs[best];
            std::nth_element(costs.begin(), costs.begin() + n, costs.end());
            const double median_cost = costs[n];
            LOG(INFO) << "time offset: " << pairs.size() << " image pairs, search in +-" << max_offset
                      << " s, minimum at " << (best - n) * kCoarseStep << " s, cost " << min_cost << " px^2, median "
                      << median_cost;
            if (best < kBorder || best > 2 * n - kBorder || min_cost > kMaxCostRatio * median_cost) continue;

            constexpr int kNumFine = 10;  // steps to the neighbors on the coarse grid
            std::array<double, 2 * kNumFine + 1> fine;
            const double center = (best - n) * kCoarseStep;
            for (int i = 0; i <= 2 * kNumFine; ++i) fine[i] = Cost(pairs, center + (i - kNumFine) * kFineStep);
            const int m = static_cast<int>(std::min_element(fine.begin(), fine.end()) - fine.begin());
            double offset = center + (m - kNumFine) * kFineStep;
            if (m > 0 && m < 2 * kNumFine) {  // the vertex of the parabola through the minimum and its neighbors
                const double curvature = fine[m - 1] - 2.0 * fine[m] + fine[m + 1];
                if (curvature > 0.0) offset += 0.5 * kFineStep * (fine[m - 1] - fine[m + 1]) / curvature;
            }
            return offset;
        }
        LOG(FATAL) << "the time offset of the images cannot be estimated, no offset agrees clearly better with the "
                      "matches than the others: check the timestamps, T_body_cam and the intrinsics, or use the "
                      "timestamps as they are (--estimate_time_offset 0)";
        return 0.0;
    }

   private:
    struct ImagePair {
        double time1, time2;
        std::vector<std::pair<Vec3, Vec3>> matches;  // homogeneous, in the two camera frames
    };

    Eigen::Isometry3d CameraPose(double time) const {
        Eigen::Isometry3d pose;
        CHECK(trajectory_.Interpolate(time, &pose));
        return pose * T_body_cam_;
    }

    // The pairs with poses and with a baseline at all the offsets: without one, the epipolar lines are noise.
    std::vector<const ImagePair*> SelectPairs(double max_offset) const {
        constexpr double kMinBaseline = 1.0;  // [m]
        constexpr double kStep = 0.5;         // [s] between the offsets where the baseline is checked
        const int num_steps = static_cast<int>(std::ceil(2.0 * max_offset / kStep));
        std::vector<const ImagePair*> selected;
        for (const ImagePair& pair : pairs_) {
            bool is_good = trajectory_.Covers(pair.time1 - max_offset, pair.time1 + max_offset) &&
                           trajectory_.Covers(pair.time2 - max_offset, pair.time2 + max_offset);
            for (int i = 0; is_good && i <= num_steps; ++i) {
                const double offset = max_offset * (2.0 * i / num_steps - 1.0);
                is_good = (CameraPose(pair.time1 + offset).translation() -
                           CameraPose(pair.time2 + offset).translation()).norm() > kMinBaseline;
            }
            if (is_good) selected.push_back(&pair);
        }
        return selected;
    }

    double Cost(const std::vector<const ImagePair*>& pairs, double offset) const {
        constexpr double kMaxDistance = 3.0;  // [px] larger ones cost the same
        std::vector<double> costs(pairs.size());  // summed in order: the result does not depend on the threads
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < pairs.size(); ++i) {
            const ImagePair& pair = *pairs[i];
            const Eigen::Isometry3d T_cam2_cam1 =
                CameraPose(pair.time2 + offset).inverse() * CameraPose(pair.time1 + offset);
            const Vec3 t = T_cam2_cam1.translation();
            Mat3 t_cross;
            t_cross << 0, -t.z(), t.y(), t.z(), 0, -t.x(), -t.y(), t.x(), 0;
            const Mat3 E = t_cross * T_cam2_cam1.linear();
            double sum = 0.0;
            for (const auto& [x1, x2] : pair.matches) {
                const Vec3 line2 = E * x1, line1 = E.transpose() * x2;
                const double error = focal_length_ * x2.dot(line2);
                const double norm2 = line1.head<2>().squaredNorm() + line2.head<2>().squaredNorm();
                sum += std::min(error * error / std::max(norm2, 1e-300), kMaxDistance * kMaxDistance);
            }
            costs[i] = sum / static_cast<double>(pair.matches.size());
        }
        double sum = 0.0;
        for (const double cost : costs) sum += cost;
        return sum / static_cast<double>(costs.size());
    }

    const Trajectory& trajectory_;
    const Eigen::Isometry3d T_body_cam_;
    double focal_length_;  // [px], of a spherical camera the pixels per radian at the equator
    std::vector<ImagePair> pairs_;
};

// The images <timestamp>.jpg of the database that the trajectory has a pose for, at the timestamp + time_offset, and
// that have a match with another one.  T_body_cam is the camera in the body frame of the trajectory.
sfm::Reconstruction LoadReconstruction(const sfm::Database& database, const Trajectory& trajectory,
                                       double time_offset, const Eigen::Isometry3d& T_body_cam,
                                       const CamModel::Ptr& camera, int min_num_matches) {
    const std::vector<sfm::DatabaseImage> db_images = database.ReadImages();
    std::map<uint32_t, Eigen::Isometry3d> posed;  // T_world_body by database image id
    for (const sfm::DatabaseImage& image : db_images) {
        double time;
        Eigen::Isometry3d pose;
        if (!TimeOfImage(image.name, &time) || !trajectory.Interpolate(time + time_offset, &pose)) continue;
        CHECK(image.width == camera->w() && image.height == camera->h())
            << image.name << " is " << image.width << "x" << image.height << " in the database, the calibration "
            << camera->w() << "x" << camera->h();
        CHECK(!IsSpherical(camera->model_id()) || image.camera_model == static_cast<int>(camera->model_id()))
            << image.name << " is not " << camera->model_name() << " in the database, so its matches were verified as "
            << "those of another camera: extract the features with --ImageReader.camera_model " << camera->model_name()
            << " (COLMAP 4.1 or later)";
        posed.emplace(image.id, pose);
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
    CHECK_GE(index_of.size(), 2u) << "no two matched images have a pose: the image <timestamp>.jpg takes the "
                                      "pose at that time";

    std::vector<sfm::Image> images;
    for (const sfm::DatabaseImage& db_image : db_images) {
        const auto it = index_of.find(db_image.id);
        if (it == index_of.end()) continue;
        it->second = static_cast<uint32_t>(images.size());
        sfm::Image image;
        image.id = db_image.id;
        image.name = db_image.name;
        const Eigen::Isometry3d cam_from_world = (posed.at(db_image.id) * T_body_cam).inverse();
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
    if (!groups.principal_point.empty())  // a spherical camera has none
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

// The calibration yaml that LoadCamera reads, with the refined intrinsics.
bool SaveCalib(const fs::path& fname, const CamModel& camera, const Eigen::Isometry3d& T_body_cam) {
    std::ofstream ofs(fname);
    ofs << std::setprecision(17);
    const Mat3 R = T_body_cam.linear();
    const Vec3 t = T_body_cam.translation();
    ofs << "# run_sfm: the input T_body_cam (P_body = R P_cam + t) and the refined intrinsics\n";
    ofs << "extrin_Ric: [" << R(0, 0) << ", " << R(0, 1) << ", " << R(0, 2) << ",\n             " << R(1, 0) << ", "
        << R(1, 1) << ", " << R(1, 2) << ",\n             " << R(2, 0) << ", " << R(2, 1) << ", " << R(2, 2) << "]\n";
    ofs << "extrin_tic: [" << t.x() << ", " << t.y() << ", " << t.z() << "]  # [m]\n";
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
    bool estimate_time_offset = false;
    double max_time_offset = 2.0, max_pose_gap = 0.5;
    sfm::LidarBaOptions ba;
    po::options_description desc("run_sfm --pose_fname <file> --map_fname <file> --images_dir <dir> "
                                 "--database_fname <file> --calib_fname <file> [options]");
    // clang-format off
    desc.add_options()
        ("help,h", "show this help")
        ("pose_fname", po::value(&pose_fname), "trajectory of the body poses T_world_body (run_ba's traj_ba.txt), one \"<timestamp> x y z qx qy qz qw\" per line; the initial pose of the image <timestamp>.jpg is interpolated")
        ("map_fname", po::value(&map_fname), "merged point cloud in the world frame (run_merge's or run_mls's)")
        ("images_dir", po::value(&images_dir), "folder of the images")
        ("database_fname", po::value(&database_fname), "COLMAP database.db with the features and the verified matches of the images")
        ("calib_fname", po::value(&calib_fname), "camera yaml like config/camera/mars_lvig_hk.yaml: the intrinsics and T_body_cam")
        ("out,o", po::value(&out_dir), "output folder; default <images_dir>/../sfm")
        ("estimate_time_offset", po::value(&estimate_time_offset)->default_value(estimate_time_offset), "estimate a constant offset between the timestamps of the images and the trajectory from the matches, and interpolate the initial poses at the corrected times; 0: at the timestamps")
        ("max_time_offset", po::value(&max_time_offset)->default_value(max_time_offset), "[s] the offset is searched in +- this, and farther if it is not found there")
        ("max_pose_gap", po::value(&max_pose_gap)->default_value(max_pose_gap), "[s] no pose is interpolated between two poses that are farther apart")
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
    CHECK_GT(max_time_offset, 0.0);
    CHECK_GT(max_pose_gap, 0.0);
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

    Eigen::Isometry3d T_body_cam;
    const CamModel::Ptr initial_camera = LoadCamera(calib_fname, &T_body_cam);

    const sfm::Database database(database_fname);
    const Trajectory trajectory(LoadPoses(pose_fname), max_pose_gap);
    double time_offset = 0.0;
    if (estimate_time_offset) {
        time_offset =
            TimeOffsetEstimator(database, trajectory, T_body_cam, *initial_camera).Estimate(max_time_offset);
        LOG(INFO) << "time offset: the image stamped s was taken at s " << (time_offset < 0 ? "- " : "+ ")
                  << std::abs(time_offset) << " s";
    }
    sfm::Reconstruction recon =
        LoadReconstruction(database, trajectory, time_offset, T_body_cam, initial_camera, min_num_matches);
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
    if (!SaveTum(traj_fname, recon, T_body_cam)) LOG(FATAL) << "cannot write " << traj_fname;
    LOG(INFO) << "wrote " << traj_fname << ": the body poses of " << num_refined << " images";
    if (!SaveCalib(camera, recon.camera(), T_body_cam)) LOG(FATAL) << "cannot write " << camera;
    LOG(INFO) << "wrote " << camera << ": the refined intrinsics";
    recon.ExtractColors(images_dir);
    if (!recon.WriteColmapText(sparse.string())) LOG(FATAL) << "cannot write " << sparse;
    LOG(INFO) << "wrote " << sparse << ": cameras.txt, images.txt, points3D.txt";
    LOG(INFO) << "run_sfm took " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
              << " s";
    return 0;
}
