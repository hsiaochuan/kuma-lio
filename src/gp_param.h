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

#pragma once

#include <glog/logging.h>
#include <yaml-cpp/yaml.h>

#include "common_lib.h"
#include "octo_map.h"
#include "gp_ba.h"
#include "pointcloud_preprocess.h"
#include "pose3.h"

namespace kuma_lio {

// A key every config/gp/*.yaml has: no optional keys, no silent defaults.
template <typename T>
T GpKey(const YAML::Node& node, const char* key) {
    const YAML::Node value = node[key];
    CHECK(value.IsDefined()) << "config key missing: " << key;
    return value.as<T>();
}
inline Vec3 GpVec3(const YAML::Node& node, const char* key) { return VecFromArray(GpKey<std::vector<double>>(node, key)); }

// The config of run_gp (config/gp/*.yaml): sensors, GP filter (`gp:`), and local mapping (`octo_map:`, `lba:`).
class GpParam {
   public:
    std::string lidar_topic_;
    std::string imu_topic_;
    bool imu_enable_;  // false: LiDAR-only, the IMU topic is not read and no IMU factor enters the update
    bool ba_enable_ = false;
    GpBaParam ba;  // `lba:` block, read when ba_enable
    bool ba_optimize = true;
    bool ba_async = false;  // lba.async_feedback: the BA runs in a worker thread, its delayed result reaches the state
                            // through the Gamma recursion (paper Sec. VI-B); false: the BA runs inline (N = 0)
    double fb_std_pos = 0.01;  // regularisation scales for the end-pose feedback [m, rad]
    double fb_std_ort = 0.01;
    bool acc_ratio_;
    double lidar_time_offset_;

    int num_threads;
    std::string lidar_type;
    int livox_tag_mask = 0x3F;
    double blind;
    int point_filter_num;
    float det_range_;
    Pose3 extrin_il_ = Pose3::Identity();
    bool bag_save_en_;

    // the GP filter
    int64_t dt_ns;         // node spacing, 1 / node_hz [s]
    double ds_scan_voxel;  // per-scan uniform-sampling leaf [m], 0: off
    double ds_window_voxel;  // per-window voxel-grid leaf, the centroid per voxel (CTE-MLO's VoxelGrid) [m], 0: off
    double w_pt;           // constant part of the point-to-plane variance (Voxel-SLAM's 0.0005) [m^2]
    double uncertainty_scale;  // blend [0,1] between constant and scan-normalized adaptive LiDAR weights
    double range_err;       // LiDAR range standard deviation [m]
    double angle_err;       // LiDAR beam angular standard deviation [deg]
    double map_pose_var;    // pose variance added to every registered map point [m^2]
    double max_residual;   // a matched point is used when |z| < max_residual or H P H^T < its variance [m]
    double imu_acc_chi2;   // gate on the accelerometer's Mahalanobis distance^2 (3 dof)
    double qc_pos;         // PSD of the jerk (WNOJ position prior) [m^2/s^5]
    double qc_rot;         // PSD of the angular acceleration (local WNOA attitude prior) [rad^2/s^3]
    double qc_bg;          // PSD of the gyroscope bias random walk [rad^2/s^3]
    double qc_ba;          // PSD of the accelerometer bias random walk [m^2/s^5]
    // prior variances of the first node
    double P0_rot;
    double P0_omega;
    double P0_pos;
    double P0_vel;
    double P0_acc;
    Vec3 P0_bg;
    Vec3 P0_ba;
    // per-sample IMU noise variances
    Vec3 cov_acc;
    Vec3 cov_gyro;

    // Every window's registered points enter this adaptive OctoMap.
    OctoMapParam octo_map;

    PreprocessParam Preprocess() const {
        PreprocessParam p;
        p.livox_tag_mask = livox_tag_mask;
        p.point_filter_num = point_filter_num;
        p.blind = blind;
        p.det_range_ = det_range_;
        return p;
    }

    void LoadFromYaml(const std::string& config_fname) {
        const YAML::Node yaml = YAML::LoadFile(config_fname);
        try {
            const YAML::Node common = yaml["common"];
            lidar_topic_ = GpKey<std::string>(common, "lid_topic");
            imu_topic_ = GpKey<std::string>(common, "imu_topic");
            imu_enable_ = GpKey<bool>(common, "imu_enable");
            ba_enable_ = common["ba_enable"].as<bool>(false);
            acc_ratio_ = GpKey<bool>(common, "acc_ratio");
            lidar_time_offset_ = GpKey<double>(common, "lidar_time_offset");

            num_threads = GpKey<int>(yaml, "num_threads");
            lidar_type = GpKey<std::string>(yaml, "lidar_type");
            livox_tag_mask = GpKey<int>(yaml, "livox_tag_mask");
            blind = GpKey<double>(yaml, "blind");
            point_filter_num = GpKey<int>(yaml, "point_filter_num");
            det_range_ = GpKey<float>(yaml, "det_range");
            extrin_il_.q_ = RotationFromArray(GpKey<std::vector<double>>(yaml, "extrin_R_il"));
            extrin_il_.t_ = GpVec3(yaml, "extrin_t_il");
            bag_save_en_ = GpKey<bool>(yaml, "bag_save_en");

            const YAML::Node g = yaml["gp"];
            dt_ns = S_TO_NS(1.0 / GpKey<double>(g, "node_hz"));
            ds_scan_voxel = GpKey<double>(g, "ds_scan_voxel");
            ds_window_voxel = GpKey<double>(g, "ds_window_voxel");
            w_pt = GpKey<double>(g, "w_pt");
            uncertainty_scale = g["uncertainty_scale"] ? GpKey<double>(g, "uncertainty_scale") : 1.0;
            CHECK_GE(uncertainty_scale, 0.0);
            CHECK_LE(uncertainty_scale, 1.0);
            range_err = GpKey<double>(g, "range_err");
            angle_err = GpKey<double>(g, "angle_err");
            map_pose_var = GpKey<double>(g, "map_pose_var");
            max_residual = GpKey<double>(g, "max_residual");
            imu_acc_chi2 = GpKey<double>(g, "imu_acc_chi2");
            qc_pos = GpKey<double>(g, "qc_pos");
            qc_rot = GpKey<double>(g, "qc_rot");
            qc_bg = GpKey<double>(g, "qc_bg");
            qc_ba = GpKey<double>(g, "qc_ba");
            P0_rot = GpKey<double>(g, "P0_rot");
            P0_omega = GpKey<double>(g, "P0_omega");
            P0_pos = GpKey<double>(g, "P0_pos");
            P0_vel = GpKey<double>(g, "P0_vel");
            P0_acc = GpKey<double>(g, "P0_acc");
            P0_bg = GpVec3(g, "P0_bg");
            P0_ba = GpVec3(g, "P0_ba");
            cov_acc = GpVec3(g, "cov_acc");
            cov_gyro = GpVec3(g, "cov_gyro");

            if (ba_enable_) {
                const YAML::Node b = yaml["lba"];
                ba.win_size = GpKey<int>(b, "win_size");
                ba.frame_dt = GpKey<double>(b, "frame_dt");
                ba.voxel_size = GpKey<double>(b, "voxel_size");
                ba.max_layer = GpKey<int>(b, "max_layer");
                ba.min_points = GpKey<int>(b, "min_points");
                ba.planar_ratio = GpKey<double>(b, "planar_ratio");
                ba.near_cells = GpKey<int>(b, "near_cells");
                ba.near_radius = GpKey<double>(b, "near_radius");
                ba.near_fit_dist = GpKey<double>(b, "near_fit_dist");
                ba.max_dist = GpKey<double>(b, "max_dist");
                ba.max_fix_points = GpKey<int>(b, "max_fix_points");
                ba.max_iter = GpKey<int>(b, "max_iter");
                ba.degen_eig = GpKey<double>(b, "degen_eig");
                ba.pose_var = GpKey<double>(b, "pose_var");
                ba.clear_points = GpKey<int>(b, "clear_points");
                ba.num_threads = num_threads;
                ba_optimize = GpKey<bool>(b, "optimize");
                ba_async = b["async_feedback"].as<bool>(false);
                fb_std_pos = GpKey<double>(b, "fb_std_pos");
                fb_std_ort = GpKey<double>(b, "fb_std_ort");
                CHECK_GT(fb_std_pos, 0.0);
                CHECK_GT(fb_std_ort, 0.0);
                CHECK_GT(ba.frame_dt, 0.0);
            }

            const YAML::Node cm = yaml["octo_map"];
            octo_map.root_voxel = GpKey<double>(cm, "root_voxel");
            octo_map.max_layer = GpKey<int>(cm, "max_layer");
            octo_map.min_points = GpKey<int>(cm, "min_points");
            octo_map.planar_ratio = GpKey<double>(cm, "planar_ratio");
            octo_map.planar_eig = GpKey<double>(cm, "planar_eig");
            octo_map.max_dist = GpKey<double>(cm, "max_dist");
            octo_map.num_threads = num_threads;

        } catch (const YAML::Exception& e) {
            throw std::runtime_error(config_fname + ": " + e.what());
        }
    }
};

}  // namespace kuma_lio
