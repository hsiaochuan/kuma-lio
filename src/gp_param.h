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
#include "local_ba.h"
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

// The config of run_gp (config/gp/*.yaml): the sensors, the GP filter (`gp:`) and the voxel map of its LiDAR-only
// local BA (`lba:`). The sensor keys are the ones of config/resple/*.yaml.
class GpParam {
   public:
    std::string lidar_topic_;
    std::string imu_topic_;
    bool imu_enable_;  // false: LiDAR-only, the IMU topic is not read and no IMU factor enters the update
    bool ba_enable_;   // true: the LocalBA voxel map with its LiDAR-only BA (`lba:`); false: CTE-MLO's map (`octo_map:`)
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
    Vec3 cov_bg;
    Vec3 cov_ba;
    // per-sample IMU noise variances
    Vec3 cov_acc;
    Vec3 cov_gyro;

    // the local map: the adaptive voxel map of a LiDAR-only sliding-window BA (src/local_ba.h), one frame per
    // lba.frame_dt; after every BA the newest frame's pose is an observation of the end node (one Kalman update)
    LbaParam lba;
    // ba_enable false: the map of CTE-MLO; every window's registered points go in, matches get the weight w_pt
    OctoMapParam octo_map;
    bool lba_optimize;  // false: the voxel map only, no BA and no BA observation (AlignToBA)
    double fb_std_pos;  // [m] sigma of the BA position observation
    double fb_std_ort;  // [rad] sigma of the BA attitude observation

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
            ba_enable_ = GpKey<bool>(common, "ba_enable");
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
            cov_bg = GpVec3(g, "cov_bg");
            cov_ba = GpVec3(g, "cov_ba");
            cov_acc = GpVec3(g, "cov_acc");
            cov_gyro = GpVec3(g, "cov_gyro");

            const YAML::Node cm = yaml["octo_map"];
            octo_map.root_voxel = GpKey<double>(cm, "root_voxel");
            octo_map.max_layer = GpKey<int>(cm, "max_layer");
            octo_map.min_points = GpKey<int>(cm, "min_points");
            octo_map.planar_ratio = GpKey<double>(cm, "planar_ratio");
            octo_map.planar_eig = GpKey<double>(cm, "planar_eig");
            octo_map.max_dist = GpKey<double>(cm, "max_dist");
            octo_map.num_threads = num_threads;

            const YAML::Node b = yaml["lba"];
            lba.win_size = GpKey<int>(b, "win_size");
            lba.frame_dt = GpKey<double>(b, "frame_dt");
            lba.voxel_size = GpKey<double>(b, "voxel_size");
            lba.plane_eigen_ratio = GpKey<double>(b, "plane_eigen_ratio");
            lba.min_plane_size = GpKey<double>(b, "min_plane_size");
            lba.clutter_points = GpKey<int>(b, "clutter_points");
            lba.min_points = GpKey<int>(b, "min_points");
            lba.max_fix_points = GpKey<int>(b, "max_fix_points");
            lba.max_iter = GpKey<int>(b, "max_iter");
            lba.sigma_num = GpKey<double>(b, "sigma_num");
            lba.pose_var = GpKey<double>(b, "pose_var");
            lba.range_err = GpKey<double>(b, "range_err");
            lba.angle_err = GpKey<double>(b, "angle_err");
            lba.map_range = GpKey<double>(b, "map_range");
            lba.imu_coef = 0.0;  // LiDAR only
            lba.num_threads = num_threads;
            lba_optimize = GpKey<bool>(b, "optimize");
            fb_std_pos = GpKey<double>(b, "fb_std_pos");
            fb_std_ort = GpKey<double>(b, "fb_std_ort");
        } catch (const YAML::Exception& e) {
            throw std::runtime_error(config_fname + ": " + e.what());
        }
    }
};

}  // namespace kuma_lio
