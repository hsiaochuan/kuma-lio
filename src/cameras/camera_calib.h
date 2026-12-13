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

#include <Eigen/Geometry>
#include <sstream>
#include <string>
#include <vector>

#include "cameras.h"

namespace kuma_lio {

/**
 * @brief Reads the calibration yaml of a camera: returns its intrinsics, never nullptr, and sets T_imu_cam.
 *   extrin_Ric, extrin_tic: T_imu_cam, P_imu = R P_cam + t (3x3 row major, 9 values; 3 values [m])
 *   camera: a COLMAP cameras.txt line, "CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]"
 * Fatal if an entry is missing or wrong.
 */
inline CamModel::Ptr LoadCamera(const std::string& fname, Eigen::Isometry3d* T_imu_cam) {
    std::vector<double> r, t;
    std::string camera_line;
    try {
        const YAML::Node y = YAML::LoadFile(fname);
        r = y["extrin_Ric"].as<std::vector<double>>();
        t = y["extrin_tic"].as<std::vector<double>>();
        camera_line = y["camera"].as<std::string>();
    } catch (const YAML::Exception& e) {
        LOG(FATAL) << "cannot read extrin_Ric, extrin_tic and camera from " << fname << ": " << e.what();
    }
    CHECK(r.size() == 9 && t.size() == 3) << "extrin_Ric must have 9 values and extrin_tic 3 in " << fname;
    const Eigen::Matrix3d R = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(r.data());
    CHECK(R.isUnitary(1e-3) && R.determinant() > 0.0) << "extrin_Ric is not a rotation in " << fname;

    // normalized: a calibration printed with a few digits is not exactly orthonormal
    *T_imu_cam = Eigen::Translation3d(t[0], t[1], t[2]) * Eigen::Quaterniond(R).normalized();
    std::istringstream stream(camera_line);
    CamModel::Ptr camera = ReadCameraFromCamerasText(stream);
    CHECK(camera != nullptr) << "no camera in the camera entry of " << fname;
    return camera;
}

}  // namespace kuma_lio
