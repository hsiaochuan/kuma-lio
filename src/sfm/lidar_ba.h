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

#include "sfm/lidar_map.h"
#include "sfm/reconstruction.h"

namespace kuma_lio {
namespace sfm {

struct LidarBaOptions {
    double max_correspondence_distance = 0.3;  // [m] a point farther from the map gets no plane
    double plane_sigma = 0.02;                 // [m] distance to the plane that costs as much as 1 px of reprojection
    double plane_loss_scale = 2.0;             // Huber threshold, in sigmas
    double reproj_loss_scale = 1.0;            // [px] Cauchy
    int min_num_planes = 100;                  // with fewer planes two cameras fix the gauge instead of the map
    bool refine_focal_length = false;
    bool refine_principal_point = true;
    bool refine_extra_params = true;  // the distortion
    int max_num_iterations = 50;
};

/**
 * @brief Bundle adjustment of every pose, point and the intrinsics with the reprojection errors, plus the distance of
 * every 3D point to the plane of the LiDAR map nearest to it.  The map is fixed: it sets position, orientation and
 * scale.  Removes the observations behind their camera first.  Fatal if the camera model is not supported.
 */
void LidarBundleAdjust(const LidarBaOptions& options, const LidarMap& map, Reconstruction* reconstruction);

// The positions in CamModel::params() of fx, fy / cx, cy / w, h (of a spherical camera, they are never refined) / the
// rest, from CamModel::params_info().
struct CameraParamGroups {
    std::vector<int> focal, principal_point, size, extra;
};
CameraParamGroups GetParamGroups(const CamModel& camera);

}  // namespace sfm
}  // namespace kuma_lio
