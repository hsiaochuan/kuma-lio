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

#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "cameras/camera_base.h"
#include "sfm/lidar_map.h"

namespace kuma_lio {
namespace sfm {

struct ColorizerOptions {
    double min_range = 0.5;              // [m] points nearer / farther than this to the camera are ignored
    double max_range = 50.0;             // [m]
    double depth_tolerance = 0.3;        // [m] a point this far behind the nearest one of its pixel is occluded
    int splat_radius = 2;                // [px] half size of a point in the depth image
    double consensus_tolerance = 20.0;   // [gray levels] a view this far from the median of the views of a point does
                                         // not color it (0: no vote)
    bool normalize_exposure = true;      // map the colors into the mean exposure of all the images and compress the
                                         // highlights that exceed it
    double saturation_level = 250.0;     // [gray levels] a channel this bright is only a lower bound, see
                                         // PhotometricModel
    double view_smoothness = 8.0;        // how much the points follow the choice of view of their neighbors (0: not)
    double highlight_knee = 180.0;       // [gray levels] colors are compressed above this, if any exceeds 255
    double border_margin = 0.1;          // fraction of the image over which views near the border are damped
    double max_incidence_angle = 75.0;   // [deg] between the view direction and the normal
    int max_samples_per_point = 8;       // views kept per point, half the best ones, half the least exposed of the
                                         // others; bounds the memory (at most 255)
    std::string mask_fname;              // image of the size of the images: nothing is colored from its black parts
};

struct ColorView {
    std::string image_fname;
    Eigen::Isometry3d cam_from_world;
};

/**
 * @brief Colors every point of the map from one of the images that see it: the one with the most detail on it (near,
 * frontal, away from the border) whose exposure compensated brightness agrees with the other views and that is not
 * saturated there.  The exposures of the images, their vignetting and the radiance of the points that are saturated in
 * some views come from PhotometricModel, calibrated on a subset of the points first.
 * @return the points seen by an image; the others are dropped.
 */
std::vector<ColoredPoint> ColorizeLidarMap(const ColorizerOptions& options, const LidarMap& map,
                                           const CamModel& camera, const std::vector<ColorView>& views);

}  // namespace sfm
}  // namespace kuma_lio
