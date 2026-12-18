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

// The visual bundle adjustment of LVBA (Li et al., "LVBA: LiDAR-Visual Bundle Adjustment for RGB Point Cloud
// Mapping", 2024, Sec. II-C).  The paper does not give its parameter values: these are ours.
struct LvbaOptions {
    int num_levels = 4;            // of the image pyramid, optimized from the coarsest one to the original images
    int patch_size = 5;            // N: the patch has N x N pixels of the current level
    int grid_cells = 10;           // the image is divided into grid_cells x grid_cells cells, one local point each
    double min_score = 1.0;        // [gray levels] a cell whose best |DoG| is below this gets no point
    double dog_sigma1 = 1.0;       // [px of the level] the difference of Gaussians, sigma2 / sigma1 = 1.6 as Marr and
    double dog_sigma2 = 1.6;       // Hildreth
    double alpha0 = 0.5;           // |n . view direction| of the reference frame, Eq. (2)
    double alpha1 = 0.5;           // |d . z| of a target frame, Eq. (3)
    double alpha2 = 0.5;           // |d . n| of a target frame
    double alpha3 = 0.5;           // NCC of the two patches
    int window = 5;                // local visibility: the frames at most this many before or after the reference
    double visibility_voxel = 1.0;  // [m] of the global visibility map
    int max_global_targets = 10;   // of a global point, spread over the candidates by frame index
    double min_range = 0.3;        // [m] map points nearer or farther than this to a camera are not seen by it
    double max_range = 30.0;       // [m]
    double depth_tolerance = 0.05;  // relative: a map point this much behind the nearest one of its pixel is occluded
    double huber = 10.0;           // [gray levels] RMS over the patch of the residual where the Huber loss starts
    int max_num_iterations = 30;   // Levenberg-Marquardt, per pyramid level
    bool estimate_exposure = true;  // the relative exposure times; the first frame keeps 1
};

struct LvbaFrame {
    std::string image_fname;
    Eigen::Quaterniond q_world_cam;  // the camera pose T = (R, t) of the paper
    Eigen::Vector3d t_world_cam;
    double exposure = 1.0;  // relative exposure time epsilon
};

/**
 * @brief Refines the camera poses (and relative exposure times) of the frames by the photometric bundle adjustment of
 * LVBA on the planar points of a fixed LiDAR map: local scene points chosen per image grid cell by their DoG score and
 * seen by the frames of a sliding window, global scene points (the best one of each voxel of a visibility map) seen by
 * all the frames of their voxel, patches warped by the plane homography of Eq. (7) and the exposure-normalized cost
 * of Eq. (8), coarse to fine.  The frames must be in the order of time.
 *
 * Differences forced by the inputs: there are no LiDAR scans, so the LiDAR BA of Sec. II-B is not run (the map is
 * taken as it is) and the points a frame sees, for the local points and the visibility map, are those of the map that
 * a depth buffer at the current camera pose keeps.  Only pinhole cameras without distortion.
 */
void RunLvba(const LvbaOptions& options, const LidarMap& map, const CamModel& camera, std::vector<LvbaFrame>* frames);

}  // namespace sfm
}  // namespace kuma_lio
