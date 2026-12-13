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

#include <unordered_set>
#include <vector>

#include "sfm/reconstruction.h"

namespace kuma_lio {
namespace sfm {

struct TriangulatorOptions {
    double create_max_angle_error = 2.0;    // [deg] inliers of a new point
    double continue_max_angle_error = 2.0;  // [deg] a keypoint that joins the point of its match
    double merge_max_reproj_error = 4.0;    // [px] of every observation of both tracks at the merged point
    double complete_max_reproj_error = 4.0;  // [px]
    int complete_max_transitivity = 5;       // matches of matches of ... a track that completion follows
    double re_max_angle_error = 5.0;         // [deg] continue_max_angle_error of Retriangulate
    double re_min_ratio = 0.2;               // image pairs with a smaller ratio of triangulated matches are retried
    int re_max_trials = 1;                   // times a pair is retried, over the life of the Triangulator
    double min_angle = 1.5;                  // [deg] largest angle between the rays of a new point
    bool ignore_two_view_tracks = true;      // keypoints that match nothing but each other
};

/**
 * @brief Creates, continues, completes and merges the tracks of a Reconstruction at its current poses, as COLMAP's
 * IncrementalTriangulator does.  Every function returns the number of observations it added or merged.
 */
class Triangulator {
   public:
    explicit Triangulator(Reconstruction* reconstruction)
        : rec_(*reconstruction), num_retrials_(rec_.graph().pairs().size(), 0) {}

    // Continue the points seen by the matches of the keypoints of an image, create points from the others.
    size_t TriangulateImage(const TriangulatorOptions& options, uint32_t image);
    // Try again the image pairs with few triangulated matches (after the poses moved).
    size_t Retriangulate(const TriangulatorOptions& options);
    // Add to every track the matches of its observations that reproject well, transitively.
    size_t CompleteAllTracks(const TriangulatorOptions& options);
    // Merge the points whose observations match, when all the observations agree with the merged point.
    size_t MergeAllTracks(const TriangulatorOptions& options);

   private:
    size_t Create(const TriangulatorOptions& options, std::vector<Observation> observations);
    size_t Continue(double max_angle_error, const Observation& ref, const std::vector<Observation>& matches);
    size_t Complete(const TriangulatorOptions& options, Point3DId id);
    size_t Merge(const TriangulatorOptions& options, Point3DId id);
    // LO-RANSAC over the pairs of observations, with an angular residual.  False without a point that two
    // observations agree on.
    bool EstimatePoint(const TriangulatorOptions& options, const std::vector<Observation>& observations, Vec3* xyz,
                       std::vector<char>* inliers) const;
    // Linear triangulation; false if it lies behind a camera or no two rays are min_angle [rad] apart.
    bool Triangulate(const std::vector<Observation>& observations, double min_angle, Vec3* xyz) const;
    double AngularError(const Observation& obs, const Vec3& xyz) const;  // [rad]

    Reconstruction& rec_;
    std::vector<int> num_retrials_;                 // per image pair
    std::unordered_set<uint64_t> merge_trials_;  // pairs of points already tried by MergeAllTracks
};

}  // namespace sfm
}  // namespace kuma_lio
