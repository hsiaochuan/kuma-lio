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
    int re_max_trials = 1;                   // times a pair is retried, see Retriangulate
    double min_angle = 1.5;                  // [deg] largest angle between the rays of a new point
    bool ignore_two_view_tracks = true;      // keypoints that match nothing but each other
};

// The functions below create, continue, complete and merge the tracks of a Reconstruction at its current poses, as
// COLMAP's IncrementalTriangulator does.  Each returns the number of observations it added or merged.

// Continue the points seen by the matches of the keypoints of an image, create points from the others.
size_t TriangulateImage(const TriangulatorOptions& options, uint32_t image, Reconstruction* recon);
// Try again the image pairs with few triangulated matches (after the poses moved).  num_retrials counts the trials of
// every pair: start with an empty one and pass it to every call.
size_t Retriangulate(const TriangulatorOptions& options, std::vector<int>* num_retrials, Reconstruction* recon);
// Add to every track the matches of its observations that reproject well, transitively.
size_t CompleteAllTracks(const TriangulatorOptions& options, Reconstruction* recon);
// Merge the points whose observations match, when all the observations agree with the merged point.
size_t MergeAllTracks(const TriangulatorOptions& options, Reconstruction* recon);

}  // namespace sfm
}  // namespace kuma_lio
