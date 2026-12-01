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

// The local map of CTE-MLO (OCTO_TREE / cut_voxel / h_share_model of its laserMapping.cpp): root voxels of
// root_voxel, each an octree down to max_layer. A node keeps only the running mean and covariance of every point it
// absorbed (raw points are dropped after each update, nothing is ever removed); it is a plane when
// lambda_1 / lambda_0 >= planar_ratio or lambda_0 < planar_eig, else its new points go to its children (dropped at
// the deepest layer). A point is matched to the plane of its root voxel with the smallest |distance|, accepted below
// max_dist; failing that, once more in the neighbour across the near faces.

#pragma once

#include <memory>
#include <unordered_map>
#include <vector>

#include "common_lib.h"

namespace kuma_lio {

struct OctoMapParam {
    double root_voxel = 1.5;   // [m] root voxel edge
    int max_layer = 2;         // octree depth below the root
    int min_points = 5;        // a node with fewer points waits for more
    double planar_ratio = 6.0;  // plane when lambda_1 / lambda_0 >= this ...
    double planar_eig = 0.05;   // ... or lambda_0 < this [m^2]
    double max_dist = 0.5;      // [m] point-to-plane distance of a match
    int num_threads = 4;
};

class OctoMap {
   public:
    explicit OctoMap(const OctoMapParam& param);
    // world points into the map; the touched root voxels are refit
    void Insert(const std::vector<Vec3>& points);
    // the plane closest to p (normal . x + d = 0), with dist = normal . p + d
    bool Query(const Vec3& p, Vec3* normal, double* d, double* dist) const;
    size_t NumRoots() const { return map_.size(); }

   private:
    struct Node {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        bool exists = false;
        Vec3 center = Vec3::Zero();  // of the node's cube
        double quarter = 0.0;        // a quarter of its edge
        Vec3 sum = Vec3::Zero();
        Mat3 sum_ppt = Mat3::Zero();
        int n = 0;                   // points absorbed into sum, sum_ppt
        std::vector<Vec3> pending;   // inserted, not yet absorbed
    };
    struct Plane {
        Vec3 center, normal;
    };
    struct Root {
        explicit Root(int max_layer);
        // Complete, level-major octree storage: layer l has 8^l slots and
        // child(octant) = 8 * parent + octant. Only slots with exists=true
        // have ever received a point.
        std::vector<std::vector<Node>> layers;
        std::vector<Plane> planes;  // every plane of the tree, refit on each update
        bool touched = false;
    };
    void RefitRoot(Root* root) const;
    bool MatchRoot(const VOXEL_LOCATION& loc, const Vec3& p, Vec3* normal, double* d, double* dist) const;

    OctoMapParam param_;
    std::unordered_map<VOXEL_LOCATION, std::unique_ptr<Root>> map_;
};

}  // namespace kuma_lio
