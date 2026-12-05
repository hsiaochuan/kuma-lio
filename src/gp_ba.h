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

#include <array>
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

#include "common_lib.h"
#include "point_cluster.h"

namespace kuma_lio {

// The local map and LiDAR-only sliding-window BA of run_gp (no IMU), after Voxel-SLAM (tmp/Voxel-SLAM,
// voxel_map.hpp and thd_odometry_localmapping), on the flat voxel layout of LocalBA (src/local_ba.h):
//   A root voxel is a fixed grid of 2^max_layer cells per axis; each cell keeps its fixed points (world) and one point
//   cluster per window frame (body frame of that frame). Every frame goes into its cells as soon as it is closed
//   (cut_voxel). A refit walks the layers top down over the cell sums: a node is judged only when its parent was not
//   planar, a planar node is a plane (recut, but judged afresh at every refit, so a cut node can be a plane again).
//   The window is optimized, the oldest frame of a full window becomes fixed points (margi), and every voxel holding
//   window points is refit at the optimized poses (plane_update) for the matches of the next frame.
//   Fixed points: max_fix_points per plane as in Voxel-SLAM, spread evenly over the cells of the node the cell ended
//   in at the last refit (a layer-0 plane of 64 cells takes 2 per cell, a layer-2 one 100).
//   Plane test and matching as OctoMap (src/octo_map.h): a node with min_points or more is a plane when
//   lambda_1 >= planar_ratio lambda_0 or lambda_0 < planar_eig; a point matches the plane of its root voxel (then of
//   one neighbour) with the smallest |distance|, below max_dist.
//   BA (Voxel-SLAM tras_opt + LidarFactor): every plane with window points and lambda_0 / lambda_1 <=
//   ba_plane_ratio costs the smallest eigenvalue of the covariance of all its points; poses (R, p) by LM, the
//   oldest held.
struct GpBaParam {
    int win_size = 10;            // frames in the window
    double frame_dt = 0.1;        // [s] frame length (used by the caller)
    double voxel_size = 1.5;      // [m] root voxel edge
    int max_layer = 2;            // layers below the root: 2^max_layer cells per axis, at most 3
    int min_points = 5;           // a node with fewer points is not a plane
    double planar_ratio = 6.0;    // plane when lambda_1 / lambda_0 >= this ...
    double planar_eig = 0.05;     // ... or lambda_0 < this [m^2]
    double max_dist = 0.5;        // [m] point-to-plane distance of a match
    int max_fix_points = 100;     // fixed points per plane (Voxel-SLAM max_points), spread over its cells
    double ba_plane_ratio = 0.12;  // a plane enters the BA when lambda_0 / lambda_1 <= this (Voxel-SLAM tras_opt)
    int max_iter = 3;             // LM iterations per BA
    double pose_var = 1e-4;       // [m^2] added to every window point's covariance
    int num_threads = 4;
};

struct BaPoint {
    Vec3 p = Vec3::Zero();
    Mat3 var = Mat3::Zero();
};

struct BaPose {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Mat3 R = Mat3::Identity();
    Vec3 p = Vec3::Zero();
};

struct BaHit {
    Vec3 normal = Vec3::Zero();
    double d = 0.0;            // normal . x + d = 0
    double plane_sigma = 0.0;  // variance of the point-to-plane distance due to the plane
};

class GpBA {
   public:
    explicit GpBA(const GpBaParam& param);
    ~GpBA();
    // World points with isotropic variance `var`, as fixed points.
    void InitMap(const std::vector<Vec3>& points, double var);
    // One frame of body-frame points at `pose`: into the map, then BA (optimize = true, two frames or more),
    // marginalization of a full window, and the planes refit.
    void AddFrame(int64_t time_ns, const BaPose& pose, std::vector<BaPoint> points, bool optimize);
    const BaPose& Newest() const { return frames_.back().x; }
    // The plane closest to the world point `p` (normal . x + d = 0), with its uncertainty along the normal.
    bool Query(const Vec3& p, BaHit* hit) const;

   private:
    using Mat6 = Eigen::Matrix<double, 6, 6>;
    using Mat9 = Eigen::Matrix<double, 9, 9>;
    struct Cluster {  // the points of one window frame in a cell, body frame
        int id = 0;
        PointCluster clu;
    };
    struct Cell {
        int idx = 0;   // (ix << 2L) | (iy << L) | iz, L = max_layer
        int leaf = 0;  // the node it ended in at the last refit: layer * 8^L + node
        PointCluster fix;  // world frame
        std::vector<Cluster> win;  // by frame id, ascending
        std::vector<Mat9, Eigen::aligned_allocator<Mat9>> win_cov;  // of the world-frame moments, by `win`
    };
    struct Plane {
        int layer = 0, node = 0;
        Vec3 center = Vec3::Zero(), normal = Vec3::Zero();
        Mat6 var = Mat6::Zero();  // (normal, center)
    };
    struct Factor {
        PointCluster fix;                // world frame
        std::vector<PointCluster> clus;  // by window slot, body frame
    };
    struct Root {
        std::vector<Cell> cells;
        std::vector<Plane> planes;
        std::vector<Factor> factors;  // of `planes`, as of the last refit
        std::vector<Mat9, Eigen::aligned_allocator<Mat9>> cell_cov;  // by `cells`: moments of all their points
        bool active = false;          // listed in active_
        bool dirty = false;           // took points since the last refit
    };
    struct Scratch {  // per-node sums of one layer of one root
        std::vector<PointCluster> node_fix, node_win;  // node_win: by node, then window slot (body frame)
        std::vector<char> split, touched;
    };
    struct Frame {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        int id = 0;
        int64_t time_ns = 0;
        BaPose x;
        std::vector<BaPoint> points;  // body frame
    };
    using PoseVec = std::vector<BaPose, Eigen::aligned_allocator<BaPose>>;

    bool Planar(const Vec3& eig) const {
        return eig[1] >= param_.planar_ratio * eig[0] || eig[0] < param_.planar_eig;
    }
    int NodeOf(int idx, int layer) const {
        const int L = param_.max_layer, s = L - layer, mask = (1 << L) - 1;
        return (((idx >> (2 * L)) >> s) << (2 * layer)) | ((((idx >> L) & mask) >> s) << layer) | ((idx & mask) >> s);
    }
    int CellIndex(const Vec3& pw, const VOXEL_LOCATION& loc) const;
    Cell& CellAt(const Vec3& pw, Root** root = nullptr, int* index = nullptr);
    void RefitRoot(Root* root, Scratch* scratch) const;
    void Refit(bool dirty_only);
    void Marginalize(const Frame& frame);
    bool MatchRoot(const VOXEL_LOCATION& loc, const Vec3& p, BaHit* hit) const;

    void BuildFactors();
    double EvaluateLidar(const PoseVec& xs, Eigen::MatrixXd* hess, Eigen::VectorXd* jact) const;
    void Optimize();

    GpBaParam param_;
    std::unordered_map<VOXEL_LOCATION, Root> map_;
    std::vector<Root*> active_;
    std::deque<Frame, Eigen::aligned_allocator<Frame>> frames_;
    std::vector<const Factor*> factors_;
};

}  // namespace kuma_lio
