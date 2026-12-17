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
//   Plane test: a node with min_points or more is a plane when lambda_0 / lambda_1 < 1 / planar_ratio, the one
//   criterion on every layer; a node that fails it is split, and every plane enters the BA.
//   Matching: among the planes whose node holds the point (in its root voxel, then in one neighbour root for the cell
//   nearest to the point), the one with the smallest |distance|, below max_dist. Without one, a plane is fitted to
//   the world means of the near_cells cells nearest to the point (of its own and the 26 neighbouring cells, within
//   near_radius) and used when every mean lies within near_fit_dist of it; it weighs a match like a map plane.
//   BA degeneracy: no update along free-pose Hessian eigenvectors with an eigenvalue below degen_eig.
//   BA (Voxel-SLAM tras_opt + LidarFactor): every plane with window points costs the smallest eigenvalue of the
//   covariance of all its points; poses (R, p) by LM, the oldest held.
//   Clearing: after a refit, a cell that holds more than clear_points points (fixed and window) and belongs to no plane
//   is removed from its root voxel; it fills again from the next frames.
struct GpBaParam {
    int win_size = 10;            // frames in the window
    double frame_dt = 0.1;        // [s] frame length (used by the caller)
    double voxel_size = 1.5;      // [m] root voxel edge
    int max_layer = 2;            // layers below the root: 2^max_layer cells per axis, at most 3
    int min_points = 5;           // a node with fewer points is not judged
    double planar_ratio = 8.0;    // plane when lambda_0 / lambda_1 < 1 / this
    int near_cells = 5;           // fallback match: a plane through the means of this many nearest cells ...
    double near_radius = 1.0;     // ... each within this of the point [m] ...
    double near_fit_dist = 0.1;   // ... and within this of the plane [m]
    double max_dist = 0.5;        // [m] point-to-plane distance of a match
    int max_fix_points = 100;     // fixed points per plane (Voxel-SLAM max_points), spread over its cells
    int max_iter = 3;             // LM iterations per BA
    double degen_eig = 0.5;       // BA: no update along free-pose Hessian eigenvectors below this (0: off)
    double pose_var = 1e-4;       // [m^2] added to every window point's covariance
    int clear_points = 0;         // a refit cell holding more points than this and in no plane is emptied (0: never)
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
    int miss = 0;              // no match: 1 no map voxel, 2 a voxel without planes, 3 every plane >= max_dist away
    bool near = false;         // matched a plane fitted to cell means (no map plane)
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
    // AddFrame in three steps, for the asynchronous feedback (lba.async_feedback): InsertFrame (the frame into the
    // map, the touched voxels refit, the factors built) and FinishFrame (marginalization, refit of every window voxel)
    // change the map and run between two odometry updates; Solve (the LM over the window poses) only reads the factors
    // and writes the window poses, so it may run in another thread while the odometry queries the map.
    void InsertFrame(int64_t time_ns, const BaPose& pose, std::vector<BaPoint> points, bool optimize);
    void Solve();
    void FinishFrame();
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
        bool in_plane = false;  // that node was a plane at the last refit
        int num = 0;            // points (fixed and window) at the last refit, and their world mean
        Vec3 mean = Vec3::Zero();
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
        int layer = 0;
        PointCluster fix;                // world frame
        std::vector<PointCluster> clus;  // by window slot, body frame
    };
    struct Root {
        std::vector<Cell> cells;
        std::vector<Plane> planes;
        std::vector<Factor> factors;  // of `planes`, as of the last refit
        std::vector<Mat9, Eigen::aligned_allocator<Mat9>> cell_cov;  // by `cells`: moments of all their points
        std::vector<int16_t> slot;    // by cell index: its position in `cells`, -1 when absent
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

    // eig ascending; lambda_0 / lambda_1 < 1 / planar_ratio
    bool Planar(const Vec3& eig) const {
        return eig[0] * param_.planar_ratio < eig[1];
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
    bool MatchNear(const Vec3& p, BaHit* hit) const;

    void BuildFactors();
    double EvaluateLidar(const PoseVec& xs, Eigen::MatrixXd* hess, Eigen::VectorXd* jact) const;
    void Optimize();

    GpBaParam param_;
    std::unordered_map<VOXEL_LOCATION, Root> map_;
    std::vector<Root*> active_;
    std::deque<Frame, Eigen::aligned_allocator<Frame>> frames_;
    std::vector<const Factor*> factors_;
    int cleared_ = 0;  // cells emptied by clear_points, in total
    bool solve_ = false;  // InsertFrame built factors for Solve
};

}  // namespace kuma_lio
