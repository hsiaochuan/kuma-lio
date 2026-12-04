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
// voxel_map.hpp and thd_odometry_localmapping):
//   Every frame goes into the voxel octree as soon as it is closed (cut_voxel): each leaf keeps its fixed points
//   (world) and one point cluster per window frame (body frame of that frame). The leaves are then judged and cut
//   (recut), the window is optimized, the oldest frame of a full window becomes fixed points (margi, up to
//   max_fix_points per node), and the planes of every leaf holding window points are refit at the optimized poses
//   (plane_update) for the matches of the next frame.
//   Plane test and matching as OctoMap (src/octo_map.h): a leaf with min_points or more is a plane when
//   lambda_1 >= planar_ratio lambda_0 or lambda_0 < planar_eig; a point matches the plane of its root voxel (then of
//   one neighbour) with the smallest |distance|, below max_dist.
//   BA (Voxel-SLAM tras_opt + LidarFactor): every plane leaf with window points and lambda_0 / lambda_1 <=
//   ba_plane_ratio costs the smallest eigenvalue of the covariance of all its points; poses (R, p) by LM, the
//   oldest held.
struct GpBaParam {
    int win_size = 10;            // frames in the window
    double frame_dt = 0.05;       // [s] frame length (used by the caller)
    double voxel_size = 1.5;      // [m] root voxel edge
    int max_layer = 2;            // octree depth below the root
    int min_points = 5;           // a leaf with fewer points is not a plane
    double planar_ratio = 6.0;    // plane when lambda_1 / lambda_0 >= this ...
    double planar_eig = 0.05;     // ... or lambda_0 < this [m^2]
    double max_dist = 0.5;        // [m] point-to-plane distance of a match
    int max_fix_points = 100;     // a node stops taking marginalized points beyond this (Voxel-SLAM max_points)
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
    struct Slot {  // the points of one window frame in a node
        int id = 0;
        PointCluster clu;          // body frame of frame `id`
        Mat9 cov = Mat9::Zero();   // of the world-frame moments
        std::vector<BaPoint> pts;  // body frame, kept while the node can still be cut
    };
    struct Node {
        int layer = 0;
        bool leaf = true;
        Vec3 center = Vec3::Zero();
        double quarter = 0.0;
        std::array<std::unique_ptr<Node>, 8> leaves;
        PointCluster fix;  // world frame
        Mat9 fix_cov = Mat9::Zero();
        std::vector<BaPoint> fix_pts;  // world frame, kept while the node can still be cut
        std::vector<Slot> win;         // by frame id, ascending
        bool is_plane = false;
        Vec3 eig = Vec3::Zero();
        Vec3 plane_center = Vec3::Zero(), plane_normal = Vec3::Zero();
        Mat6 plane_var = Mat6::Zero();  // (normal, center)
    };
    struct Root {
        std::unique_ptr<Node> node;
        std::vector<const Node*> planes;  // plane leaves, for matching
        bool active = false;              // holds window points
        bool touched = false;
    };
    struct Frame {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        int id = 0;
        int64_t time_ns = 0;
        BaPose x;
        std::vector<BaPoint> points;  // body frame
    };
    struct Factor {
        PointCluster fix;                // world frame
        std::vector<PointCluster> clus;  // by window slot, body frame
    };
    using PoseVec = std::vector<BaPose, Eigen::aligned_allocator<BaPose>>;

    bool Planar(const Vec3& eig) const {
        return eig[1] >= param_.planar_ratio * eig[0] || eig[0] < param_.planar_eig;
    }
    Root& RootAt(const Vec3& pw, bool* created);
    static Node* Child(Node* node, const Vec3& pw);
    void PushWindow(Node* node, int id, const BaPoint& body, const Vec3& pw, const Mat3& var_w) const;
    void PushFix(Node* node, const BaPoint& world) const;
    bool Recut(Node* node) const;
    void Marginalize(Node* node, const Frame& frame) const;
    void CollectPlanes(const Node* node, std::vector<const Node*>* planes) const;
    void Refit(const std::vector<Root*>& roots);
    bool MatchRoot(const VOXEL_LOCATION& loc, const Vec3& p, BaHit* hit) const;

    void BuildFactors();
    double EvaluateLidar(const PoseVec& xs, Eigen::MatrixXd* hess, Eigen::VectorXd* jact) const;
    void Optimize();

    GpBaParam param_;
    std::unordered_map<VOXEL_LOCATION, Root> map_;
    std::vector<Root*> active_;
    std::deque<Frame, Eigen::aligned_allocator<Frame>> frames_;
    std::vector<Factor> factors_;
};

}  // namespace kuma_lio
