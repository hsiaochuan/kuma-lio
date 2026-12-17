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

// The recursive Gaussian-process LiDAR-inertial estimator of doc gp_recursive_estimator.pdf, Scheme C (Section 8):
// the state is the pair of GP nodes bracketing the current window, attitude written as rotation increments from a
// frozen anchor, so the whole state is Euclidean and an additive IEKF updates it; the anchor's uncertainty is dropped
// at every shift (as RESPLE). Registered points go to OctoMap or the GpBA map (src/gp_ba.h), selected by ba_enable.
//   priors: position WNOJ (quintic Hermite bridge), attitude local WNOA (cubic Hermite bridge), the biases (one pair per window, constant inside it) random walk from window to window.
//   window k = [t_{k-1}, t_k): every LiDAR point and IMU sample in it is a function of the two nodes through the GP
//   interpolation; after the update node k-1 is dropped (its attitude becomes the anchor) and node k+1 is predicted.

#pragma once

#include <future>
#include <utility>
#include <vector>

#include <glog/logging.h>
#include <pcl/common/transforms.h>

#include "common_lib.h"
#include "eigen_type.h"
#include "gp_param.h"
#include "time_profiler.h"
#include "timer.h"

#include "gp_model.h"

namespace kuma_lio {
struct GpPointData {
    Vec3 point_body;
    Vec3 point_world;
    int64_t time_ns;
    gp::Coeff coeff;
    Vec3 ppl_normal;
    double ppl_d;
    double z;  // residual h(x)
    Mat3 body_cov;   // covariance of point_body (range and beam direction errors)
    Mat3 world_cov;  // of point_world, with the attitude it was registered with
    double r_var;    // variance of the point-to-plane residual (Voxel-SLAM: w_pt + plane + point)
    gp::Row42 H;
    bool if_valid = false;  // matched to a map plane
    bool if_used = false;   // and passed the innovation gate
    int miss = 0;           // GpBA: why unmatched (BaHit::miss)
    bool near = false;      // GpBA: matched a plane of cell means
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};
struct GpImuData {
    int64_t time_ns;
    Vec3 gyro;
    Vec3 accel;
    gp::Coeff coeff;
    Eigen::Matrix<double, 6, gp::NY> H;
    Eigen::Matrix<double, 6, 1> z;  // residual h(x) - measurement: acc | gyro
    bool if_acc_valid = true;
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

// PCL VoxelGrid as CTE-MLO applies it to every window: one point per voxel of the floor(p / leaf) grid, the mean
// of its points' position, intensity and time
void UniformSample(PointCloud& cloud, double leaf);

class GP_LIO {
   public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    static constexpr double GRAVITY_NORM = 9.81;
    static constexpr int kMinParallelPoints = 128;

    void Init();
    void SeedMap(const std::vector<Vec3>& world_points);
    // the prior of node 0 at t0 (attitude R0 as the anchor, gyroscope bias bg0, everything else zero), then the
    // prediction of node 1 and of the window biases
    void InitState(const Eigen::Quaterniond& R0, int64_t t0_ns, const Vec3& bg0);
    // the IEKF update of the window [t_{k-1}, t_k) with every measurement in it
    void ProcessMeasurement(MeasureGroup& measures);
    // marginalise node k-1 (freeze it as the anchor) and predict node k+1
    void Shift();

    int64_t WindowEndNs() const { return t_cur_ns; }
    // lba.async_feedback: waits for a running BA and applies it (end of the run)
    void FlushBA();
    // lba.async_feedback: the end-node poses of earlier windows corrected by the last delayed BA, (end time, pose);
    // the caller replaces them in its output trajectory
    using PoseCorrections =
        std::vector<std::pair<int64_t, Eigen::Isometry3d>, Eigen::aligned_allocator<std::pair<int64_t, Eigen::Isometry3d>>>;
    PoseCorrections TakeCorrections();
    // diagnostics of the BA feedback, written by GpMapping at the end:
    //   prior_residual_: per window (end time [ns], points used, RMS and median |point-to-plane residual| [m] at the
    //                    predicted state, i.e. the first iteration, and RMS after the update)
    //   discrepancy_:    per applied BA (frame closure time [ns], |e_p| [m], |e_r| [rad]) of eq. (discrepancy)
    std::vector<std::array<double, 5>> prior_residual_;
    std::vector<std::array<double, 3>> discrepancy_;
    //   ba_poses_:       per applied BA (frame closure time [ns], odometry end pose p q(xyzw), BA-refined pose p q)
    std::vector<std::array<double, 15>> ba_poses_;
    //   fb_velocity_:    per applied feedback (current window end [ns], end-node velocity v_W before, after)
    std::vector<std::array<double, 7>> fb_velocity_;
    //   fb_p2pl_:        per applied feedback: current window end [ns], points of the current window on a plane of the
    //                    refitted map with the state before / after / both, mean |r| before / after, rms r before /
    //                    after (over the points on a plane both times)
    std::vector<std::array<double, 8>> fb_p2pl_;
    // the pose of node 1 (m = 1) or node 0 (m = 0) of the current window
    Eigen::Isometry3d NodePose(int m) const;
    // the body angular velocity (head) and the world velocity (tail) of node m of the current window
    Eigen::Matrix<double, 6, 1> NodeRates(int m) const { return (Eigen::Matrix<double, 6, 1>() << x.segment<3>(m * gp::NX + gp::kW), x.segment<3>(m * gp::NX + gp::kV)).finished(); }

    gp::Coeff MakeCoeff(int64_t t_ns) const;
    // the in-window state at the current estimate (x and the anchor)
    void Interpolate(const gp::Coeff& c, gp::Interp& out, bool jacobian) const { Interpolate(c, x, out, jacobian); }
    // the same for the window state xs: node 0's attitude is anchor_ * Exp(xs phi0)
    void Interpolate(const gp::Coeff& c, const gp::Vec42& xs, gp::Interp& out, bool jacobian) const;

    std::shared_ptr<GpParam> param;
    Vec3 gravity = Vec3(0, 0, GRAVITY_NORM);  // a_world + gravity is the specific force in the world frame

    Eigen::aligned_deque<GpPointData> pt_meas;
    Eigen::aligned_deque<GpImuData> imu_meas;

   private:
    friend struct GpLioTest;  // the finite-difference Jacobian check
    int Match();
    void IterativeUpdate();
    // builds N = H^T W H and b = H^T W r at the current estimate; returns the number of LiDAR rows used
    int BuildSystem(const gp::Mat42& P_prior, gp::Mat42& N, gp::Vec42& b);
    void PrepLiDAR(GpPointData& pt) const;
    void PrepIMU(GpImuData& imu, const gp::Mat42& P_prior) const;
    // the prediction of the next node from the current one: mean, F and G Q G^T
    void PredictNode(const gp::Vec18& xk, gp::Vec18& xn, gp::Mat18& F, gp::Mat18& GQGt) const;
    // the window (node k, node k+1, biases) from the retained (node k, biases) with covariance Pr: node k+1 and the
    // biases of the new window are predicted, the biases random-walk by one node spacing
    void SetWindow(const gp::Vec18& xk, const gp::Vec6& bias, const gp::MatR& Pr);

    Eigen::Quaterniond anchor_ = Eigen::Quaterniond::Identity();  // R_bar
    gp::Vec42 x = gp::Vec42::Zero();
    gp::Mat42 P = gp::Mat42::Zero();
    int64_t t_prev_ns = 0, t_cur_ns = 0;
    double dt_s = 0.0;
    int64_t num_window_ = 0;
    int64_t match_count_[5] = {0, 0, 0, 0, 0};  // GpBA points of the final match: matched, miss 1 / 2 / 3, matched by cell means

    std::unique_ptr<OctoMap> octo_map;
    std::unique_ptr<GpBA> gp_ba_;
    int64_t frame_period_ns_ = 0, last_frame_ns_ = 0;
    std::vector<BaPoint> ba_points_;  // world points registered since the last BA frame

    void InsertMapPoints();
    void UpdateBAFrame();
    void CorrectFromBA(const BaPose& refined);

    // lba.async_feedback (paper Sec. VI-B). The BA of the frame closed at window k runs in ba_job_ while the odometry
    // goes on; Gamma (42 x 6) follows the windows k..k+N: Gamma_k = P_k|k G^T at the closure, then A (Shift) and
    // (I - K H) = (I + P N)^-1 (IterativeUpdate) per window. When it returns at window k+N, xi from the discrepancy of
    // the refined and the saved end pose corrects x by Gamma xi, every earlier window by its own Gamma, and the points
    // of the accumulating frame are re-evaluated with the corrected windows.
    struct BaWindow {  // one window since the closure: its estimate before the correction and its points
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        int64_t t_end_ns = 0;
        gp::Vec42 x;
        Eigen::Quaterniond anchor;
        Eigen::Matrix<double, gp::NY, 6> gamma;
        size_t first = 0;  // its points in ba_points_
        std::vector<Vec3> body;
        std::vector<Mat3> body_cov;
        std::vector<gp::Coeff> coeff;
    };
    void UpdateBAFrameAsync();
    void ApplyBA();
    // G: the end-node pose (p, attitude) with respect to the window state, without the D of the discrepancy
    Eigen::Matrix<double, 6, gp::NY> EndPoseJacobian() const;
    bool ba_pending_ = false;
    BaPose ba_odom_;                                 // the end-node pose at the closure
    Eigen::Matrix<double, gp::NY, 6> ba_gamma_;      // Gamma of the current window
    Eigen::Matrix<double, 6, 6> ba_ggam_;            // G Gamma_k at the closure
    std::vector<BaWindow, Eigen::aligned_allocator<BaWindow>> ba_windows_;
    PoseCorrections corrections_;
    std::future<void> ba_job_;  // after gp_ba_: destroyed (joined) first
};
}  // namespace kuma_lio
