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
// at every shift (as RESPLE). The map is the adaptive voxel map of a LiDAR-only sliding-window BA (src/local_ba.h):
// every lba.frame_dt the registered points become a BA frame at the end node, and after each BA the newest frame's
// position and attitude enter one Kalman update as an observation of the end node.
//   priors: position WNOJ, attitude local WNOJ (GPTR: the node carries R, omega and the angular acceleration alpha,
//   the window's local state is gamma = (theta, theta_dot, theta_ddot), both quintic Hermite bridges), biases
//   random walk.
//   window k = [t_{k-1}, t_k): every LiDAR point and IMU sample in it is a function of the two nodes through the GP
//   interpolation; after the update node k-1 is dropped (its attitude becomes the anchor) and node k+1 is predicted.

#pragma once

#include <glog/logging.h>
#include <pcl/common/transforms.h>

#include "common_lib.h"
#include "eigen_type.h"
#include "gp_param.h"
#include "local_ba.h"
#include "time_profiler.h"
#include "timer.h"

namespace kuma_lio {
namespace gp {

// Node state, 24: phi (attitude increment from the previous node / the anchor) | omega (body angular velocity) |
// alpha (body angular acceleration, d omega / dt) | p v a (world) | bg | ba
constexpr int NX = 24;
constexpr int NY = 2 * NX;  // the window state y_k = (node k-1, node k)
constexpr int kPhi = 0, kW = 3, kAl = 6, kP = 9, kV = 12, kA = 15, kBg = 18, kBa = 21;
using Vec9 = Eigen::Matrix<double, 9, 1>;
using Mat9 = Eigen::Matrix<double, 9, 9>;
using VecN = Eigen::Matrix<double, NX, 1>;
using MatN = Eigen::Matrix<double, NX, NX>;
using VecW = Eigen::Matrix<double, NY, 1>;
using MatW = Eigen::Matrix<double, NY, NY>;
using Mat3xW = Eigen::Matrix<double, 3, NY>;
using RowW = Eigen::Matrix<double, 1, NY>;

Mat3 Skew(const Vec3& v);
Mat3 Exp(const Vec3& phi);
Mat3 Jr(const Vec3& phi);
Mat3 JrInv(const Vec3& phi);
// d(Jr(theta) u) / d theta, eq. (4)
Mat3 E(const Vec3& theta, const Vec3& u);
// d(Jr^-1(theta) w) / d theta, eq. (4)
Mat3 D(const Vec3& theta, const Vec3& w);

// The interpolation coefficients of Section 4 for one timestamp; they depend on alpha and Delta only. Rows 0, 1, 2
// of the WNOJ mixer matrices Lambda, Psi (j: the value, first and second derivative at the knots); the position
// uses rows 0 and 2, the attitude (also WNOJ) rows 0 and 1.
struct Coeff {
    double alpha = 0.0;
    std::array<double, 3> lp, pp;      // row 0: value
    std::array<double, 3> lpd, ppd;    // row 1: first derivative
    std::array<double, 3> lpdd, ppdd;  // row 2: second derivative
    Coeff() = default;
    Coeff(double alpha, double delta);
};

// The local rotational state of a window at its end node k, gamma_k(t_k) = (phi_k, theta_dot_k, theta_ddot_k)
// with theta_dot = Jr^-1(phi) omega and theta_ddot = Jr^-1(phi) alpha + H'(phi, omega) theta_dot (GPTR eq. 20),
// and on request its Jacobians w.r.t. the node's (phi, omega, alpha); d theta_dot / d omega = d theta_ddot /
// d alpha = Jinv. One per window state, shared by every timestamp of the window.
struct EndRot {
    Mat3 Jinv;
    Vec3 thd, thdd;
    bool jacobian = false;
    Mat3 D1;              // d theta_dot / d phi = H'(phi, omega)
    Mat3 Fphi, Fomega;    // d theta_ddot / d phi, d omega
};
EndRot MakeEndRot(const Vec3& phi, const Vec3& omega, const Vec3& alpha, bool jacobian);
// The node's (phi, omega, alpha) from a local state gamma = (theta, theta_dot, theta_ddot) at its time
// (phi = theta, omega = Jr theta_dot, alpha = Jr theta_ddot + H(theta, theta_dot) theta_dot), and its Jacobian.
Vec9 RotLocalToNode(const Vec9& gamma, Mat9* J);

// The interpolated in-window state at one timestamp and, on request, its sensitivity matrices (Section 6.1).
struct Interp {
    Mat3 R;          // body -> world
    Vec3 p, a;       // world position, acceleration
    Vec3 theta, theta_dot;
    Vec3 omega;      // body angular velocity
    Vec3 bg, ba;
    // sensitivities w.r.t. the 48-dim additive increment
    Mat3xW S, K, Kd, P, Pdd;
};

}  // namespace gp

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
    Mat3 state_cov;  // of point_world from the window prior (J P J^T)
    double r_var;    // variance of the point-to-plane residual (Voxel-SLAM: w_pt + plane + point)
    gp::RowW H;
    bool if_valid = false;  // matched to a map plane
    bool if_used = false;   // and passed the innovation gate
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

class GP_LIO {
   public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    static constexpr double GRAVITY_NORM = 9.81;
    static constexpr int kMinParallelPoints = 128;

    void Init();
    // the prior of node 0 at t0 (attitude R0 as the anchor, gyroscope bias bg0, everything else zero), then the
    // prediction of node 1
    void InitState(const Eigen::Quaterniond& R0, int64_t t0_ns, const Vec3& bg0);
    // the IEKF update of the window [t_{k-1}, t_k) with every measurement in it
    void ProcessMeasurement(MeasureGroup& measures);
    // marginalise node k-1 (freeze it as the anchor) and predict node k+1
    void Shift();

    int64_t WindowEndNs() const { return t_cur_ns; }
    // the pose of node 1 (m = 1) or node 0 (m = 0) of the current window
    Eigen::Isometry3d NodePose(int m) const;

    gp::Coeff MakeCoeff(int64_t t_ns) const;
    // the in-window state at the current estimate (x and the anchor)
    void Interpolate(const gp::Coeff& c, gp::Interp& out, bool jacobian) const { Interpolate(c, x, out, jacobian); }
    // the same for the window state xs: node 0's attitude is anchor_ * Exp(xs phi0). `er`: the end node's local
    // rotational state of xs (EndRotOf), computed here when null; with jacobian it must carry its Jacobians.
    void Interpolate(const gp::Coeff& c, const gp::VecW& xs, gp::Interp& out, bool jacobian,
                     const gp::EndRot* er = nullptr) const;
    gp::EndRot EndRotOf(const gp::VecW& xs, bool jacobian) const;

    std::shared_ptr<GpParam> param;
    Vec3 gravity = Vec3(0, 0, GRAVITY_NORM);  // a_world + gravity is the specific force in the world frame

    // the local map: LiDAR-only BA over lba.frame_dt frames; Match() queries its planes
    std::unique_ptr<LocalBA> lba;
    Eigen::aligned_deque<GpPointData> pt_meas;
    Eigen::aligned_deque<GpImuData> imu_meas;

   private:
    friend struct GpLioTest;  // the finite-difference Jacobian check
    // first: also the state covariance of every point (J P_prior J^T), kept for the later iterations
    int Match(const gp::MatW& P_prior, bool first);
    void IterativeUpdate();
    // builds N = H^T W H and b = H^T W r at the current estimate; returns the number of LiDAR rows used
    int BuildSystem(const gp::MatW& P_prior, gp::MatW& N, gp::VecW& b);
    void PrepLiDAR(GpPointData& pt, const gp::EndRot& er) const;
    void PrepIMU(GpImuData& imu, const gp::MatW& P_prior, const gp::EndRot& er) const;
    // the prediction of the next node from the current one: mean, F and G Q G^T
    void PredictNode(const gp::VecN& xk, gp::VecN& xn, gp::MatN& F, gp::MatN& GQGt) const;

    Eigen::Quaterniond anchor_ = Eigen::Quaterniond::Identity();  // R_bar
    gp::VecW x = gp::VecW::Zero();
    gp::MatW P = gp::MatW::Zero();
    int64_t t_prev_ns = 0, t_cur_ns = 0;
    double dt_s = 0.0;
    int64_t num_window_ = 0;

    // The window's registered points accumulate; once they span lba.frame_dt they go into the BA as one frame at
    // the end node (body frame there), and when the BA ran its newest pose is an observation of the end node
    // (AlignToBA: position + attitude, one Kalman update).
    void UpdateLocalBA();
    void AlignToBA(const LbaState& ba);
    std::vector<LbaPoint> lba_points_;  // world frame, since the last cut
    int64_t lba_last_cut_ns_ = -1;
};
}  // namespace kuma_lio
