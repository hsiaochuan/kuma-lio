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

#include "gp_lio.h"

#include <unordered_set>
namespace kuma_lio {
namespace gp {

namespace {
const Mat3 I3 = Mat3::Identity();
// below this angle the scalar functions of Jr, Jr^-1 and their derivatives use their Taylor series
constexpr double kSmallAngle = 0.05;
}  // namespace

Mat3 Skew(const Vec3& v) {
    Mat3 m;
    m << 0, -v(2), v(1), v(2), 0, -v(0), -v(1), v(0), 0;
    return m;
}

Mat3 Exp(const Vec3& phi) {
    const double th = phi.norm();
    const Mat3 W = Skew(phi);
    if (th < 1e-8) return I3 + W + 0.5 * W * W;
    return I3 + std::sin(th) / th * W + (1.0 - std::cos(th)) / (th * th) * W * W;
}

Mat3 Jr(const Vec3& phi) {
    const double th = phi.norm();
    const Mat3 W = Skew(phi);
    double a, b;  // Jr = I - a W + b W^2
    if (th < kSmallAngle) {
        const double t2 = th * th;
        a = 0.5 - t2 / 24.0 + t2 * t2 / 720.0;
        b = 1.0 / 6.0 - t2 / 120.0 + t2 * t2 / 5040.0;
    } else {
        a = (1.0 - std::cos(th)) / (th * th);
        b = (th - std::sin(th)) / (th * th * th);
    }
    return I3 - a * W + b * W * W;
}

Mat3 JrInv(const Vec3& phi) {
    const double th = phi.norm();
    const Mat3 W = Skew(phi);
    double c;  // Jr^-1 = I + W / 2 + c W^2
    if (th < kSmallAngle) {
        const double t2 = th * th;
        c = 1.0 / 12.0 + t2 / 720.0 + t2 * t2 / 30240.0;
    } else {
        c = 1.0 / (th * th) - (1.0 + std::cos(th)) / (2.0 * th * std::sin(th));
    }
    return I3 + 0.5 * W + c * W * W;
}

// Jr(theta) u = u - a theta x u + b theta x (theta x u), with theta x (theta x u) = theta (theta.u) - u |theta|^2
Mat3 E(const Vec3& theta, const Vec3& u) {
    const double th = theta.norm();
    double a, b, da, db;  // da = a'/th, db = b'/th
    const double t2 = th * th;
    if (th < kSmallAngle) {
        a = 0.5 - t2 / 24.0 + t2 * t2 / 720.0;
        b = 1.0 / 6.0 - t2 / 120.0 + t2 * t2 / 5040.0;
        da = -1.0 / 12.0 + t2 / 180.0 - t2 * t2 / 6720.0;
        db = -1.0 / 60.0 + t2 / 1260.0 - t2 * t2 / 60480.0;
    } else {
        const double s = std::sin(th), c = std::cos(th);
        a = (1.0 - c) / t2;
        b = (th - s) / (t2 * th);
        da = (s / t2 - 2.0 * (1.0 - c) / (t2 * th)) / th;
        db = ((1.0 - c) / (t2 * th) - 3.0 * (th - s) / (t2 * t2)) / th;
    }
    const Vec3 txu = theta.cross(u);
    const Vec3 txtxu = theta.cross(txu);
    return a * Skew(u) - da * txu * theta.transpose() +
           b * (theta.dot(u) * I3 + theta * u.transpose() - 2.0 * u * theta.transpose()) +
           db * txtxu * theta.transpose();
}

// Jr^-1(theta) w = w + theta x w / 2 + c theta x (theta x w)
Mat3 D(const Vec3& theta, const Vec3& w) {
    const double th = theta.norm();
    double c, dc;  // dc = c'/th
    const double t2 = th * th;
    if (th < kSmallAngle) {
        c = 1.0 / 12.0 + t2 / 720.0 + t2 * t2 / 30240.0;
        dc = 1.0 / 360.0 + t2 / 7560.0;
    } else {
        const double h = 0.5 * th;
        const double cot = std::cos(h) / std::sin(h);
        const double csc2 = 1.0 / (std::sin(h) * std::sin(h));
        c = 1.0 / t2 - cot / (2.0 * th);
        dc = (-2.0 / (t2 * th) + csc2 / (4.0 * th) + cot / (2.0 * t2)) / th;
    }
    const Vec3 txtxw = theta.cross(theta.cross(w));
    return -0.5 * Skew(w) + c * (theta.dot(w) * I3 + theta * w.transpose() - 2.0 * w * theta.transpose()) +
           dc * txtxw * theta.transpose();
}

Coeff::Coeff(double a, double d) : alpha(a) {
    const double b = 1.0 - a;
    // eq. (15): position WNOJ, quintic Hermite
    lp = {b * b * b * (1 + 3 * a + 6 * a * a), d * a * b * b * b * (1 + 3 * a), 0.5 * d * d * a * a * b * b * b};
    pp = {a * a * a * (10 - 15 * a + 6 * a * a), -d * a * a * a * b * (4 - 3 * a), 0.5 * d * d * a * a * a * b * b};
    lpdd = {60.0 / (d * d) * a * b * (2 * a - 1), 12.0 / d * a * b * (5 * a - 3), b * (10 * a * a - 8 * a + 1)};
    ppdd = {-60.0 / (d * d) * a * b * (2 * a - 1), 12.0 / d * a * b * (5 * a - 2), a * (10 * a * a - 12 * a + 3)};
    // eq. (18): attitude local WNOA, cubic Hermite
    lr2 = d * a * b * b;
    pr1 = a * a * (3 - 2 * a);
    pr2 = -d * a * a * b;
    lr2d = b * (1 - 3 * a);
    pr1d = 6.0 / d * a * b;
    pr2d = a * (3 * a - 2);
}

}  // namespace gp

using namespace gp;

void UniformSample(PointCloud& cloud, double leaf) {
    std::unordered_set<VOXEL_LOCATION> occupied;

    PointCloud out;
    out.reserve(cloud.size());

    for (const Point& p : cloud.points) {
        const VOXEL_LOCATION loc(Vec3(p.x, p.y, p.z), leaf);

        if (occupied.insert(loc).second) {
            out.push_back(p);
        }
    }

    cloud.swap(out);
}

void GP_LIO::Init() {
    dt_s = NS_TO_S(static_cast<double>(param->dt_ns));
    if (param->ba_enable_) {
        lba = std::make_unique<LocalBA>(param->lba);
        LOG(INFO) << "voxel map + LiDAR-only local BA: voxel " << param->lba.voxel_size << " window "
                  << param->lba.win_size << " frame " << param->lba.frame_dt << " s";
    } else {
        octo_map = std::make_unique<OctoMap>(param->octo_map);
        LOG(INFO) << "CTE-MLO map: root voxel " << param->octo_map.root_voxel << " layers " << param->octo_map.max_layer
                  << " match within " << param->octo_map.max_dist << " m";
    }
}

void GP_LIO::PredictNode(const Vec21& xk, Vec21& xn, Mat21& F, Mat21& GQGt) const {
    const double d = dt_s;
    const Vec3 w = xk.segment<3>(kW);
    const Vec3 th = d * w;
    // eq. (56): the means
    xn = xk;
    xn.segment<3>(kPhi) = th;
    xn.segment<3>(kW) = w;
    const Vec3 p = xk.segment<3>(kP), v = xk.segment<3>(kV), a = xk.segment<3>(kA);
    xn.segment<3>(kP) = p + d * v + 0.5 * d * d * a;
    xn.segment<3>(kV) = v + d * a;
    xn.segment<3>(kA) = a;
    // eq. (57)
    F.setZero();
    F.block<3, 3>(kPhi, kW) = d * Mat3::Identity();
    F.block<3, 3>(kW, kW).setIdentity();
    Eigen::Matrix3d phi_p;
    phi_p << 1, d, 0.5 * d * d, 0, 1, d, 0, 0, 1;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) F.block<3, 3>(kP + 3 * i, kP + 3 * j) = phi_p(i, j) * Mat3::Identity();
    F.block<6, 6>(kBg, kBg).setIdentity();

    Mat21 G = Mat21::Identity();
    G.block<3, 3>(kW, kPhi) = E(th, w);
    G.block<3, 3>(kW, kW) = Jr(th);

    Mat21 Q = Mat21::Zero();
    Eigen::Matrix2d qr;  // eq. (10)
    qr << d * d * d / 3.0, d * d / 2.0, d * d / 2.0, d;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) Q.block<3, 3>(3 * i, 3 * j) = qr(i, j) * param->qc_rot * Mat3::Identity();
    Eigen::Matrix3d qp;  // eq. (6)
    const double d2 = d * d, d3 = d2 * d;
    qp << d3 * d2 / 20.0, d2 * d2 / 8.0, d3 / 6.0, d2 * d2 / 8.0, d3 / 3.0, d2 / 2.0, d3 / 6.0, d2 / 2.0, d;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) Q.block<3, 3>(kP + 3 * i, kP + 3 * j) = qp(i, j) * param->qc_pos * Mat3::Identity();
    Q.block<3, 3>(kBg, kBg) = d * param->qc_bg * Mat3::Identity();  // eq. (11)
    Q.block<3, 3>(kBa, kBa) = d * param->qc_ba * Mat3::Identity();
    GQGt = G * Q * G.transpose();
}

void GP_LIO::InitState(const Eigen::Quaterniond& R0, int64_t t0_ns, const Vec3& bg0) {
    anchor_ = R0.normalized();
    Vec21 x0 = Vec21::Zero();
    x0.segment<3>(kBg) = bg0;
    Mat21 P0 = Mat21::Zero();
    P0.block<3, 3>(kPhi, kPhi).diagonal().setConstant(param->P0_rot);
    P0.block<3, 3>(kW, kW).diagonal().setConstant(param->P0_omega);
    P0.block<3, 3>(kP, kP).diagonal().setConstant(param->P0_pos);
    P0.block<3, 3>(kV, kV).diagonal().setConstant(param->P0_vel);
    P0.block<3, 3>(kA, kA).diagonal().setConstant(param->P0_acc);
    P0.block<3, 3>(kBg, kBg) = param->cov_bg.asDiagonal();
    P0.block<3, 3>(kBa, kBa) = param->cov_ba.asDiagonal();
    Vec21 x1;
    Mat21 F, GQGt;
    PredictNode(x0, x1, F, GQGt);
    x << x0, x1;
    P.topLeftCorner<NX, NX>() = P0;
    P.topRightCorner<NX, NX>() = P0 * F.transpose();
    P.bottomLeftCorner<NX, NX>() = F * P0;
    P.bottomRightCorner<NX, NX>() = F * P0 * F.transpose() + GQGt;
    t_prev_ns = t0_ns;
    t_cur_ns = t0_ns + param->dt_ns;
    num_window_ = 0;
    lba_last_cut_ns_ = t0_ns;
}

void GP_LIO::Shift() {
    // Section 8.5: freeze the anchor at node k-1, drop node k-1, predict node k+1
    const Vec3 phi_old = x.segment<3>(kPhi);
    const Vec21 xk = x.tail<NX>();
    const Vec3 phi_retained = xk.segment<3>(kPhi);
    anchor_ = (anchor_ * Eigen::Quaterniond(Exp(phi_old))).normalized();

    // In the new fixed anchor, the retained additive rotation perturbation is
    // J_anchor * delta_phi_old + delta_phi_retained.
    const Mat3 J_anchor = JrInv(phi_retained) * Exp(-phi_retained) * Jr(phi_old);
    const Eigen::Matrix<double, 3, NX> cross = J_anchor * P.block<3, NX>(kPhi, NX);
    Mat21 Pkk = P.bottomRightCorner<NX, NX>();
    Pkk.block<3, NX>(kPhi, 0) += cross;
    Pkk.block<NX, 3>(0, kPhi) += cross.transpose();
    Pkk.block<3, 3>(kPhi, kPhi) += J_anchor * P.block<3, 3>(kPhi, kPhi) * J_anchor.transpose();

    Vec21 xn;
    Mat21 F, GQGt;
    PredictNode(xk, xn, F, GQGt);
    x << xk, xn;
    P.topLeftCorner<NX, NX>() = Pkk;
    P.topRightCorner<NX, NX>() = Pkk * F.transpose();
    P.bottomLeftCorner<NX, NX>() = F * Pkk;
    P.bottomRightCorner<NX, NX>() = F * Pkk * F.transpose() + GQGt;
    P = 0.5 * (P + P.transpose()).eval();
    t_prev_ns = t_cur_ns;
    t_cur_ns += param->dt_ns;
    num_window_++;
}

Eigen::Isometry3d GP_LIO::NodePose(int m) const {
    Mat3 R = anchor_.toRotationMatrix() * Exp(x.segment<3>(kPhi));
    if (m == 1) R = R * Exp(x.segment<3>(NX + kPhi));
    Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
    iso.linear() = Eigen::Quaterniond(R).normalized().toRotationMatrix();
    iso.translation() = x.segment<3>(m * NX + kP);
    return iso;
}

Coeff GP_LIO::MakeCoeff(int64_t t_ns) const {
    const double alpha = static_cast<double>(t_ns - t_prev_ns) / static_cast<double>(t_cur_ns - t_prev_ns);
    return Coeff(alpha, dt_s);
}

void GP_LIO::Interpolate(const Coeff& c, const Vec42& xs, Interp& out, bool jacobian) const {
    const Vec3 phi0 = xs.segment<3>(kPhi), w0 = xs.segment<3>(kW);
    const Vec3 phi1 = xs.segment<3>(NX + kPhi), w1 = xs.segment<3>(NX + kW);
    const Mat3 R0 = anchor_.toRotationMatrix() * Exp(phi0);
    const Mat3 Jinv1 = JrInv(phi1);
    const Vec3 u1 = Jinv1 * w1;
    // eq. (50), (51)
    out.theta = c.lr2 * w0 + c.pr1 * phi1 + c.pr2 * u1;
    out.theta_dot = c.lr2d * w0 + c.pr1d * phi1 + c.pr2d * u1;
    out.R = R0 * Exp(out.theta);
    const Mat3 Jth = Jr(out.theta);
    out.omega = Jth * out.theta_dot;
    // eq. (16)
    out.p.setZero();
    out.a.setZero();
    for (int j = 0; j < 3; ++j) {
        out.p += c.lp[j] * xs.segment<3>(kP + 3 * j) + c.pp[j] * xs.segment<3>(NX + kP + 3 * j);
        out.a += c.lpdd[j] * xs.segment<3>(kP + 3 * j) + c.ppdd[j] * xs.segment<3>(NX + kP + 3 * j);
    }
    // eq. (21)
    out.bg = (1.0 - c.alpha) * xs.segment<3>(kBg) + c.alpha * xs.segment<3>(NX + kBg);
    out.ba = (1.0 - c.alpha) * xs.segment<3>(kBa) + c.alpha * xs.segment<3>(NX + kBa);
    if (!jacobian) return;

    // eq. (52), (53)
    const Mat3 D1 = D(phi1, w1);
    const Mat3 M = c.pr1 * Mat3::Identity() + c.pr2 * D1;
    const Mat3 Md = c.pr1d * Mat3::Identity() + c.pr2d * D1;
    out.K.setZero();
    out.Kd.setZero();
    out.K.block<3, 3>(0, kW) = c.lr2 * Mat3::Identity();
    out.Kd.block<3, 3>(0, kW) = c.lr2d * Mat3::Identity();
    out.K.block<3, 3>(0, NX + kW) = c.pr2 * Jinv1;
    out.Kd.block<3, 3>(0, NX + kW) = c.pr2d * Jinv1;
    out.K.block<3, 3>(0, NX + kPhi) = M;
    out.Kd.block<3, 3>(0, NX + kPhi) = Md;
    out.S.noalias() = Jth * out.K;
    out.S.block<3, 3>(0, kPhi) += Exp(-out.theta) * Jr(phi0);
    // eq. (27)
    out.P.setZero();
    out.Pdd.setZero();
    for (int j = 0; j < 3; ++j) {
        out.P.block<3, 3>(0, kP + 3 * j).diagonal().setConstant(c.lp[j]);
        out.P.block<3, 3>(0, NX + kP + 3 * j).diagonal().setConstant(c.pp[j]);
        out.Pdd.block<3, 3>(0, kP + 3 * j).diagonal().setConstant(c.lpdd[j]);
        out.Pdd.block<3, 3>(0, NX + kP + 3 * j).diagonal().setConstant(c.ppdd[j]);
    }
}

void GP_LIO::ProcessMeasurement(MeasureGroup& measures) {
    Timer timer;
    if (param->ds_window_voxel > 0) {
        UniformSample(*measures.lidar_, param->ds_window_voxel);
    }
    // points into the body (IMU) frame
    PointCloud::Ptr points_body(new PointCloud);
    pcl::transformPointCloud(*measures.lidar_, *points_body, param->extrin_il_.Mat4d(), true);

    imu_meas.clear();
    imu_meas.resize(measures.imu_.size());
    for (size_t i = 0; i < measures.imu_.size(); ++i) {
        GpImuData& d = imu_meas[i];
        d.time_ns = measures.imu_[i].time_ns;
        d.gyro = measures.imu_[i].angular_velocity;
        d.accel = measures.imu_[i].linear_acceleration;
        d.coeff = MakeCoeff(d.time_ns);
    }
    pt_meas.clear();
    pt_meas.resize(points_body->size());
    for (size_t i = 0; i < points_body->size(); ++i) {
        GpPointData& d = pt_meas[i];
        d.point_body = points_body->at(i).getVector3fMap().cast<double>();
        d.time_ns = points_body->at(i).GetTimeNs();
        d.coeff = MakeCoeff(d.time_ns);
        d.body_cov = BodyPointCov(d.point_body, param->lba.range_err, param->lba.angle_err);
    }

    IterativeUpdate();
    // the registered points, with the updated window
    const int num_pt = static_cast<int>(pt_meas.size());
#pragma omp parallel for num_threads(param->num_threads) if (num_pt > kMinParallelPoints)
    for (int i = 0; i < num_pt; ++i) {
        GpPointData& pt = pt_meas[i];
        Interp it;
        Interpolate(pt.coeff, it, false);
        pt.point_world = it.R * pt.point_body + it.p;
        pt.world_cov = it.R * pt.body_cov * it.R.transpose();
    }
    const double t_update = timer.ElapsedMiniSeconds(true);
    UpdateLocalBA();
    const double t_map = timer.ElapsedMiniSeconds(true);
    TimeProfiler::Instance().Add("gp/update", t_update + t_map);
    VLOG(1) << "time [ms]: update " << t_update << " lba " << t_map << " points " << pt_meas.size();
    if (num_window_ % 1000 == 0) {
        LOG(INFO) << "Node at " << NS_TO_S(t_cur_ns) << " s: v " << x.segment<3>(NX + kV).transpose() << " bg "
                  << x.segment<3>(NX + kBg).transpose() << " ba " << x.segment<3>(NX + kBa).transpose() << " (std "
                  << P.block<3, 3>(NX + kBa, NX + kBa).diagonal().cwiseSqrt().transpose() << ")";
    }
}

void GP_LIO::UpdateLocalBA() {
    if (!param->ba_enable_) {
        // Each registered map point carries measurement and pose covariance;
        // OctoMap propagates it to the fitted plane parameters.
        std::vector<OctoPoint> points;
        points.reserve(pt_meas.size());
        for (const GpPointData& pt : pt_meas)
            points.push_back(OctoPoint{pt.point_world, pt.world_cov + param->lba.pose_var * Mat3::Identity()});
        octo_map->Insert(points);
        return;
    }
    for (const GpPointData& pt : pt_meas) lba_points_.push_back(LbaPoint{pt.point_world, pt.world_cov});
    if (t_cur_ns - lba_last_cut_ns_ < S_TO_NS(param->lba.frame_dt)) return;
    lba_last_cut_ns_ = t_cur_ns;
    Timer timer;  // gp/lba: the windows that cut a BA frame

    // the frame is the end node: its points into the body frame there
    const Eigen::Isometry3d pose = NodePose(1);
    LbaState odom;
    odom.R = pose.linear();
    odom.p = pose.translation();
    odom.v = x.segment<3>(NX + kV);
    odom.bg = x.segment<3>(NX + kBg);
    odom.ba = x.segment<3>(NX + kBa);
    const Mat3 Rt = odom.R.transpose();
    std::vector<LbaPoint> points(lba_points_.size());
    for (size_t i = 0; i < points.size(); ++i) {
        points[i].p = Rt * (lba_points_[i].p - odom.p);
        points[i].var = Rt * lba_points_[i].var * odom.R;
    }
    lba_points_.clear();

    if (lba->AddFrame(t_cur_ns, odom, std::move(points), param->lba_optimize) && param->lba_optimize)
        AlignToBA(lba->Newest());
    TimeProfiler::Instance().Add("gp/lba", timer.ElapsedMiniSeconds());
}

void GP_LIO::AlignToBA(const LbaState& ba) {
    // The BA's newest frame is the end node k: its position and attitude are one 6-row observation of node k,
    // taken in by one Kalman update of the whole window state (mean and covariance).
    //   position:  y_p = p_ba - p_k,                     H = Pi^p_k
    //   attitude:  y_r = Log(R_k^T R_ba),  R_k = anchor Exp(phi0) Exp(phi1); under the right perturbation
    //              R_k Exp(dr), y_r -> y_r - Jl^-1(y_r) dr with dr = Exp(-phi1) Jr(phi0) dphi0 + Jr(phi1) dphi1
    //              (doc eq. 27)
    const Vec3 phi0 = x.segment<3>(kPhi), phi1 = x.segment<3>(NX + kPhi);
    const Eigen::Isometry3d before = NodePose(1);
    const Eigen::AngleAxisd aa(before.linear().transpose() * ba.R);
    const Vec3 y_rot = aa.angle() * aa.axis();
    Eigen::Matrix<double, 6, 1> y;
    y << ba.p - before.translation(), y_rot;
    Eigen::Matrix<double, 6, NY> H = Eigen::Matrix<double, 6, NY>::Zero();
    H.block<3, 3>(0, NX + kP).setIdentity();
    const Mat3 Jl_inv = JrInv(-y_rot);
    H.block<3, 3>(3, kPhi) = Jl_inv * Exp(-phi1) * Jr(phi0);
    H.block<3, 3>(3, NX + kPhi) = Jl_inv * Jr(phi1);
    Eigen::Matrix<double, 6, 1> r_var;
    r_var << Vec3::Constant(param->fb_std_pos * param->fb_std_pos), Vec3::Constant(param->fb_std_ort * param->fb_std_ort);

    const Eigen::Matrix<double, NY, 6> PHt = P * H.transpose();
    Eigen::Matrix<double, 6, 6> S = H * PHt;
    S.diagonal() += r_var;
    const Eigen::Matrix<double, NY, 6> K = PHt * S.inverse();
    x += K * y;
    const Mat42 IKH = Mat42::Identity() - K * H;
    P = IKH * P * IKH.transpose() + K * r_var.asDiagonal() * K.transpose();  // Joseph form
    P = 0.5 * (P + P.transpose()).eval();

    const Eigen::Isometry3d after = NodePose(1);
    VLOG(1) << "BA align: innovation " << y.head<3>().norm() << " m " << y_rot.norm() << " rad, left "
            << (ba.p - after.translation()).norm() << " m, prior std "
            << std::sqrt(S(0, 0) - r_var(0)) << " m " << std::sqrt(S(3, 3) - r_var(3)) << " rad";
}

int GP_LIO::Match(const Mat42& P_prior, bool first) {
    const int num_pt = static_cast<int>(pt_meas.size());
#pragma omp parallel for num_threads(param->num_threads) schedule(dynamic) if (num_pt > kMinParallelPoints)
    for (int i = 0; i < num_pt; i++) {
        GpPointData& pt = pt_meas[i];
        pt.if_valid = false;
        Interp it;
        Interpolate(pt.coeff, it, first);
        pt.point_world = it.R * pt.point_body + it.p;
        const Mat3 var_meas = it.R * pt.body_cov * it.R.transpose();
        if (!param->ba_enable_) {
            OctoPlaneHit hit;
            if (octo_map->Query(pt.point_world, &hit)) {
                pt.if_valid = true;
                pt.ppl_normal = hit.normal;
                pt.ppl_d = hit.d;
                // Paper eq. (13): residual variance from the uncertain plane
                // and current LiDAR point. w_pt is a small numerical/model floor.
                pt.r_var = param->w_pt + hit.plane_sigma + hit.normal.dot(var_meas * hit.normal);
            }
            continue;
        }
        if (first) {
            // Voxel-SLAM's var_world: the state's uncertainty of this world point, J P J^T with J = d(point_world)/dx
            // (the LiDAR row of eq. 29 without the normal), once per window at the prior
            Mat3x42 J = -it.R * Skew(pt.point_body) * it.S;
            J += it.P;
            pt.state_cov = J * P_prior * J.transpose();
        }
        const Mat3 var_w = var_meas + pt.state_cov;
        PlaneHit hit;
        // the residual may grow with the range (attitude error): FAST-LIO's 1 - 0.9 |pd| / sqrt(|p|) > 0.9,
        // i.e. |pd| < sqrt(|p|) / 9
        if (lba->Query(LbaPoint{pt.point_world, var_w}, &hit) &&
            pt.point_body.norm() > 81.0 * hit.signed_dist * hit.signed_dist) {
            pt.if_valid = true;
            pt.ppl_normal = hit.normal;
            pt.ppl_d = hit.d;
            // as Voxel-SLAM's R^-1 = 1 / (0.0005 + sigma_d): w_pt plus the plane's and the point's variance along n,
            // but without the state part (it is in P already; with it ntu_day_02 0.153 -> 0.25)
            pt.r_var = param->w_pt + hit.plane_sigma + hit.normal.dot(var_meas * hit.normal);
        }
    }
    // Plane-point covariance provides reliable relative confidence, while its
    // absolute scale is conservative because map points from one scan share a
    // pose error. Preserve the configured average LiDAR information and use
    // uncertainty_scale only to blend constant and adaptive relative weights.
    double adaptive_weight_sum = 0.0;
    int valid = 0;
    for (const GpPointData& pt : pt_meas) {
        if (!pt.if_valid) continue;
        adaptive_weight_sum += 1.0 / pt.r_var;
        ++valid;
    }
    if (valid > 0 && adaptive_weight_sum > 0.0) {
        const double adaptive_weight_mean = adaptive_weight_sum / valid;
        const double fixed_weight = 1.0 / param->w_pt;
        for (GpPointData& pt : pt_meas) {
            if (!pt.if_valid) continue;
            const double relative_weight = (1.0 / pt.r_var) / adaptive_weight_mean;
            const double blended_weight =
                fixed_weight * ((1.0 - param->uncertainty_scale) + param->uncertainty_scale * relative_weight);
            pt.r_var = 1.0 / blended_weight;
        }
    }
    int eff = 0;
    for (const GpPointData& pt : pt_meas) eff += pt.if_valid;
    return eff;
}

void GP_LIO::PrepLiDAR(GpPointData& pt) const {
    Interp it;
    Interpolate(pt.coeff, it, true);
    const Vec3 pw = it.R * pt.point_body + it.p;
    pt.z = pt.ppl_normal.dot(pw) + pt.ppl_d;
    // eq. (29)
    pt.H.noalias() = -pt.ppl_normal.transpose() * it.R * Skew(pt.point_body) * it.S;
    pt.H.noalias() += pt.ppl_normal.transpose() * it.P;
}

void GP_LIO::PrepIMU(GpImuData& imu, const Mat42& P_prior) const {
    Interp it;
    Interpolate(imu.coeff, it, true);
    const Mat3 RT = it.R.transpose();
    const Vec3 f = RT * (it.a + gravity);
    // eq. (30)-(32)
    imu.z.head<3>() = f + it.ba - imu.accel;
    imu.z.tail<3>() = it.omega + it.bg - imu.gyro;
    imu.H.setZero();
    imu.H.topRows<3>().noalias() = Skew(f) * it.S + RT * it.Pdd;
    imu.H.block<3, 3>(0, kBa).diagonal().setConstant(1.0 - imu.coeff.alpha);
    imu.H.block<3, 3>(0, NX + kBa).diagonal().setConstant(imu.coeff.alpha);
    imu.H.bottomRows<3>().noalias() = Jr(it.theta) * it.Kd + E(it.theta, it.theta_dot) * it.K;
    imu.H.block<3, 3>(3, kBg).diagonal().setConstant(1.0 - imu.coeff.alpha);
    imu.H.block<3, 3>(3, NX + kBg).diagonal().setConstant(imu.coeff.alpha);

    // chi-square test of the accelerometer triplet against the prior, as RESPLE: an outlier drops the triplet
    const Eigen::Matrix<double, 3, NY> Ha = imu.H.topRows<3>();
    Mat3 S = Ha * P_prior * Ha.transpose();
    S.diagonal() += param->cov_acc;
    const Vec3 za = imu.z.head<3>();
    imu.if_acc_valid = za.dot(S.ldlt().solve(za)) <= param->imu_acc_chi2;
    if (!imu.if_acc_valid) {
        imu.H.topRows<3>().setZero();
        imu.z.head<3>().setZero();
    }
}

int GP_LIO::BuildSystem(const Mat42& P_prior, Mat42& N, Vec42& b) {
    const int num_pt = static_cast<int>(pt_meas.size());
#pragma omp parallel for num_threads(param->num_threads) schedule(dynamic) if (num_pt > kMinParallelPoints)
    for (int i = 0; i < num_pt; i++) {
        GpPointData& pt = pt_meas[i];
        if (!pt.if_valid) continue;
        PrepLiDAR(pt);
        // a residual above max_residual is dropped unless the prior already pins the point better than one
        // measurement does (H P H^T < its variance)
        const double hph = pt.H * P_prior * pt.H.transpose();
        pt.if_used = std::abs(pt.z) < param->max_residual || hph < pt.r_var;
    }
    for (GpImuData& imu : imu_meas) PrepIMU(imu, P_prior);

    int num_used = 0;
    for (const GpPointData& pt : pt_meas) num_used += pt.if_valid && pt.if_used;
    const int m = num_used + 6 * static_cast<int>(imu_meas.size());
    Eigen::Matrix<double, Eigen::Dynamic, NY> H(m, NY);
    Eigen::VectorXd r(m), w(m);
    int row = 0;
    for (const GpPointData& pt : pt_meas) {
        if (!pt.if_valid || !pt.if_used) continue;
        r(row) = pt.z;
        H.row(row) = pt.H;
        w(row) = 1.0 / pt.r_var;
        row++;
    }
    for (const GpImuData& imu : imu_meas) {
        r.segment<6>(row) = imu.z;
        H.middleRows<6>(row) = imu.H;
        w.segment<3>(row) = param->cov_acc.cwiseInverse();
        w.segment<3>(row + 3) = param->cov_gyro.cwiseInverse();
        row += 6;
    }
    const Eigen::Matrix<double, NY, Eigen::Dynamic> HtW = H.transpose() * w.asDiagonal();
    N.noalias() = HtW * H;
    b.noalias() = HtW * r;
    return num_used;
}

void GP_LIO::IterativeUpdate() {
    const Vec42 x_prior = x;
    const Mat42 P_prior = P;
    // Gauss-Newton on the MAP of y_k: every iteration re-associates and re-linearises at the current estimate, until
    // the step in attitude and position falls below kIterEps (rad, m). RESPLE's schedule (re-associate only after a
    // 0.1 step converged) drifted 13-33 m at rest at 100 Hz; freezing the association after two iterations lost on
    // ntu_night_13 and diverged at 100 Hz.
    constexpr int kMaxIter = 5;
    constexpr double kIterEps = 1e-3;
    Timer timer;
    int num_eff = 0, num_used = 0, iter = 0;
    Mat42 N;
    Vec42 b;
    const Mat42 I = Mat42::Identity();
    Eigen::PartialPivLU<Mat42> lu;
    for (iter = 1; iter <= kMaxIter; ++iter) {
        num_eff = Match(P_prior, iter == 1);
        num_used = BuildSystem(P_prior, N, b);
        // the step of eq. (54) without inverting the prior, (P^-1 + N)^-1 = (I + P N)^-1 P:
        //   delta = -(I + P N)^-1 (e + P b),  e = x - x_prior
        lu.compute(I + P_prior * N);
        const Vec42 delta = -lu.solve((x - x_prior) + P_prior * b);
        x += delta;
        double n2 = 0.0;
        for (int m = 0; m < 2; ++m) {
            n2 += delta.segment<3>(m * NX + kPhi).squaredNorm() + delta.segment<3>(m * NX + kP).squaredNorm();
        }
        if (std::sqrt(n2) < kIterEps) break;
    }
    P = lu.solve(P_prior);  // eq. (55), at the last linearisation point
    P = 0.5 * (P + P.transpose()).eval();
    const double t_iekf = timer.ElapsedMiniSeconds();
    TimeProfiler::Instance().Add("gp/iekf", t_iekf);
    int acc_gated = 0;
    for (const GpImuData& imu : imu_meas) acc_gated += !imu.if_acc_valid;
    VLOG(1) << "Points: " << pt_meas.size() << " matched " << num_eff << " used " << num_used << " Imu: "
            << imu_meas.size() << " (acc gated " << acc_gated << ") iterations " << std::min(iter, kMaxIter)
            << " Time: " << t_iekf;
}

}  // namespace kuma_lio
