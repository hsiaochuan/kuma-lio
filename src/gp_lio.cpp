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
namespace {
Mat3 PointCovariance(const Vec3& point, double range_err, double angle_err) {
    Vec3 p = point;
    if (p.z() == 0.0) p.z() = 1e-4;
    const double range = p.norm();
    const Vec3 direction = p / range;
    Mat3 direction_hat;
    direction_hat << 0, -direction.z(), direction.y(), direction.z(), 0, -direction.x(), -direction.y(),
        direction.x(), 0;
    Vec3 b1(1, 1, -(direction.x() + direction.y()) / direction.z());
    b1.normalize();
    const Vec3 b2 = b1.cross(direction).normalized();
    Eigen::Matrix<double, 3, 2> tangent;
    tangent << b1, b2;
    const Eigen::Matrix<double, 3, 2> angular_jacobian = range * direction_hat * tangent;
    const double angular_sine = std::sin(angle_err * M_PI / 180.0);
    return direction * (range_err * range_err) * direction.transpose() +
           angular_sine * angular_sine * angular_jacobian * angular_jacobian.transpose();
}
}  // namespace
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
        gp_ba_ = std::make_unique<GpBA>(param->ba);
        const auto knots = std::max<int64_t>(1, std::llround(param->ba.frame_dt / dt_s));
        frame_period_ns_ = knots * param->dt_ns;
        LOG(INFO) << "GpBA map, frame period [ns] " << frame_period_ns_ << ", window " << param->ba.win_size
                  << ", optimize " << param->ba_optimize;
        return;
    }
    octo_map = std::make_unique<OctoMap>(param->octo_map);
    LOG(INFO) << "OctoMap: root voxel " << param->octo_map.root_voxel << " layers " << param->octo_map.max_layer
              << " match within " << param->octo_map.max_dist << " m";
}

void GP_LIO::SeedMap(const std::vector<Vec3>& world_points) {
    const double init_var_s = param->range_err * param->range_err + param->map_pose_var;
    if (gp_ba_) {
        gp_ba_->InitMap(world_points, init_var_s);
        return;
    }
    std::vector<OctoPoint> init_map_points;
    init_map_points.reserve(world_points.size());
    const Mat3 init_var = init_var_s * Mat3::Identity();
    for (const Vec3& p : world_points) init_map_points.push_back(OctoPoint{p, init_var});
    octo_map->Insert(init_map_points);
}

void GP_LIO::PredictNode(const Vec18& xk, Vec18& xn, Mat18& F, Mat18& GQGt) const {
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

    Mat18 G = Mat18::Identity();
    G.block<3, 3>(kW, kPhi) = E(th, w);
    G.block<3, 3>(kW, kW) = Jr(th);

    Mat18 Q = Mat18::Zero();
    Eigen::Matrix2d qr;  // eq. (10)
    qr << d * d * d / 3.0, d * d / 2.0, d * d / 2.0, d;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) Q.block<3, 3>(3 * i, 3 * j) = qr(i, j) * param->qc_rot * Mat3::Identity();
    Eigen::Matrix3d qp;  // eq. (6)
    const double d2 = d * d, d3 = d2 * d;
    qp << d3 * d2 / 20.0, d2 * d2 / 8.0, d3 / 6.0, d2 * d2 / 8.0, d3 / 3.0, d2 / 2.0, d3 / 6.0, d2 / 2.0, d;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) Q.block<3, 3>(kP + 3 * i, kP + 3 * j) = qp(i, j) * param->qc_pos * Mat3::Identity();
    GQGt = G * Q * G.transpose();
}

void GP_LIO::SetWindow(const Vec18& xk, const Vec6& bias, const MatR& Pr) {
    Vec18 xn;
    Mat18 F, GQGt;
    PredictNode(xk, xn, F, GQGt);
    x << xk, xn, bias;
    // y = T r + noise, r = (node k, biases): node k+1 = F node k, the biases carry over (eq. (11) random walk)
    Eigen::Matrix<double, NY, NR> T = Eigen::Matrix<double, NY, NR>::Zero();
    T.block<NX, NX>(0, 0).setIdentity();
    T.block<NX, NX>(NX, 0) = F;
    T.block<NB, NB>(2 * NX, NX).setIdentity();
    P.noalias() = T * Pr * T.transpose();
    P.block<NX, NX>(NX, NX) += GQGt;
    P.block<3, 3>(kBg, kBg) += dt_s * param->qc_bg * Mat3::Identity();
    P.block<3, 3>(kBa, kBa) += dt_s * param->qc_ba * Mat3::Identity();
    P = 0.5 * (P + P.transpose()).eval();
}

void GP_LIO::InitState(const Eigen::Quaterniond& R0, int64_t t0_ns, const Vec3& bg0) {
    anchor_ = R0.normalized();
    Vec18 x0 = Vec18::Zero();
    Vec6 bias = Vec6::Zero();
    bias.head<3>() = bg0;
    MatR P0 = MatR::Zero();
    P0.block<3, 3>(kPhi, kPhi).diagonal().setConstant(param->P0_rot);
    P0.block<3, 3>(kW, kW).diagonal().setConstant(param->P0_omega);
    P0.block<3, 3>(kP, kP).diagonal().setConstant(param->P0_pos);
    P0.block<3, 3>(kV, kV).diagonal().setConstant(param->P0_vel);
    P0.block<3, 3>(kA, kA).diagonal().setConstant(param->P0_acc);
    P0.block<3, 3>(NX, NX) = param->P0_bg.asDiagonal();
    P0.block<3, 3>(NX + 3, NX + 3) = param->P0_ba.asDiagonal();
    SetWindow(x0, bias, P0);
    t_prev_ns = t0_ns;
    t_cur_ns = t0_ns + param->dt_ns;
    num_window_ = 0;
    last_frame_ns_ = t0_ns;
}

void GP_LIO::Shift() {
    // Section 8.5: freeze the anchor at node k-1, drop node k-1, predict node k+1; the biases stay (state of the new
    // window = node k's biases plus a random-walk step)
    const Vec3 phi_old = x.segment<3>(kPhi);
    const Vec18 xk = x.segment<NX>(NX);
    const Vec6 bias = x.tail<NB>();
    const Vec3 phi_retained = xk.segment<3>(kPhi);
    anchor_ = (anchor_ * Eigen::Quaterniond(Exp(phi_old))).normalized();

    // In the new fixed anchor, the retained additive rotation perturbation is
    // J_anchor * delta_phi_old + delta_phi_retained.
    const Mat3 J_anchor = JrInv(phi_retained) * Exp(-phi_retained) * Jr(phi_old);
    const Eigen::Matrix<double, 3, NR> cross = J_anchor * P.block<3, NR>(kPhi, NX);
    MatR Pr = P.bottomRightCorner<NR, NR>();
    Pr.block<3, NR>(kPhi, 0) += cross;
    Pr.block<NR, 3>(0, kPhi) += cross.transpose();
    Pr.block<3, 3>(kPhi, kPhi) += J_anchor * P.block<3, 3>(kPhi, kPhi) * J_anchor.transpose();
    if (ba_pending_) {
        // Gamma through the prediction, A = T B: the retained part with J_anchor on its attitude, node k+1 by F
        Eigen::Matrix<double, NR, 6> gr = ba_gamma_.bottomRows<NR>();
        gr.topRows<3>() += J_anchor * ba_gamma_.topRows<3>();
        Vec18 xn;
        Mat18 F, GQGt;
        PredictNode(xk, xn, F, GQGt);
        ba_gamma_.topRows<NX>() = gr.topRows<NX>();
        ba_gamma_.middleRows<NX>(NX) = F * gr.topRows<NX>();
        ba_gamma_.bottomRows<NB>() = gr.bottomRows<NB>();
    }

    SetWindow(xk, bias, Pr);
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
    // the biases are constant inside the window
    out.bg = xs.segment<3>(kBg);
    out.ba = xs.segment<3>(kBa);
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
        d.body_cov = PointCovariance(d.point_body, param->range_err, param->angle_err);
    }
    TimeProfiler::Instance().Add("gp/1_preprocess", timer.ElapsedMiniSeconds());

    Timer t_step;
    IterativeUpdate();
    t_step.ElapsedMiniSeconds(true);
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
    TimeProfiler::Instance().Add("gp/3_register", t_step.ElapsedMiniSeconds(true));
    const double t_update = timer.ElapsedMiniSeconds(true);
    if (gp_ba_) {
        for (const GpPointData& pt : pt_meas) {
            ++match_count_[pt.if_valid ? 0 : pt.miss];
            match_count_[4] += pt.if_valid && pt.near;
        }
        UpdateBAFrame();
    } else
        InsertMapPoints();
    const double t_map = timer.ElapsedMiniSeconds(true);
    VLOG(1) << "time [ms]: update " << t_update << " map " << t_map << " points " << pt_meas.size();
    if (num_window_ % 1000 == 0) {
        LOG(INFO) << "Node at " << NS_TO_S(t_cur_ns) << " s: v " << x.segment<3>(NX + kV).transpose() << " bg "
                  << x.segment<3>(kBg).transpose() << " ba " << x.segment<3>(kBa).transpose() << " (std "
                  << P.block<3, 3>(kBa, kBa).diagonal().cwiseSqrt().transpose() << ")";
        const double all = std::max<int64_t>(1, match_count_[0] + match_count_[1] + match_count_[2] + match_count_[3]);
        if (gp_ba_)
            LOG(INFO) << "GpBA match so far: matched " << match_count_[0] / all
                      << " (by cell means " << match_count_[4] / all << ") no voxel " << match_count_[1] / all
                      << " no plane " << match_count_[2] / all << " too far " << match_count_[3] / all;
    }
}

// Accumulate the registered points of every window; once frame_dt is covered, the accumulated points become one
// BA frame at the current end node: inserted into the map, then the BA runs and corrects the GP state.
void GP_LIO::UpdateBAFrame() {
    if (param->ba_async) {
        UpdateBAFrameAsync();
        return;
    }
    for (const auto& pt : pt_meas) ba_points_.push_back({pt.point_world, pt.world_cov});
    if (t_cur_ns - last_frame_ns_ < frame_period_ns_) return;
    Timer timer;
    const Eigen::Isometry3d end = NodePose(1);
    BaPose odom;
    odom.R = end.linear();
    odom.p = end.translation();
    // world -> body frame of the end node
    const Mat3 Rt = odom.R.transpose();
    for (auto& pt : ba_points_) {
        pt.p = Rt * (pt.p - odom.p);
        pt.var = Rt * pt.var * odom.R;
    }
    gp_ba_->AddFrame(t_cur_ns, odom, std::move(ba_points_), param->ba_optimize);
    ba_points_.clear();
    last_frame_ns_ = t_cur_ns;
    const BaPose& updated = gp_ba_->Newest();
    Timer t_fb;
    if (param->ba_optimize && (updated.p != odom.p || updated.R != odom.R)) {
        CorrectFromBA(updated);
        for (auto& pt : pt_meas) {
            Interp it;
            Interpolate(pt.coeff, it, false);
            pt.point_world = it.R * pt.point_body + it.p;
            pt.world_cov = it.R * pt.body_cov * it.R.transpose();
        }
    }
    TimeProfiler::Instance().Add("ba/6_feedback", t_fb.ElapsedMiniSeconds());
    TimeProfiler::Instance().Add("gp/lba_frame", timer.ElapsedMiniSeconds());
}

void GP_LIO::CorrectFromBA(const BaPose& refined) {
    const Eigen::Isometry3d end = NodePose(1);
    Eigen::AngleAxisd aa(end.linear().transpose() * refined.R);
    const Vec3 angle = aa.angle() * aa.axis();
    Eigen::Matrix<double, 6, 1> innovation;
    innovation << refined.p - end.translation(), angle;
    // Both additive rotation increments contribute to the physical endpoint orientation.
    Eigen::Matrix<double, 6, NY> H = Eigen::Matrix<double, 6, NY>::Zero();
    H.block<3, 3>(0, NX + kP).setIdentity();
    const Vec3 right = x.segment<3>(NX + kPhi);
    const Mat3 inverse_left = JrInv(-angle);
    H.block<3, 3>(3, kPhi) = inverse_left * Exp(-right) * Jr(x.segment<3>(kPhi));
    H.block<3, 3>(3, NX + kPhi) = inverse_left * Jr(right);
    const Eigen::Matrix<double, NY, 6> cross = P * H.transpose();
    Eigen::Matrix<double, 6, 6> S = H * cross;
    S.diagonal().head<3>().array() += param->fb_std_pos * param->fb_std_pos;
    S.diagonal().tail<3>().array() += param->fb_std_ort * param->fb_std_ort;
    // Regularised mean adjustment in the current additive GP chart. The clouds have
    // already entered the IEKF, so do not contract P as for an independent observation.
    x += cross * S.ldlt().solve(innovation);
}

Eigen::Matrix<double, 6, NY> GP_LIO::EndPoseJacobian() const {
    Eigen::Matrix<double, 6, NY> G = Eigen::Matrix<double, 6, NY>::Zero();
    G.block<3, 3>(0, NX + kP).setIdentity();
    const Vec3 right = x.segment<3>(NX + kPhi);
    G.block<3, 3>(3, kPhi) = Exp(-right) * Jr(x.segment<3>(kPhi));
    G.block<3, 3>(3, NX + kPhi) = Jr(right);
    return G;
}

// lba.async_feedback: as UpdateBAFrame, but the BA of a closed frame runs in ba_job_ and its result is applied at a
// later window (ApplyBA); a closing frame waits for the previous BA, so at most one is in progress.
void GP_LIO::UpdateBAFrameAsync() {
    const bool closing = t_cur_ns - last_frame_ns_ >= frame_period_ns_;
    const size_t first = ba_points_.size();
    for (const auto& pt : pt_meas) ba_points_.push_back({pt.point_world, pt.world_cov});
    if (ba_pending_) {
        BaWindow w;
        w.t_end_ns = t_cur_ns;
        w.x = x;
        w.anchor = anchor_;
        w.gamma = ba_gamma_;
        w.first = first;
        w.body.reserve(pt_meas.size());
        w.body_cov.reserve(pt_meas.size());
        w.coeff.reserve(pt_meas.size());
        for (const auto& pt : pt_meas) {
            w.body.push_back(pt.point_body);
            w.body_cov.push_back(pt.body_cov);
            w.coeff.push_back(pt.coeff);
        }
        ba_windows_.push_back(std::move(w));
        Timer t_wait;
        if (closing) ba_job_.wait();
        TimeProfiler::Instance().Add("ba/7_wait", t_wait.ElapsedMiniSeconds());
        if (ba_job_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) ApplyBA();
    }
    if (!closing) return;
    Timer timer;
    const Eigen::Isometry3d end = NodePose(1);
    BaPose odom;
    odom.R = end.linear();
    odom.p = end.translation();
    // world -> body frame of the end node
    const Mat3 Rt = odom.R.transpose();
    for (auto& pt : ba_points_) {
        pt.p = Rt * (pt.p - odom.p);
        pt.var = Rt * pt.var * odom.R;
    }
    gp_ba_->InsertFrame(t_cur_ns, odom, std::move(ba_points_), param->ba_optimize);
    ba_points_.clear();
    last_frame_ns_ = t_cur_ns;
    // Gamma_k = P_k|k G^T, and the window of the closure (no points: they are in the frame)
    const Eigen::Matrix<double, 6, NY> G = EndPoseJacobian();
    ba_odom_ = odom;
    ba_gamma_ = P * G.transpose();
    ba_ggam_ = G * ba_gamma_;
    ba_windows_.clear();
    BaWindow w;
    w.t_end_ns = t_cur_ns;
    w.x = x;
    w.anchor = anchor_;
    w.gamma = ba_gamma_;
    w.first = 0;
    ba_windows_.push_back(std::move(w));
    GpBA* ba = gp_ba_.get();
    ba_job_ = std::async(std::launch::async, [ba]() { ba->Solve(); });
    ba_pending_ = true;
    TimeProfiler::Instance().Add("gp/lba_frame", timer.ElapsedMiniSeconds());
}

void GP_LIO::ApplyBA() {
    Timer t_fb;
    ba_job_.get();
    ba_pending_ = false;
    TimeProfiler::Instance().Add("ba/8_delay_windows", static_cast<double>(ba_windows_.size()) - 1.0);  // N, a count
    const BaPose refined = gp_ba_->Newest();
    gp_ba_->FinishFrame();  // the map at the refined poses, together with the state
    if (!param->ba_optimize) {
        ba_windows_.clear();
        return;
    }
    // the discrepancy of the refined and the saved end pose, and xi of eq. (feedback)
    Eigen::AngleAxisd aa(ba_odom_.R.transpose() * refined.R);
    const Vec3 angle = aa.angle() * aa.axis();
    Eigen::Matrix<double, 6, 1> e;
    e << refined.p - ba_odom_.p, angle;
    discrepancy_.push_back({static_cast<double>(last_frame_ns_), e.head<3>().norm(), angle.norm()});
    {
        const Eigen::Quaterniond qo(ba_odom_.R), qr(refined.R);
        ba_poses_.push_back({static_cast<double>(last_frame_ns_), ba_odom_.p.x(), ba_odom_.p.y(), ba_odom_.p.z(), qo.x(),
                             qo.y(), qo.z(), qo.w(), refined.p.x(), refined.p.y(), refined.p.z(), qr.x(), qr.y(), qr.z(),
                             qr.w()});
    }
    Eigen::Matrix<double, 6, 6> D = Eigen::Matrix<double, 6, 6>::Identity();
    D.bottomRightCorner<3, 3>() = JrInv(-angle);
    Eigen::Matrix<double, 6, 6> S = D * ba_ggam_ * D.transpose();
    S.diagonal().head<3>().array() += param->fb_std_pos * param->fb_std_pos;
    S.diagonal().tail<3>().array() += param->fb_std_ort * param->fb_std_ort;
    const Eigen::Matrix<double, 6, 1> xi = D.transpose() * S.ldlt().solve(e);
    // the current state, then every window since the closure: its end-node pose for the output, its points again
    // point-to-plane residuals of the current window's points on the refitted map, at the current state (no side effect)
    auto p2pl = [this]() {
        const int n = static_cast<int>(pt_meas.size());
        std::vector<double> r(n, std::numeric_limits<double>::quiet_NaN());
#pragma omp parallel for num_threads(param->num_threads) if (n > kMinParallelPoints)
        for (int i = 0; i < n; ++i) {
            Interp it;
            Interpolate(pt_meas[i].coeff, it, false);
            const Vec3 pw = it.R * pt_meas[i].point_body + it.p;
            BaHit plane;
            if (gp_ba_->Query(pw, &plane)) r[i] = plane.normal.dot(pw) + plane.d;
        }
        return r;
    };
    const std::vector<double> r_before = p2pl();
    {
        const Vec3 v0 = x.segment<3>(gp::NX + gp::kV);
        x += ba_gamma_ * xi;
        const Vec3 v1 = x.segment<3>(gp::NX + gp::kV);
        fb_velocity_.push_back({static_cast<double>(t_cur_ns), v0.x(), v0.y(), v0.z(), v1.x(), v1.y(), v1.z()});
    }
    {
        const std::vector<double> r_after = p2pl();
        // over the points that hit a plane both before and after
        double n0 = 0, n1 = 0, n = 0, a0 = 0, a1 = 0, s0 = 0, s1 = 0;
        for (size_t i = 0; i < r_before.size(); ++i) {
            const bool h0 = !std::isnan(r_before[i]), h1 = !std::isnan(r_after[i]);
            n0 += h0;
            n1 += h1;
            if (!h0 || !h1) continue;
            n += 1;
            a0 += std::abs(r_before[i]);
            a1 += std::abs(r_after[i]);
            s0 += r_before[i] * r_before[i];
            s1 += r_after[i] * r_after[i];
        }
        if (n > 0)
            fb_p2pl_.push_back({static_cast<double>(t_cur_ns), n0, n1, n, a0 / n, a1 / n, std::sqrt(s0 / n),
                                std::sqrt(s1 / n)});
    }
    const Eigen::Quaterniond anchor_now = anchor_;
    const Vec42 x_now = x;
    corrections_.clear();
    for (const BaWindow& w : ba_windows_) {
        const Vec42 xc = w.x + w.gamma * xi;
        anchor_ = w.anchor;
        x = xc;
        if (w.t_end_ns != t_cur_ns) corrections_.emplace_back(w.t_end_ns, NodePose(1));
        const int n = static_cast<int>(w.body.size());
#pragma omp parallel for num_threads(param->num_threads) if (n > kMinParallelPoints)
        for (int i = 0; i < n; ++i) {
            Interp it;
            Interpolate(w.coeff[i], it, false);
            BaPoint& bp = ba_points_[w.first + i];
            bp.p = it.R * w.body[i] + it.p;
            bp.var = it.R * w.body_cov[i] * it.R.transpose();
        }
    }
    anchor_ = anchor_now;
    x = x_now;
    for (auto& pt : pt_meas) {
        Interp it;
        Interpolate(pt.coeff, it, false);
        pt.point_world = it.R * pt.point_body + it.p;
        pt.world_cov = it.R * pt.body_cov * it.R.transpose();
    }
    ba_windows_.clear();
    TimeProfiler::Instance().Add("ba/6_feedback", t_fb.ElapsedMiniSeconds());
}

void GP_LIO::FlushBA() {
    if (!ba_pending_) return;
    ApplyBA();
}

GP_LIO::PoseCorrections GP_LIO::TakeCorrections() {
    PoseCorrections out;
    out.swap(corrections_);
    return out;
}

void GP_LIO::InsertMapPoints() {
    std::vector<OctoPoint> points;
    points.reserve(pt_meas.size());
    for (const GpPointData& pt : pt_meas)
        points.push_back(OctoPoint{pt.point_world, pt.world_cov + param->map_pose_var * Mat3::Identity()});
    octo_map->Insert(points);
}

int GP_LIO::Match() {
    const int num_pt = static_cast<int>(pt_meas.size());
#pragma omp parallel for num_threads(param->num_threads) schedule(dynamic) if (num_pt > kMinParallelPoints)
    for (int i = 0; i < num_pt; i++) {
        GpPointData& pt = pt_meas[i];
        pt.if_valid = false;
        Interp it;
        Interpolate(pt.coeff, it, false);
        pt.point_world = it.R * pt.point_body + it.p;
        const Mat3 var_meas = it.R * pt.body_cov * it.R.transpose();
        OctoPlaneHit hit;
        bool matched;
        if (gp_ba_) {
            BaHit plane;
            matched = gp_ba_->Query(pt.point_world, &plane);
            pt.miss = matched ? 0 : plane.miss;
            pt.near = matched && plane.near;
            if (matched) {
                hit.normal = plane.normal;
                hit.d = plane.d;
                hit.plane_sigma = plane.plane_sigma;
            }
        } else {
            matched = octo_map->Query(pt.point_world, &hit);
        }
        if (matched) {
            pt.if_valid = true;
            pt.ppl_normal = hit.normal;
            pt.ppl_d = hit.d;
            // Paper eq. (13): uncertain plane plus current LiDAR point.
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
    imu.H.block<3, 3>(0, kBa).setIdentity();
    imu.H.bottomRows<3>().noalias() = Jr(it.theta) * it.Kd + E(it.theta, it.theta_dot) * it.K;
    imu.H.block<3, 3>(3, kBg).setIdentity();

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
    double t_match = 0.0, t_solve = 0.0;  // summed over the iterations of this window: matching, normal equations + solve
    Timer t_part;
    auto residual_stats = [this](double& rms, double& med) {  // |z| of the points used in the last BuildSystem
        std::vector<double> a;
        for (const GpPointData& pt : pt_meas)
            if (pt.if_valid && pt.if_used) a.push_back(std::abs(pt.z));
        rms = med = 0.0;
        if (a.empty()) return;
        for (double v : a) rms += v * v;
        rms = std::sqrt(rms / a.size());
        std::nth_element(a.begin(), a.begin() + a.size() / 2, a.end());
        med = a[a.size() / 2];
    };
    std::array<double, 5> diag{static_cast<double>(t_cur_ns), 0, 0, 0, 0};
    for (iter = 1; iter <= kMaxIter; ++iter) {
        t_part.ElapsedMiniSeconds(true);
        num_eff = Match();
        t_match += t_part.ElapsedMiniSeconds(true);
        num_used = BuildSystem(P_prior, N, b);
        if (iter == 1) {
            diag[1] = num_used;
            residual_stats(diag[2], diag[3]);
        }
        // the step of eq. (54) without inverting the prior, (P^-1 + N)^-1 = (I + P N)^-1 P:
        //   delta = -(I + P N)^-1 (e + P b),  e = x - x_prior
        lu.compute(I + P_prior * N);
        const Vec42 delta = -lu.solve((x - x_prior) + P_prior * b);
        x += delta;
        double n2 = 0.0;
        for (int m = 0; m < 2; ++m) {
            n2 += delta.segment<3>(m * NX + kPhi).squaredNorm() + delta.segment<3>(m * NX + kP).squaredNorm();
        }
        t_solve += t_part.ElapsedMiniSeconds(true);
        if (std::sqrt(n2) < kIterEps) break;
    }
    {
        double med;
        residual_stats(diag[4], med);  // at the last linearisation point
        prior_residual_.push_back(diag);
    }
    t_part.ElapsedMiniSeconds(true);
    P = lu.solve(P_prior);  // eq. (55), at the last linearisation point
    P = 0.5 * (P + P.transpose()).eval();
    // Gamma through the update: the posterior mean moves by (I - K H) = (I + P N)^-1 times a prior-mean change
    if (ba_pending_) ba_gamma_ = lu.solve(ba_gamma_);
    t_solve += t_part.ElapsedMiniSeconds(true);
    const double t_iekf = timer.ElapsedMiniSeconds();
    TimeProfiler::Instance().Add("gp/iekf", t_iekf);
    TimeProfiler::Instance().Add("gp/2a_match", t_match);
    TimeProfiler::Instance().Add("gp/2b_iekf_solve", t_solve);
    TimeProfiler::Instance().Add("gp/2c_iekf_iterations", std::min(iter, kMaxIter));  // a count, not ms
    int acc_gated = 0;
    for (const GpImuData& imu : imu_meas) acc_gated += !imu.if_acc_valid;
    VLOG(1) << "Points: " << pt_meas.size() << " matched " << num_eff << " used " << num_used << " Imu: "
            << imu_meas.size() << " (acc gated " << acc_gated << ") iterations " << std::min(iter, kMaxIter)
            << " Time: " << t_iekf;
}

}  // namespace kuma_lio
