// Planar LiDAR case study: the GP two-node Kalman filter of gp_recursive_estimator_v3.pdf against CTE-MLO's
// single-state filter, with the same prior, the same data and the same iterated update.
//   gp  : two nodes per window, every point mapped with the GP bridge Lambda(tau) y_{k-1} + Psi(tau) y_k (Sec. 4, 7)
//   cte : one state at the window start, in-window poses extrapolated with Phi(dt) (Sec. 8)
//
// Scene: rigid body (x, y, psi) inside a known 40 m x 30 m rectangular room. A rotating 2-D LiDAR (10 Hz, 1800 points
// per revolution, every point with its own timestamp, range noise 2 cm) gives point-to-wall residuals
// h = n^T (R(psi(t_i)) p_i + t(t_i)) + d with known association (as with GPTR's prior map).
//
// Prior of both filters: WNOJ on position [p, v, a] per axis (PSD kQPos), WNOA on yaw [psi, omega] (PSD kQYaw).
// The yaw is a scalar in the plane, so the prior is linear and exact; only the measurement is nonlinear.
//
// Truth: a quasi-periodic position, each axis a sum of three sines whose random frequencies are not in integer ratio,
// so the path does not close or retrace itself within a run, and a steadily rotating yaw with a slow variation and one
// small vibration,
//   psi = psi0 + om0 t + a1 sin(w1 t + ph1) + a2 sin(w2 t + ph2),
// with random amplitudes, frequencies, phases and spin direction per run. Nominal spin kSpinRate, slow sine kSlowAmp at
// kSlowHz, vibration at kVibHz whose amplitude gives the peak angular acceleration kVibAcc.
//
//   gp_case_study --out_dir DIR [--runs 100] [--sweep_runs 20] [--seed 1]
// writes the CSV files that gp_case_study.py plots (gp_case_study.py also builds and runs this program).

#include <gflags/gflags.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

DEFINE_string(out_dir, ".", "directory for the CSV files");
DEFINE_int32(runs, 100, "Monte Carlo runs per window length");
DEFINE_int32(sweep_runs, 20, "Monte Carlo runs per point of the prior-scale sweep");
DEFINE_int32(seed, 1, "random seed");

namespace {

using Vec2 = Eigen::Vector2d;
using Mat2 = Eigen::Matrix2d;
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using V8 = Eigen::Matrix<double, 8, 1>;
using M8 = Eigen::Matrix<double, 8, 8>;
using V16 = Eigen::Matrix<double, 16, 1>;
using M16 = Eigen::Matrix<double, 16, 16>;

constexpr double kQPos = 1e3;        // PSD of the jerk, WNOJ position prior [m^2/s^5]
constexpr double kQYaw = 1e2;        // PSD of the angular acceleration, WNOA yaw prior [rad^2/s^3]
constexpr double kRangeSigma = 0.02;  // LiDAR range noise std [m]
constexpr int kPtsPerRev = 1800;      // LiDAR points per revolution
constexpr double kRevHz = 10.0;       // LiDAR revolutions per second
constexpr int kIters = 3;             // Gauss-Newton iterations per window, both filters
// position: per axis (x, y) three sines with nominal amplitudes [m] and frequencies [Hz]
constexpr double kPathAmp[2][3] = {{8.0, 4.0, 2.0}, {6.0, 3.0, 1.5}};
constexpr double kPathHz[2][3] = {{0.05, 0.11, 0.17}, {0.07, 0.13, 0.19}};
constexpr double kSpinRate = 2.0;     // nominal yaw rate [rad/s]
constexpr double kSlowAmp = 0.3;      // slow yaw variation [rad]
constexpr double kSlowHz = 0.25;      // its frequency [Hz]
constexpr double kVibHz = 6.0;        // yaw vibration frequency [Hz]
constexpr double kVibAcc = 30.0;      // peak angular acceleration of the vibration [rad/s^2]
constexpr int kWindows[] = {20, 30, 50};  // window lengths [ms]
constexpr int kWindowMs = 20;      // window of the qualitative run [ms]
constexpr int kDurationMs = 20000;  // 20 s per run
constexpr double kHx = 20.0, kHy = 15.0;  // room [-20, 20] x [-15, 15] m

// node state layout: [px, py, vx, vy, ax, ay, psi, omega]
constexpr int kP = 0, kV = 2, kA = 4, kPsi = 6, kOm = 7;
// prior of the first node, diagonal variances
const V8 kP0 = (V8() << 1e-2, 1e-2, 1e-1, 1e-1, 1.0, 1.0, 4e-4, 1e-1).finished();

// ---------------------------------------------------------------- prior (doc Sec. 3)
M8 Fnode(double d) {
    M8 F = M8::Identity();
    for (int i = 0; i < 2; ++i) {
        F(kP + i, kV + i) = d;
        F(kP + i, kA + i) = 0.5 * d * d;
        F(kV + i, kA + i) = d;
    }
    F(kPsi, kOm) = d;
    return F;
}
M8 Qnode(double d, double qp, double qy) {
    const double d2 = d * d, d3 = d2 * d, d4 = d3 * d, d5 = d4 * d;
    M8 Q = M8::Zero();
    for (int i = 0; i < 2; ++i) {
        const int ix[3] = {kP + i, kV + i, kA + i};
        const double q[3][3] = {{d5 / 20, d4 / 8, d3 / 6}, {d4 / 8, d3 / 3, d2 / 2}, {d3 / 6, d2 / 2, d}};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) Q(ix[r], ix[c]) = qp * q[r][c];
    }
    Q(kPsi, kPsi) = qy * d3 / 3;
    Q(kPsi, kOm) = Q(kOm, kPsi) = qy * d2 / 2;
    Q(kOm, kOm) = qy * d;
    return Q;
}

// first rows of the GP bridge (doc Sec. 4.1, 4.2): WNOJ position [p, v, a], WNOA yaw [psi, omega]
void BridgeWnoj(double a, double D, Vec3& lam, Vec3& psi) {
    const double b = 1.0 - a;
    lam << b * b * b * (1 + 3 * a + 6 * a * a), D * a * b * b * b * (1 + 3 * a), 0.5 * D * D * a * a * b * b * b;
    psi << a * a * a * (10 - 15 * a + 6 * a * a), -D * a * a * a * b * (4 - 3 * a), 0.5 * D * D * a * a * a * b * b;
}
void BridgeWnoa(double a, double D, Vec2& lam, Vec2& psi) {
    const double b = 1.0 - a;
    lam << b * b * (1 + 2 * a), D * a * b * b;
    psi << a * a * (3 - 2 * a), -D * a * a * b;
}

// closed forms against the defining expressions Psi = Q(tau) Phi(D-tau)^T Q(D)^-1, Lambda = Phi(tau) - Psi Phi(D)
double SelfCheck() {
    double err = 0.0;
    const double D = 0.05;
    for (double a : {0.1, 0.37, 0.5, 0.81, 1.0}) {
        const double tau = a * D;
        const M8 Psi = Qnode(tau, 1.0, 1.0) * Fnode(D - tau).transpose() * Qnode(D, 1.0, 1.0).inverse();
        const M8 Lam = Fnode(tau) - Psi * Fnode(D);
        Vec3 lp, pp;
        Vec2 ly, py;
        BridgeWnoj(a, D, lp, pp);
        BridgeWnoa(a, D, ly, py);
        for (int i = 0; i < 2; ++i) {
            const int ix[3] = {kP + i, kV + i, kA + i};
            for (int m = 0; m < 3; ++m)
                err = std::max({err, std::abs(Lam(kP + i, ix[m]) - lp(m)), std::abs(Psi(kP + i, ix[m]) - pp(m))});
        }
        err = std::max({err, std::abs(Lam(kPsi, kPsi) - ly(0)), std::abs(Lam(kPsi, kOm) - ly(1)),
                        std::abs(Psi(kPsi, kPsi) - py(0)), std::abs(Psi(kPsi, kOm) - py(1))});
    }
    return err;
}

Mat2 Rot(double psi) {
    const double c = std::cos(psi), s = std::sin(psi);
    return (Mat2() << c, -s, s, c).finished();
}
Mat2 dRot(double psi) {  // dR/dpsi
    const double c = std::cos(psi), s = std::sin(psi);
    return (Mat2() << -s, -c, c, -s).finished();
}
double Wrap(double a) { return std::atan2(std::sin(a), std::cos(a)); }

// ---------------------------------------------------------------- scene
struct MotionCurve {
    double pa[2][3], pw[2][3], pph[2][3];          // axis i: p_i = sum_j pa[i][j] sin(pw[i][j] t + pph[i][j])
    double psi0, om0, a1, w1, ph1, a2, w2, ph2;  // psi = psi0 + om0 t + sum_i a_i sin(w_i t + ph_i)
    V8 State(double t) const {
        V8 x;
        for (int i = 0; i < 2; ++i) {
            x(kP + i) = x(kV + i) = x(kA + i) = 0.0;
            for (int j = 0; j < 3; ++j) {
                const double a = pa[i][j], w = pw[i][j], s = std::sin(w * t + pph[i][j]), c = std::cos(w * t + pph[i][j]);
                x(kP + i) += a * s, x(kV + i) += a * w * c, x(kA + i) -= a * w * w * s;
            }
        }
        x(kPsi) = psi0 + om0 * t + a1 * std::sin(w1 * t + ph1) + a2 * std::sin(w2 * t + ph2);
        x(kOm) = om0 + a1 * w1 * std::cos(w1 * t + ph1) + a2 * w2 * std::cos(w2 * t + ph2);
        return x;
    }
    double YawAcc(double t) const {
        return -a1 * w1 * w1 * std::sin(w1 * t + ph1) - a2 * w2 * w2 * std::sin(w2 * t + ph2);
    }
};

MotionCurve RandomMotion(std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u(-1.0, 1.0), ph(-M_PI, M_PI);
    MotionCurve m;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j) {
            m.pa[i][j] = kPathAmp[i][j] * (1 + 0.2 * u(rng));
            m.pw[i][j] = 2 * M_PI * kPathHz[i][j] * (1 + 0.2 * u(rng));
            m.pph[i][j] = ph(rng);
        }
    m.psi0 = ph(rng);
    m.om0 = (u(rng) < 0 ? -1.0 : 1.0) * kSpinRate * (1 + 0.2 * u(rng));
    m.a1 = kSlowAmp * (1 + 0.2 * u(rng)), m.w1 = 2 * M_PI * kSlowHz * (1 + 0.1 * u(rng)), m.ph1 = ph(rng);
    const double wv = 2 * M_PI * kVibHz;
    m.a2 = kVibAcc / (wv * wv) * (1 + 0.2 * u(rng)), m.w2 = wv * (1 + 0.1 * u(rng)), m.ph2 = ph(rng);
    return m;
}

struct Point {
    double t_ms;  // timestamp [ms]
    Vec2 pb;      // measured point in the body frame
    Vec2 n;       // wall normal (world)
    double d;     // wall offset, n^T x + d = 0
    Vec2 ub;      // beam direction in the body frame
};

// first wall hit by the ray s + t u from inside the room
bool Cast(const Vec2& s, const Vec2& u, Vec2& n, double& d, double& rho) {
    double best = 1e9;
    auto hit = [&](double t, const Vec2& nn, double dd) {
        if (t > 1e-6 && t < best) best = t, n = nn, d = dd;
    };
    if (u.x() > 1e-12) hit((kHx - s.x()) / u.x(), Vec2(1, 0), -kHx);
    if (u.x() < -1e-12) hit((-kHx - s.x()) / u.x(), Vec2(1, 0), kHx);
    if (u.y() > 1e-12) hit((kHy - s.y()) / u.y(), Vec2(0, 1), -kHy);
    if (u.y() < -1e-12) hit((-kHy - s.y()) / u.y(), Vec2(0, 1), kHy);
    rho = best;
    return best < 1e8;
}

struct RunData {
    MotionCurve motion_curve;
    std::vector<Point> pts;
    V8 x0;  // prior mean of the first node: the true initial state
};

RunData SimulateRunData(std::mt19937_64& rng) {
    std::normal_distribution<double> n01(0.0, 1.0);
    RunData run_data;
    // generate motion
    run_data.motion_curve = RandomMotion(rng);

    // generate points
    const double points_rate = kRevHz * kPtsPerRev;  // points per second
    const long total_pt_cnt = std::lround(points_rate * kDurationMs * 1e-3);
    run_data.pts.reserve(total_pt_cnt);
    for (long k = 1; k <= total_pt_cnt; ++k) {
        const double t = k / points_rate;
        const double beta = 2.0 * M_PI * std::fmod(t * kRevHz, 1.0);
        const V8 x = run_data.motion_curve.State(t);
        const Vec2 ub(std::cos(beta), std::sin(beta));
        const Vec2 uw = Rot(x(kPsi)) * ub;
        Point p;
        double rho;
        if (!Cast(x.segment<2>(kP), uw, p.n, p.d, rho)) continue;
        p.t_ms = t * 1e3;
        p.ub = ub;
        p.pb = (rho + kRangeSigma * n01(rng)) * ub;
        run_data.pts.push_back(p);
    }
    const V8 xt = run_data.motion_curve.State(0.0);
    run_data.x0 = xt;
    return run_data;
}

// ---------------------------------------------------------------- the two filters
struct Pose {
    Vec3 mean;  // px, py, psi
    Mat3 cov;
};

// residual and its Jacobian w.r.t. the pose (px, py, psi) at the point time
inline double Residual(const Point& p, const Vec3& pose, Eigen::RowVector3d& J, double& var) {
    const Mat2 R = Rot(pose(2));
    const double r = p.n.dot(R * p.pb + pose.head<2>()) + p.d;
    J << p.n.x(), p.n.y(), p.n.dot(dRot(pose(2)) * p.pb);
    var = kRangeSigma * kRangeSigma;
    return r;
}

// Gauss-Newton IEKF on a window (doc Sec. 7.4), rows[i] maps the state to the pose of point i.
// Square-root form y = y_pred + S u with P = S S^T, u ~ N(0, I): the joint prior of the two-node state is close to
// singular for short windows (its Schur complement is Q(D)), so P is never inverted. Both filters use this code.
template <int N>
void Iekf(Eigen::Matrix<double, N, 1>& y, Eigen::Matrix<double, N, N>& P, const std::vector<const Point*>& pts,
          const std::vector<Eigen::Matrix<double, 3, N>>& rows) {
    using VN = Eigen::Matrix<double, N, 1>;
    using MN = Eigen::Matrix<double, N, N>;
    if (pts.empty()) return;
    const Eigen::SelfAdjointEigenSolver<MN> es(P);
    const MN S = es.eigenvectors() * es.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal();
    const VN yp = y;
    VN u = VN::Zero();
    MN A;
    for (int it = 0; it < kIters; ++it) {
        y = yp + S * u;
        A = MN::Identity();
        VN b = -u;
        for (size_t i = 0; i < pts.size(); ++i) {
            const Vec3 pose = rows[i] * y;
            Eigen::RowVector3d J;
            double var;
            const double r = Residual(*pts[i], pose, J, var);
            const Eigen::Matrix<double, 1, N> Hs = J * rows[i] * S;
            A.noalias() += Hs.transpose() * Hs / var;
            b.noalias() -= Hs.transpose() * (r / var);
        }
        const VN du = A.ldlt().solve(b);
        u += du;
        if (du.norm() < 1e-10) break;
    }
    y = yp + S * u;
    P = S * A.ldlt().solve(S.transpose());
    P = 0.5 * (P + P.transpose());
}

// the present estimator: y = (node_{k-1}, node_k), window (t_{k-1}, t_k]
class GpTwoNode {
   public:
    static constexpr bool kTwoNode = true;
    GpTwoNode(double D, double qp, double qy) : D_(D), qp_(qp), qy_(qy), F_(Fnode(D)), Q_(Qnode(D, qp, qy)) {}
    void Init(const V8& x0, const M8& P0) { Predict(x0, P0); }
    void Update(const std::vector<const Point*>& pts, double t0_ms) {
        std::vector<Eigen::Matrix<double, 3, 16>> rows(pts.size());
        for (size_t i = 0; i < pts.size(); ++i) rows[i] = Rows((pts[i]->t_ms - t0_ms) * 1e-3 / D_);
        Iekf<16>(y_, P_, pts, rows);
    }
    Pose At(double tau) const {
        const double a = tau / D_;
        const Eigen::Matrix<double, 3, 16> H = Rows(a);
        const double ab = a * (1 - a);
        Pose p{H * y_, H * P_ * H.transpose()};
        p.cov(0, 0) += qp_ * std::pow(D_, 5) * std::pow(ab, 5) / 20;  // bridge covariance (doc Sec. 4.4)
        p.cov(1, 1) += qp_ * std::pow(D_, 5) * std::pow(ab, 5) / 20;
        p.cov(2, 2) += qy_ * std::pow(D_, 3) * std::pow(ab, 3) / 3;
        return p;
    }
    void Shift() { Predict(y_.tail<8>(), P_.bottomRightCorner<8, 8>()); }  // marginalise, predict (doc Sec. 7.5)

   private:
    Eigen::Matrix<double, 3, 16> Rows(double a) const {
        Vec3 lp, pp;
        Vec2 ly, py;
        BridgeWnoj(a, D_, lp, pp);
        BridgeWnoa(a, D_, ly, py);
        Eigen::Matrix<double, 3, 16> H = Eigen::Matrix<double, 3, 16>::Zero();
        for (int i = 0; i < 2; ++i) {
            const int ix[3] = {kP + i, kV + i, kA + i};
            for (int m = 0; m < 3; ++m) H(i, ix[m]) = lp(m), H(i, 8 + ix[m]) = pp(m);
        }
        H(2, kPsi) = ly(0), H(2, kOm) = ly(1), H(2, 8 + kPsi) = py(0), H(2, 8 + kOm) = py(1);
        return H;
    }
    void Predict(const V8& x, const M8& P) {
        y_ << x, F_ * x;
        P_.topLeftCorner<8, 8>() = P;
        P_.topRightCorner<8, 8>() = P * F_.transpose();
        P_.bottomLeftCorner<8, 8>() = F_ * P;
        P_.bottomRightCorner<8, 8>() = F_ * P * F_.transpose() + Q_;
    }
    double D_, qp_, qy_;
    M8 F_, Q_;
    V16 y_;
    M16 P_;
};

// CTE-MLO: one state at the window start t_k, window [t_k, t_k + D) (doc Sec. 8)
class CteSingle {
   public:
    static constexpr bool kTwoNode = false;
    CteSingle(double D, double qp, double qy) : D_(D), qp_(qp), qy_(qy), F_(Fnode(D)), Q_(Qnode(D, qp, qy)) {}
    void Init(const V8& x0, const M8& P0) { x_ = x0, P_ = P0; }
    void Update(const std::vector<const Point*>& pts, double t0_ms) {
        std::vector<Eigen::Matrix<double, 3, 8>> rows(pts.size());
        for (size_t i = 0; i < pts.size(); ++i) rows[i] = Rows((pts[i]->t_ms - t0_ms) * 1e-3);
        Iekf<8>(x_, P_, pts, rows);
    }
    Pose At(double dt) const {  // extrapolation, covariance from CTE (6): Phi P Phi^T + Q(dt)
        const Eigen::Matrix<double, 3, 8> H = Rows(dt);
        Pose p{H * x_, H * P_ * H.transpose()};
        p.cov(0, 0) += qp_ * std::pow(dt, 5) / 20;
        p.cov(1, 1) += qp_ * std::pow(dt, 5) / 20;
        p.cov(2, 2) += qy_ * std::pow(dt, 3) / 3;
        return p;
    }
    void Shift() {  // doc eq. 57
        x_ = F_ * x_;
        P_ = F_ * P_ * F_.transpose() + Q_;
    }

   private:
    Eigen::Matrix<double, 3, 8> Rows(double dt) const {  // pose rows of Phi(dt), doc eq. 51
        Eigen::Matrix<double, 3, 8> H = Eigen::Matrix<double, 3, 8>::Zero();
        for (int i = 0; i < 2; ++i) H(i, kP + i) = 1, H(i, kV + i) = dt, H(i, kA + i) = 0.5 * dt * dt;
        H(2, kPsi) = 1, H(2, kOm) = dt;
        return H;
    }
    double D_, qp_, qy_;
    M8 F_, Q_;
    V8 x_;
    M8 P_;
};

// Evaluation. Both filters use the same windows (multiples of delta from t = 0), so they see the same points.
//   mid: pose at the midpoint of each window, right after its update. The midpoint is never on a window boundary,
//        so both filters have used exactly the same data (all points up to the end of that window).
struct TimedPose {
    double t_ms;
    Pose pose;
};
using TimedPoses = std::vector<TimedPose>;

template <class Filter>
void RunFilter(const RunData& d, int delta_ms, double qp, double qy, TimedPoses& mid) {
    mid.clear();
    Filter filter(delta_ms * 1e-3, qp, qy);
    filter.Init(d.x0, M8(kP0.asDiagonal()));
    size_t ip = 0;
    for (int t0 = 0; t0 < kDurationMs; t0 += delta_ms) {
        const int t1 = t0 + delta_ms;
        // gp: (t0, t1], cte: [t0, t1); differs only for a point exactly on a boundary
        auto in = [&](double t) { return Filter::kTwoNode ? (t > t0 && t <= t1) : (t >= t0 && t < t1); };
        std::vector<const Point*> pts;
        while (ip < d.pts.size() && in(d.pts[ip].t_ms)) pts.push_back(&d.pts[ip++]);
        filter.Update(pts, t0);
        mid.push_back({t0 + 0.5 * delta_ms, filter.At(0.5 * delta_ms * 1e-3)});
        filter.Shift();
    }
}

// Monte Carlo statistics per evaluation time (same times in every run)
struct MonteCarlo {
    std::vector<double> t, se_pos, se_yaw, nees;
    int runs = 0;
    void Add(const RunData& d, const TimedPoses& tr) {
        if (runs++ == 0) {
            t.resize(tr.size()), se_pos.assign(tr.size(), 0), se_yaw.assign(tr.size(), 0), nees.assign(tr.size(), 0);
            for (size_t j = 0; j < tr.size(); ++j) t[j] = tr[j].t_ms * 1e-3;
        }
        for (size_t j = 0; j < tr.size(); ++j) {
            const V8 x = d.motion_curve.State(tr[j].t_ms * 1e-3);
            Vec3 e = tr[j].pose.mean - Vec3(x(kP), x(kP + 1), x(kPsi));
            e(2) = Wrap(e(2));
            se_pos[j] += e.head<2>().squaredNorm();
            se_yaw[j] += e(2) * e(2);
            nees[j] += e.dot(tr[j].pose.cov.ldlt().solve(e));
        }
    }
    void Summary(double& rp, double& ry, double& an) const {
        double a = 0, b = 0, c = 0;
        for (size_t j = 0; j < t.size(); ++j) a += se_pos[j], b += se_yaw[j], c += nees[j];
        const double n = double(runs) * t.size();
        rp = std::sqrt(a / n), ry = std::sqrt(b / n), an = c / (3.0 * n);
    }
};

}  // namespace

int main(int argc, char** argv) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    const std::string dir = FLAGS_out_dir + "/";
    std::printf("bridge closed form vs definition: max abs diff %.2e\n", SelfCheck());
    std::mt19937_64 rng(FLAGS_seed);

    // 1. qualitative run (mid evaluation)
    {
        const RunData run_data = SimulateRunData(rng);
        const int dm = kWindowMs;
        TimedPoses m1, m2;
        RunFilter<GpTwoNode>(run_data, dm, kQPos, kQYaw, m1);
        RunFilter<CteSingle>(run_data, dm, kQPos, kQYaw, m2);
        std::ofstream f(dir + "qual.csv");
        f << "t,gt_x,gt_y,gt_psi,gt_om,gt_alpha";
        for (const char* m : {"gp", "cte"})
            f << ',' << m << "_x," << m << "_y," << m << "_psi," << m << "_sx," << m << "_sy," << m << "_spsi";
        f << '\n';
        for (size_t j = 0; j < m1.size(); ++j) {
            const V8 x = run_data.motion_curve.State(m1[j].t_ms * 1e-3);
            f << m1[j].t_ms * 1e-3 << ',' << x(kP) << ',' << x(kP + 1) << ',' << x(kPsi) << ',' << x(kOm) << ','
              << run_data.motion_curve.YawAcc(m1[j].t_ms * 1e-3);
            for (const TimedPoses* tr : {&m1, &m2}) {
                const Pose& p = (*tr)[j].pose;
                f << ',' << p.mean(0) << ',' << p.mean(1) << ',' << x(kPsi) + Wrap(p.mean(2) - x(kPsi)) << ','
                  << std::sqrt(p.cov(0, 0)) << ',' << std::sqrt(p.cov(1, 1)) << ',' << std::sqrt(p.cov(2, 2));
            }
            f << '\n';
        }
        // returns of the qualitative run: time, true pose at that time, measured point in the body frame
        std::ofstream fs(dir + "scan.csv");
        fs << "t,gt_x,gt_y,gt_psi,bx,by\n";
        for (const Point& p : run_data.pts) {
            const V8 x = run_data.motion_curve.State(p.t_ms * 1e-3);
            fs << p.t_ms * 1e-3 << ',' << x(kP) << ',' << x(kP + 1) << ',' << x(kPsi) << ',' << p.pb.x() << ','
               << p.pb.y() << '\n';
        }
    }

    // 2. Monte Carlo over window lengths; same data for both filters. mc_runs.csv keeps every run's interior errors
    //    (squared position and yaw error, NEES) for the distribution over runs.
    std::ofstream mc(dir + "mc.csv"), sum(dir + "summary.csv"), runs(dir + "mc_runs.csv");
    mc << "delta,method,t,rmse_pos,rmse_yaw,anees\n";
    runs << "delta,method,run,t,se_pos,se_yaw,nees\n";
    auto write_run = [&](int dm, const char* method, int r, const RunData& d, const TimedPoses& tr) {
        for (const TimedPose& p : tr) {
            const V8 x = d.motion_curve.State(p.t_ms * 1e-3);
            Vec3 e = p.pose.mean - Vec3(x(kP), x(kP + 1), x(kPsi));
            e(2) = Wrap(e(2));
            runs << dm * 1e-3 << ',' << method << ',' << r << ',' << p.t_ms * 1e-3 << ',' << e.head<2>().squaredNorm()
                 << ',' << e(2) * e(2) << ',' << e.dot(p.pose.cov.ldlt().solve(e)) << '\n';
        }
    };
    sum << "delta,eval,method,rmse_pos,rmse_yaw,anees,runs\n";
    for (int dm : kWindows) {
        MonteCarlo monte_carlo[2];  // [gp/cte]
        TimedPoses mid;
        for (int r = 0; r < FLAGS_runs; ++r) {
            const RunData run_data = SimulateRunData(rng);
            RunFilter<GpTwoNode>(run_data, dm, kQPos, kQYaw, mid);
            monte_carlo[0].Add(run_data, mid);
            write_run(dm, "gp", r, run_data, mid);
            RunFilter<CteSingle>(run_data, dm, kQPos, kQYaw, mid);
            monte_carlo[1].Add(run_data, mid);
            write_run(dm, "cte", r, run_data, mid);
        }
        const char* meth[2] = {"gp", "cte"};
        for (int m = 0; m < 2; ++m) {
            const MonteCarlo& s = monte_carlo[m];
            for (size_t j = 0; j < s.t.size(); ++j)
                mc << dm * 1e-3 << ',' << meth[m] << ',' << s.t[j] << ',' << std::sqrt(s.se_pos[j] / s.runs) << ','
                   << std::sqrt(s.se_yaw[j] / s.runs) << ',' << s.nees[j] / (3.0 * s.runs) << '\n';
        }
        double r[2][3];
        for (int m = 0; m < 2; ++m) {
            monte_carlo[m].Summary(r[m][0], r[m][1], r[m][2]);
            sum << dm * 1e-3 << ",mid," << meth[m] << ',' << r[m][0] << ',' << r[m][1] << ',' << r[m][2] << ','
                << monte_carlo[m].runs << '\n';
        }
        std::printf("delta %.3f s mid: RMSE pos gp %.4f cte %.4f m | yaw gp %.5f cte %.5f rad | ANEES gp %.2f cte %.2f\n",
                    dm * 1e-3, r[0][0], r[1][0], r[0][1], r[1][1], r[0][2], r[1][2]);
    }

    // 3. prior-scale sweep (mid evaluation): both PSDs multiplied by s, so each filter can be compared at its own
    //    best prior
    std::ofstream sw(dir + "sweep.csv");
    sw << "delta,scale,method,rmse_pos,rmse_yaw,anees,runs\n";
    for (int dm : kWindows) {
        for (int e = -6; e <= 6; ++e) {
            const double s = std::pow(10.0, 0.5 * e);
            MonteCarlo sg, se;
            TimedPoses mid;
            for (int r = 0; r < FLAGS_sweep_runs; ++r) {
                const RunData d = SimulateRunData(rng);
                RunFilter<GpTwoNode>(d, dm, s * kQPos, s * kQYaw, mid);
                sg.Add(d, mid);
                RunFilter<CteSingle>(d, dm, s * kQPos, s * kQYaw, mid);
                se.Add(d, mid);
            }
            for (const auto& [name, st] : {std::pair<const char*, const MonteCarlo*>{"gp", &sg}, {"cte", &se}}) {
                double rp, ry, an;
                st->Summary(rp, ry, an);
                sw << dm * 1e-3 << ',' << s << ',' << name << ',' << rp << ',' << ry << ',' << an << ','
                   << FLAGS_sweep_runs << '\n';
            }
        }
    }
    std::printf("CSV files written to %s\n", FLAGS_out_dir.c_str());
    return 0;
}