// Planar LiDAR case study of the GP recursive estimator (GRECO, Sec. "Case Study"), in the style of SERE's case study:
// qualitative runs on Lissajous curves and Monte Carlo statistics (bias, RMSE and ANEES on every curve).
//
// Scene: rigid body (x, y, psi) inside a known 40 m x 30 m rectangular room. A rotating 2-D LiDAR (10 Hz, 1800 points
// per revolution, every point with its own timestamp, range noise 2 cm) gives point-to-wall residuals
// h = n^T (R(psi(t_i)) p_i + t(t_i)) + d with known association.
//
// Truth: Lissajous curve p_x = A_x cos(2 pi n_x t / T), p_y = A_y sin(2 pi n_y t / T), yaw
// psi = psi_0 + A_psi sin(2 pi n_x t / T), T = 20 s. Curves (n_x, n_y): A (1, 2), B (3, 2), C (3, 4), D (5, 4).
//
// Estimator: two knots (node_{k-1}, node_k) per interval, WNOJ prior on [p, v, a] per axis (PSD qp), WNOA prior on
// [psi, omega] (PSD qy), every point mapped with Lambda(tau) node_{k-1} + Psi(tau) node_k, iterated update.
// The pose at any time in the interval is interpolated with its covariance
//   Sigma(tau) = H(tau) P H(tau)^T + Q(tau) - Psi(tau) Phi(t_k, tau) Q(tau)        (pose rows).
//
//   gp_case_study --out_dir DIR [--runs 100] [--seed 1] [--cp 0.025 --cy 0.5] [--sweep]
// writes the CSV files that gp_case_study.py plots.
//   gp_case_study --out_dir DIR --compare
// compares it with the batch smoother (Gauss-Newton over all knots, same prior, residuals and interpolation); writes
// cmp_summary.csv.

#include <gflags/gflags.h>
#include <omp.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

DEFINE_string(out_dir, ".", "directory for the CSV files");
DEFINE_int32(runs, 100, "Monte Carlo runs");
DEFINE_int32(seed, 1, "random seed");
DEFINE_double(cp, 0.025, "WNOJ PSD = cp * (peak jerk of the curve)^2 [s]");
DEFINE_double(cy, 0.5, "WNOA PSD = cy * (peak angular acceleration of the curve)^2 [s]");
DEFINE_int32(threads, 4, "OpenMP threads for the Monte Carlo runs");
DEFINE_bool(sweep, false, "only print RMSE and ANEES for a range of prior scales on every curve");
DEFINE_bool(compare, false, "compare the recursive estimator with the batch smoother (cmp_summary.csv)");

namespace {

using Vec2 = Eigen::Vector2d;
using Mat2 = Eigen::Matrix2d;
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using V8 = Eigen::Matrix<double, 8, 1>;
using M8 = Eigen::Matrix<double, 8, 8>;
using V16 = Eigen::Matrix<double, 16, 1>;
using M16 = Eigen::Matrix<double, 16, 16>;

constexpr double kRangeSigma = 0.02;  // LiDAR range noise std [m]
constexpr int kPtsPerRev = 1800;      // LiDAR points per revolution
constexpr double kRevHz = 10.0;       // LiDAR revolutions per second
constexpr int kIters = 3;             // iterations of the update per interval
constexpr double kHx = 20.0, kHy = 15.0;  // room [-20, 20] x [-15, 15] m
constexpr double kPeriod = 20.0;          // base period T of the Lissajous curves [s]
constexpr int kDurationMs = 20000;        // one period per run
constexpr double kAx = 10.0, kAy = 8.0, kApsi = 1.0;
constexpr int kCurves[4][2] = {{1, 2}, {3, 2}, {3, 4}, {5, 4}};  // (n_x, n_y) of curves A-D
constexpr int kQualDtMs = 10;  // knot interval of every run [ms], as in the odometry
constexpr int kBiasCurve = 0;  // curve A for the bias

constexpr int kP = 0, kV = 2, kA = 4, kPsi = 6, kOm = 7;
const V8 kP0 = (V8() << 1e-6, 1e-6, 1e-4, 1e-4, 1e-2, 1e-2, 1e-6, 1e-4).finished();  // prior of the first knot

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

// first rows of the mixer matrices: WNOJ position [p, v, a], WNOA yaw [psi, omega]; a = (tau - t_{k-1}) / D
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

// closed forms against the definitions Psi = Q(tau) Phi(D-tau)^T Q(D)^-1, Lambda = Phi(tau) - Psi Phi(D) and the
// conditional covariance Q(tau) - Psi Phi(D-tau) Q(tau)
double SelfCheck() {
    double err = 0.0;
    const double D = 0.05;
    for (double a : {0.1, 0.37, 0.5, 0.81}) {
        const double tau = a * D, ab = a * (1 - a);
        const M8 Qt = Qnode(tau, 1.0, 1.0);
        const M8 Psi = Qt * Fnode(D - tau).transpose() * Qnode(D, 1.0, 1.0).inverse();
        const M8 Lam = Fnode(tau) - Psi * Fnode(D);
        const M8 C = Qt - Psi * Fnode(D - tau) * Qt;
        Vec3 lp, pp;
        Vec2 ly, py;
        BridgeWnoj(a, D, lp, pp);
        BridgeWnoa(a, D, ly, py);
        for (int i = 0; i < 2; ++i) {
            const int ix[3] = {kP + i, kV + i, kA + i};
            for (int m = 0; m < 3; ++m)
                err = std::max({err, std::abs(Lam(kP + i, ix[m]) - lp(m)), std::abs(Psi(kP + i, ix[m]) - pp(m))});
            err = std::max(err, std::abs(C(kP + i, kP + i) - std::pow(D * ab, 5) / 20) / std::pow(D, 5));
        }
        err = std::max({err, std::abs(Lam(kPsi, kPsi) - ly(0)), std::abs(Lam(kPsi, kOm) - ly(1)),
                        std::abs(Psi(kPsi, kPsi) - py(0)), std::abs(Psi(kPsi, kOm) - py(1)),
                        std::abs(C(kPsi, kPsi) - std::pow(D * ab, 3) / 3) / std::pow(D, 3)});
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
struct Lissajous {
    double wx, wy, psi0;
    V8 State(double t) const {
        V8 x;
        const double cx = std::cos(wx * t), sx = std::sin(wx * t), cy = std::cos(wy * t), sy = std::sin(wy * t);
        x(kP) = kAx * cx, x(kV) = -kAx * wx * sx, x(kA) = -kAx * wx * wx * cx;
        x(kP + 1) = kAy * sy, x(kV + 1) = kAy * wy * cy, x(kA + 1) = -kAy * wy * wy * sy;
        x(kPsi) = psi0 + kApsi * sx, x(kOm) = kApsi * wx * cx;
        return x;
    }
};
Lissajous Curve(int c) {
    return {2 * M_PI * kCurves[c][0] / kPeriod, 2 * M_PI * kCurves[c][1] / kPeriod, 0.3};
}
// prior PSDs of a curve, scaled by its peak jerk and peak angular acceleration
void Psd(int c, double scale, double& qp, double& qy) {
    const Lissajous m = Curve(c);
    const double jerk = std::max(kAx * std::pow(m.wx, 3), kAy * std::pow(m.wy, 3)), alpha = kApsi * m.wx * m.wx;
    qp = scale * FLAGS_cp * jerk * jerk, qy = scale * FLAGS_cy * alpha * alpha;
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

std::vector<Point> Simulate(const Lissajous& m, std::mt19937_64& rng) {
    std::normal_distribution<double> n01(0.0, 1.0);
    std::vector<Point> pts;
    const double rate = kRevHz * kPtsPerRev;
    const long total = std::lround(rate * kDurationMs * 1e-3);
    pts.reserve(total);
    for (long k = 1; k <= total; ++k) {
        const double t = k / rate;
        const double beta = 2.0 * M_PI * std::fmod(t * kRevHz, 1.0);
        const V8 x = m.State(t);
        const Vec2 ub(std::cos(beta), std::sin(beta));
        Point p;
        double rho;
        if (!Cast(x.segment<2>(kP), Rot(x(kPsi)) * ub, p.n, p.d, rho)) continue;
        p.t_ms = t * 1e3;
        p.ub = ub;
        p.pb = (rho + kRangeSigma * n01(rng)) * ub;
        pts.push_back(p);
    }
    return pts;
}

// ---------------------------------------------------------------- estimator
struct Pose {
    Vec3 mean;  // px, py, psi
    Mat3 cov;
};

// residual, its Jacobian w.r.t. the pose (px, py, psi) and its variance: the range noise projected on the normal
inline double Residual(const Point& p, const Vec3& pose, Eigen::RowVector3d& J, double& var) {
    const Mat2 R = Rot(pose(2));
    const double r = p.n.dot(R * p.pb + pose.head<2>()) + p.d;
    J << p.n.x(), p.n.y(), p.n.dot(dRot(pose(2)) * p.pb);
    const double c = p.n.dot(R * p.ub);
    var = kRangeSigma * kRangeSigma * std::max(c * c, 1e-2);
    return r;
}

// pose rows of [node_{k-1}; node_k] at a = (tau - t_{k-1}) / D
Eigen::Matrix<double, 3, 16> Mixer(double a, double D) {
    Vec3 lp, pp;
    Vec2 ly, py;
    BridgeWnoj(a, D, lp, pp);
    BridgeWnoa(a, D, ly, py);
    Eigen::Matrix<double, 3, 16> H = Eigen::Matrix<double, 3, 16>::Zero();
    for (int i = 0; i < 2; ++i) {
        const int ix[3] = {kP + i, kV + i, kA + i};
        for (int m = 0; m < 3; ++m) H(i, ix[m]) = lp(m), H(i, 8 + ix[m]) = pp(m);
    }
    H(2, kPsi) = ly(0), H(2, kOm) = ly(1), H(2, 8 + kPsi) = py(0), H(2, 8 + kOm) = py(1);
    return H;
}

// interpolated pose and its covariance (eq. interpcov) from two knots y = [node_{k-1}; node_k] with joint covariance P
Pose Interp(const V16& y, const M16& P, double a, double D, double qp, double qy) {
    const double ab = a * (1 - a);
    const Eigen::Matrix<double, 3, 16> H = Mixer(a, D);
    Pose p{H * y, H * P * H.transpose()};
    p.cov(0, 0) += qp * std::pow(D * ab, 5) / 20;
    p.cov(1, 1) += qp * std::pow(D * ab, 5) / 20;
    p.cov(2, 2) += qy * std::pow(D * ab, 3) / 3;
    return p;
}

class GpTwoKnot {
   public:
    GpTwoKnot(double D, double qp, double qy) : D_(D), qp_(qp), qy_(qy), F_(Fnode(D)), Q_(Qnode(D, qp, qy)) {}
    void Init(const V8& x0, const M8& P0) { Predict(x0, P0); }
    // iterated update in square-root form y = y_pred + S u, P = S S^T (the joint prior of two close knots is nearly
    // singular, so P is never inverted)
    void Update(const std::vector<const Point*>& pts, double t0_ms) {
        if (pts.empty()) return;
        std::vector<Eigen::Matrix<double, 3, 16>> rows(pts.size());
        for (size_t i = 0; i < pts.size(); ++i) rows[i] = Rows((pts[i]->t_ms - t0_ms) * 1e-3 / D_);
        const Eigen::SelfAdjointEigenSolver<M16> es(P_);
        const M16 S = es.eigenvectors() * es.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal();
        const V16 yp = y_;
        V16 u = V16::Zero();
        M16 A;
        for (int it = 0; it < kIters; ++it) {
            y_ = yp + S * u;
            A = M16::Identity();
            V16 b = -u;
            for (size_t i = 0; i < pts.size(); ++i) {
                Eigen::RowVector3d J;
                double var;
                const double r = Residual(*pts[i], rows[i] * y_, J, var);
                const double w = 1.0 / var;
                const Eigen::Matrix<double, 1, 16> Hs = J * rows[i] * S;
                A.noalias() += w * Hs.transpose() * Hs;
                b.noalias() -= w * r * Hs.transpose();
            }
            const V16 du = A.ldlt().solve(b);
            u += du;
            if (du.norm() < 1e-10) break;
        }
        y_ = yp + S * u;
        P_ = S * A.ldlt().solve(S.transpose());
        P_ = 0.5 * (P_ + P_.transpose());
    }
    Pose At(double tau) const { return Interp(y_, P_, tau / D_, D_, qp_, qy_); }  // tau in (0, D]
    V8 Knot() const { return y_.tail<8>(); }  // node_k after the update
    void Shift() { Predict(y_.tail<8>(), P_.bottomRightCorner<8, 8>()); }

   private:
    Eigen::Matrix<double, 3, 16> Rows(double a) const { return Mixer(a, D_); }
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

// Runs the estimator and evaluates the interpolated pose every millisecond, right after the update of its interval.
// out[j] is the pose at t = (j + 1) ms.
// knots (optional) receives node_0 and node_k after every update.
void Run(const Lissajous& m, const std::vector<Point>& pts, int dt_ms, double qp, double qy, std::vector<Pose>& out,
         std::vector<V8>* knots = nullptr) {
    out.assign(kDurationMs, Pose{});
    GpTwoKnot f(dt_ms * 1e-3, qp, qy);
    f.Init(m.State(0.0), M8(kP0.asDiagonal()));
    if (knots) knots->assign(1, m.State(0.0));
    size_t ip = 0;
    for (int t0 = 0; t0 < kDurationMs; t0 += dt_ms) {
        const int t1 = t0 + dt_ms;
        std::vector<const Point*> in;
        while (ip < pts.size() && pts[ip].t_ms <= t1) in.push_back(&pts[ip++]);
        f.Update(in, t0);
        if (knots) knots->push_back(f.Knot());
        for (int t = t0 + 1; t <= t1 && t <= kDurationMs; ++t) out[t - 1] = f.At((t - t0) * 1e-3);
        f.Shift();
    }
}

// ---------------------------------------------------------------- reference: batch smoother
// Same prior, knots, residuals and interpolation as GpTwoKnot, but all knots of a run are optimized jointly by
// Gauss-Newton from the initial prior, the WNOJ/WNOA factors and all point residuals. The normal equations are block
// tridiagonal and are solved by block elimination in variables scaled per derivative order (x = C z), which removes
// the powers of D from the conditioning; the marginal covariances follow from the same elimination.
class GpBatch {
    using AM8 = std::vector<M8, Eigen::aligned_allocator<M8>>;
    using AV8 = std::vector<V8, Eigen::aligned_allocator<V8>>;

   public:
    GpBatch(const std::vector<Point>& pts, int dt_ms, double qp, double qy)
        : pts_(pts), dt_ms_(dt_ms), D_(dt_ms * 1e-3), qp_(qp), qy_(qy), F_(Fnode(D_)) {
        Qi_ = Qnode(D_, qp, qy).inverse();
        c_ << 1, 1, 1 / D_, 1 / D_, 1 / (D_ * D_), 1 / (D_ * D_), 1, 1 / D_;
    }
    void Start(const V8& x0, const M8& P0) {  // knots = {node_0}, prior N(x0, P0)
        x_.assign(1, x0);
        iv_.clear();
        Lp_ = P0.inverse(), mp_ = x0;
    }
    // appends the next knot with initial value x; its interval holds the points [beg, end)
    void Add(const V8& x, size_t beg, size_t end) {
        x_.push_back(x);
        iv_.push_back({beg, end});
    }
    int Intervals() const { return int(iv_.size()); }

    // Gauss-Newton; the factorization of the last iteration gives the covariance
    int Solve(int max_iters, double tol) {
        const int n = int(x_.size());
        AM8 Dg, B;
        AV8 g;
        S_.resize(n), G_.resize(n - 1);
        int it = 0;
        while (it < max_iters) {
            Build(Dg, B, g);
            // forward elimination in the scaled variables
            AV8 h(n);
            for (int i = 0; i < n; ++i) {
                M8 Di = c_.asDiagonal() * Dg[i] * c_.asDiagonal();
                h[i] = c_.cwiseProduct(g[i]);
                if (i > 0) {
                    const M8 Bz = c_.asDiagonal() * B[i - 1] * c_.asDiagonal();
                    G_[i - 1] = S_[i - 1].solve(Bz);
                    Di -= Bz.transpose() * G_[i - 1];
                    h[i] -= G_[i - 1].transpose() * h[i - 1];
                }
                S_[i].compute(Di);
            }
            // back substitution
            AV8 z(n);
            double dz = 0.0;
            for (int i = n - 1; i >= 0; --i) {
                z[i] = -S_[i].solve(h[i]);
                if (i < n - 1) z[i] -= G_[i] * z[i + 1];
                x_[i] += c_.cwiseProduct(z[i]);
                dz += z[i].squaredNorm();
            }
            ++it;
            if (std::sqrt(dz) < tol) break;
        }
        return it;
    }
    // marginal covariances of the knots and of neighbouring knots from the last factorization
    void Covariance() {
        const int n = int(x_.size());
        sig_.resize(n), sigo_.resize(n - 1);
        M8 Sn = S_[n - 1].solve(M8::Identity());
        sig_[n - 1] = Sn;
        for (int i = n - 2; i >= 0; --i) {
            sigo_[i] = -G_[i] * sig_[i + 1];
            sig_[i] = S_[i].solve(M8::Identity()) + G_[i] * sig_[i + 1] * G_[i].transpose();
        }
    }
    // pose at a in (0, 1] of interval i (between knots i and i + 1), after Covariance()
    Pose At(int i, double a) const {
        V16 y;
        y << x_[i], x_[i + 1];
        M16 P;
        P.topLeftCorner<8, 8>() = sig_[i];
        P.topRightCorner<8, 8>() = sigo_[i];
        P.bottomLeftCorner<8, 8>() = sigo_[i].transpose();
        P.bottomRightCorner<8, 8>() = sig_[i + 1];
        const Eigen::Matrix<double, 16, 1> c = (Eigen::Matrix<double, 16, 1>() << c_, c_).finished();
        return Interp(y, c.asDiagonal() * P * c.asDiagonal(), a, D_, qp_, qy_);
    }

   private:
    struct Iv {
        size_t beg, end;
    };
    void AddMotion(const V8& xa, const V8& xb, M16& H, V16& g) const {
        const V8 e = xb - F_ * xa;
        const M8 FtW = F_.transpose() * Qi_;
        H.topLeftCorner<8, 8>() += FtW * F_;
        H.topRightCorner<8, 8>() -= FtW;
        H.bottomLeftCorner<8, 8>() -= FtW.transpose();
        H.bottomRightCorner<8, 8>() += Qi_;
        g.head<8>() -= FtW * e;
        g.tail<8>() += Qi_ * e;
    }
    // residuals of interval i, which starts at knot i
    void AddPoints(const Iv& iv, int i, const V8& xa, const V8& xb, M16& H, V16& g) const {
        V16 y;
        y << xa, xb;
        const double t0 = double(i) * dt_ms_;
        for (size_t j = iv.beg; j < iv.end; ++j) {
            const Eigen::Matrix<double, 3, 16> M = Mixer((pts_[j].t_ms - t0) * 1e-3 / D_, D_);
            Eigen::RowVector3d J;
            double var;
            const double r = Residual(pts_[j], M * y, J, var);
            const double w = 1.0 / var;
            const Eigen::Matrix<double, 1, 16> Hs = J * M;
            H.noalias() += w * Hs.transpose() * Hs;
            g.noalias() += w * r * Hs.transpose();
        }
    }
    void Build(AM8& Dg, AM8& B, AV8& g) const {
        const int n = int(x_.size());
        Dg.assign(n, M8::Zero()), B.assign(n - 1, M8::Zero()), g.assign(n, V8::Zero());
        Dg[0] += Lp_;
        g[0] += Lp_ * (x_[0] - mp_);
        for (int i = 0; i + 1 < n; ++i) {
            M16 H = M16::Zero();
            V16 gi = V16::Zero();
            AddMotion(x_[i], x_[i + 1], H, gi);
            AddPoints(iv_[i], i, x_[i], x_[i + 1], H, gi);
            Dg[i] += H.topLeftCorner<8, 8>();
            B[i] += H.topRightCorner<8, 8>();
            Dg[i + 1] += H.bottomRightCorner<8, 8>();
            g[i] += gi.head<8>();
            g[i + 1] += gi.tail<8>();
        }
    }

    const std::vector<Point>& pts_;
    int dt_ms_;
    double D_, qp_, qy_;
    M8 F_, Qi_;
    V8 c_;  // x = C z
    M8 Lp_;  // prior on the first knot, information form
    V8 mp_;
    AV8 x_;
    std::vector<Iv> iv_;
    std::vector<Eigen::LDLT<M8>, Eigen::aligned_allocator<Eigen::LDLT<M8>>> S_;
    AM8 G_;  // S_i^-1 B_i (scaled)
    AM8 sig_, sigo_;  // scaled marginal covariances
};

// Batch smoother: all knots and all points, Gauss-Newton from the knots of the recursive estimator until convergence.
int RunBatch(const Lissajous& m, const std::vector<Point>& pts, int dt_ms, double qp, double qy,
             const std::vector<V8>& init, std::vector<Pose>& out) {
    out.assign(kDurationMs, Pose{});
    GpBatch w(pts, dt_ms, qp, qy);
    w.Start(m.State(0.0), M8(kP0.asDiagonal()));
    size_t ip = 0;
    for (int t0 = 0, k = 1; t0 < kDurationMs; t0 += dt_ms, ++k) {
        const size_t beg = ip;
        while (ip < pts.size() && pts[ip].t_ms <= t0 + dt_ms) ++ip;
        w.Add(init[k], beg, ip);
    }
    const int iters = w.Solve(20, 1e-9);
    w.Covariance();
    for (int i = 0; i < w.Intervals(); ++i) {
        const int t0 = i * dt_ms;
        for (int t = t0 + 1; t <= t0 + dt_ms && t <= kDurationMs; ++t) out[t - 1] = w.At(i, double(t - t0) / dt_ms);
    }
    return iters;
}

Vec3 Error(const Lissajous& m, int j, const Pose& p) {
    const V8 x = m.State((j + 1) * 1e-3);
    Vec3 e = p.mean - Vec3(x(kP), x(kP + 1), x(kPsi));
    e(2) = Wrap(e(2));
    return e;
}

// Monte Carlo accumulators per evaluation time
struct Stats {
    std::vector<Vec3> sum_e, sum_e2;
    std::vector<double> sum_nees;
    int runs = 0;
    Stats() : sum_e(kDurationMs, Vec3::Zero()), sum_e2(kDurationMs, Vec3::Zero()), sum_nees(kDurationMs, 0.0) {}
    void Add(const Lissajous& m, const std::vector<Pose>& out) {
        for (int j = 0; j < kDurationMs; ++j) {
            const Vec3 e = Error(m, j, out[j]);
            sum_e[j] += e, sum_e2[j] += e.cwiseAbs2(), sum_nees[j] += e.dot(out[j].cov.ldlt().solve(e));
        }
        ++runs;
    }
    void Merge(const Stats& o) {
        for (int j = 0; j < kDurationMs; ++j)
            sum_e[j] += o.sum_e[j], sum_e2[j] += o.sum_e2[j], sum_nees[j] += o.sum_nees[j];
        runs += o.runs;
    }
    void Total(double& rp, double& ry, double& an) const {
        double a = 0, b = 0, c = 0;
        for (int j = 0; j < kDurationMs; ++j) a += sum_e2[j](0) + sum_e2[j](1), b += sum_e2[j](2), c += sum_nees[j];
        const double n = double(runs) * kDurationMs;
        rp = std::sqrt(a / n), ry = std::sqrt(b / n), an = c / (3.0 * n);
    }
};

Stats MonteCarlo(int curve, int dt_ms, int runs, double scale, int seed_base) {
    const Lissajous m = Curve(curve);
    double qp, qy;
    Psd(curve, scale, qp, qy);
    Stats total;
#pragma omp parallel num_threads(FLAGS_threads)
    {
        Stats local;
        std::vector<Pose> out;
#pragma omp for schedule(dynamic)
        for (int r = 0; r < runs; ++r) {
            std::mt19937_64 rng(seed_base + r);  // the same trials as the batch comparison
            const std::vector<Point> pts = Simulate(m, rng);
            Run(m, pts, dt_ms, qp, qy, out);
            local.Add(m, out);
        }
#pragma omp critical
        total.Merge(local);
    }
    return total;
}

// One Monte Carlo set shared by the recursive estimator (GRECO) and the batch smoother initialized with its knots.
struct CmpStats {
    Stats greco, batch;
    int batch_iters = 0;
};
CmpStats MonteCarloCmp(int curve, int dt_ms, int runs, int seed_base) {
    const Lissajous m = Curve(curve);
    double qp, qy;
    Psd(curve, 1.0, qp, qy);
    CmpStats total;
#pragma omp parallel num_threads(FLAGS_threads)
    {
        CmpStats local;
        std::vector<Pose> out;
        std::vector<V8> knots;
#pragma omp for schedule(dynamic)
        for (int r = 0; r < runs; ++r) {
            std::mt19937_64 rng(seed_base + r);
            const std::vector<Point> pts = Simulate(m, rng);
            Run(m, pts, dt_ms, qp, qy, out, &knots);
            local.greco.Add(m, out);
            local.batch_iters = std::max(local.batch_iters, RunBatch(m, pts, dt_ms, qp, qy, knots, out));
            local.batch.Add(m, out);
        }
#pragma omp critical
        {
            total.greco.Merge(local.greco), total.batch.Merge(local.batch);
            total.batch_iters = std::max(total.batch_iters, local.batch_iters);
        }
    }
    return total;
}

// four curves at the knot interval of the odometry
void Compare(const std::string& dir) {
    std::ofstream fs(dir + "cmp_summary.csv");
    fs << "curve,dt,method,runs,rmse_pos,rmse_psi,anees\n";
    auto row = [&](int c, int dt, const char* method, const Stats& s) {
        double rp, ry, an;
        s.Total(rp, ry, an);
        fs << char('A' + c) << ',' << dt << ',' << method << ',' << s.runs << ',' << rp << ',' << ry << ',' << an << '\n';
        std::printf("curve %c dt %3d ms %-6s: RMSE pos %.3f mm yaw %.4f mrad ANEES %.3f\n", 'A' + c, dt, method, rp * 1e3,
                    ry * 1e3, an);
        std::fflush(stdout);
    };
    for (int c = 0; c < 4; ++c) {
        const int dt = kQualDtMs;
        const CmpStats s = MonteCarloCmp(c, dt, FLAGS_runs, FLAGS_seed);
        row(c, dt, "greco", s.greco);
        row(c, dt, "batch", s.batch);
        std::printf("  batch Gauss-Newton iterations (max over runs): %d\n", s.batch_iters);
    }
}

}  // namespace

int main(int argc, char** argv) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    const std::string dir = FLAGS_out_dir + "/";
    std::printf("mixer and conditional covariance, closed form vs definition: max rel. diff %.2e\n", SelfCheck());
    for (int c = 0; c < 4; ++c) {
        double qp, qy;
        Psd(c, 1.0, qp, qy);
        std::printf("curve %c: Sigma_nu %.4g m^2/s^5, Sigma_gamma %.4g rad^2/s^3\n", 'A' + c, qp, qy);
    }

    if (FLAGS_compare) {
        Compare(dir);
        return 0;
    }
    if (FLAGS_sweep) {
        for (int c = 0; c < 4; ++c)
            for (int e = -2; e <= 2; ++e) {
                const double s = std::pow(10.0, 0.5 * e);
                double rp, ry, an;
                MonteCarlo(c, kQualDtMs, FLAGS_runs, s, FLAGS_seed).Total(rp, ry, an);
                std::printf("curve %c dt %3d ms scale %8.4f: RMSE pos %.2f mm yaw %.3f mrad ANEES %.2f\n", 'A' + c,
                            kQualDtMs, s, rp * 1e3, ry * 1e3, an);
            }
        return 0;
    }

    // 1. one run per curve at kQualDtMs: estimate and 1-sigma at every millisecond
    for (int c = 0; c < 4; ++c) {
        const Lissajous m = Curve(c);
        std::mt19937_64 rng(FLAGS_seed + 1000000 + c);
        const std::vector<Point> pts = Simulate(m, rng);
        std::vector<Pose> out;
        double qp, qy;
        Psd(c, 1.0, qp, qy);
        Run(m, pts, kQualDtMs, qp, qy, out);
        std::ofstream f(dir + "qual_" + char('A' + c) + ".csv");
        f << "t,gt_x,gt_y,gt_psi,x,y,psi,sx,sy,spsi\n";
        for (int j = 0; j < kDurationMs; ++j) {
            const V8 x = m.State((j + 1) * 1e-3);
            const Pose& p = out[j];
            f << (j + 1) * 1e-3 << ',' << x(kP) << ',' << x(kP + 1) << ',' << x(kPsi) << ',' << p.mean(0) << ','
              << p.mean(1) << ',' << x(kPsi) + Wrap(p.mean(2) - x(kPsi)) << ',' << std::sqrt(p.cov(0, 0)) << ','
              << std::sqrt(p.cov(1, 1)) << ',' << std::sqrt(p.cov(2, 2)) << '\n';
        }
    }

    // 2. Monte Carlo on every curve: RMSE and ANEES over time, the averaged error (bias) on curve A
    std::ofstream fb(dir + "mc_bias.csv"), fc(dir + "mc_curve.csv"), fs(dir + "mc_summary.csv");
    fb << "t,mean_x,mean_y,mean_psi,rmse_x,rmse_y,rmse_psi,anees\n";
    fc << "curve,t,rmse_pos,rmse_psi,anees\n";
    fs << "curve,dt,runs,rmse_pos,rmse_psi,anees\n";
    for (int c = 0; c < 4; ++c) {
        const Stats s = MonteCarlo(c, kQualDtMs, FLAGS_runs, 1.0, FLAGS_seed);
        for (int j = 0; j < kDurationMs; ++j)
            fc << char('A' + c) << ',' << (j + 1) * 1e-3 << ',' << std::sqrt((s.sum_e2[j](0) + s.sum_e2[j](1)) / s.runs)
               << ',' << std::sqrt(s.sum_e2[j](2) / s.runs) << ',' << s.sum_nees[j] / (3.0 * s.runs) << '\n';
        if (c == kBiasCurve)
            for (int j = 0; j < kDurationMs; ++j) {
                const Vec3 mu = s.sum_e[j] / s.runs, rm = (s.sum_e2[j] / s.runs).cwiseSqrt();
                fb << (j + 1) * 1e-3 << ',' << mu(0) << ',' << mu(1) << ',' << mu(2) << ',' << rm(0) << ',' << rm(1)
                   << ',' << rm(2) << ',' << s.sum_nees[j] / (3.0 * s.runs) << '\n';
            }
        double rp, ry, an;
        s.Total(rp, ry, an);
        fs << char('A' + c) << ',' << kQualDtMs << ',' << s.runs << ',' << rp << ',' << ry << ',' << an << '\n';
        std::printf("curve %c dt %3d ms, %d runs: RMSE pos %.2f mm yaw %.3f mrad ANEES %.3f\n", 'A' + c, kQualDtMs,
                    s.runs, rp * 1e3, ry * 1e3, an);
    }
    std::printf("CSV files written to %s\n", FLAGS_out_dir.c_str());
    return 0;
}
