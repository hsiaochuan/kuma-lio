#pragma once
#include <array>
#include "eigen_type.h"
namespace kuma_lio {
namespace gp {

// Node state, 21: phi (attitude increment from the previous node / the anchor) | omega (body angular velocity) | p v a
// (world) | bg | ba
constexpr int NX = 21;
constexpr int NY = 2 * NX;  // the window state y_k = (node k-1, node k)
constexpr int kPhi = 0, kW = 3, kP = 6, kV = 9, kA = 12, kBg = 15, kBa = 18;
using Vec21 = Eigen::Matrix<double, NX, 1>;
using Mat21 = Eigen::Matrix<double, NX, NX>;
using Vec42 = Eigen::Matrix<double, NY, 1>;
using Mat42 = Eigen::Matrix<double, NY, NY>;
using Mat3x42 = Eigen::Matrix<double, 3, NY>;
using Row42 = Eigen::Matrix<double, 1, NY>;

Mat3 Skew(const Vec3& v);
Mat3 Exp(const Vec3& phi);
Mat3 Jr(const Vec3& phi);
Mat3 JrInv(const Vec3& phi);
// d(Jr(theta) u) / d theta, eq. (4)
Mat3 E(const Vec3& theta, const Vec3& u);
// d(Jr^-1(theta) w) / d theta, eq. (4)
Mat3 D(const Vec3& theta, const Vec3& w);

// The interpolation coefficients of Section 4 for one timestamp; they depend on alpha and Delta only.
struct Coeff {
    double alpha = 0.0;
    std::array<double, 3> lp, pp;      // position:      lambda^p_j, psi^p_j
    std::array<double, 3> lpdd, ppdd;  // acceleration:  second derivatives
    double lr2, pr1, pr2;              // attitude:      lambda^r_2, psi^r_1, psi^r_2
    double lr2d, pr1d, pr2d;           // attitude rate: first derivatives
    Coeff() = default;
    Coeff(double alpha, double delta);
};

// The interpolated in-window state at one timestamp and, on request, its sensitivity matrices (Section 6.1).
struct Interp {
    Mat3 R;     // body -> world
    Vec3 p, a;  // world position, acceleration
    Vec3 theta, theta_dot;
    Vec3 omega;  // body angular velocity
    Vec3 bg, ba;
    // sensitivities w.r.t. the 42-dim additive increment
    Mat3x42 S, K, Kd, P, Pdd;
};

}  // namespace gp

}  // namespace kuma_lio
