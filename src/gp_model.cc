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

#include "gp_model.h"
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

}  // namespace kuma_lio
