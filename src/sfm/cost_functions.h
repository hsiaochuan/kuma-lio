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

#include <ceres/ceres.h>

#include <cmath>
#include <limits>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "cameras/camera_base.h"

namespace kuma_lio {
namespace sfm {

// The projections of cameras/*.h that the bundle adjustment supports, as templates for the automatic differentiation:
// ImgFromCam is of a point with z > 0, or of any point if kIsSpherical; the parameters are in COLMAP's order.
namespace projection {

template <typename T>
using V2 = Eigen::Matrix<T, 2, 1>;
template <typename T>
using V3 = Eigen::Matrix<T, 3, 1>;

// fx, fy, cx, cy at p[0..3]
template <typename T>
V2<T> ToPixel(const T* p, const T& u, const T& v) {
    return V2<T>(p[0] * u + p[2], p[1] * v + p[3]);
}
// f, cx, cy at p[0..2]
template <typename T>
V2<T> ToPixelOneFocal(const T* p, const T& u, const T& v) {
    return V2<T>(p[0] * u + p[1], p[0] * v + p[2]);
}

struct SimplePinhole {
    static constexpr int kNumParams = 3;
    static constexpr bool kIsSpherical = false;
    template <typename T>
    static V2<T> ImgFromCam(const T* p, const V3<T>& X) {
        return ToPixelOneFocal<T>(p, X[0] / X[2], X[1] / X[2]);
    }
};

struct Pinhole {
    static constexpr int kNumParams = 4;
    static constexpr bool kIsSpherical = false;
    template <typename T>
    static V2<T> ImgFromCam(const T* p, const V3<T>& X) {
        return ToPixel<T>(p, X[0] / X[2], X[1] / X[2]);
    }
};

struct SimpleRadial {
    static constexpr int kNumParams = 4;
    static constexpr bool kIsSpherical = false;
    template <typename T>
    static V2<T> ImgFromCam(const T* p, const V3<T>& X) {
        const T u = X[0] / X[2], v = X[1] / X[2];
        const T scale = T(1) + p[3] * (u * u + v * v);
        return ToPixelOneFocal<T>(p, u * scale, v * scale);
    }
};

struct Radial {
    static constexpr int kNumParams = 5;
    static constexpr bool kIsSpherical = false;
    template <typename T>
    static V2<T> ImgFromCam(const T* p, const V3<T>& X) {
        const T u = X[0] / X[2], v = X[1] / X[2];
        const T r2 = u * u + v * v;
        const T scale = T(1) + r2 * (p[3] + p[4] * r2);
        return ToPixelOneFocal<T>(p, u * scale, v * scale);
    }
};

struct OpenCV {
    static constexpr int kNumParams = 8;
    static constexpr bool kIsSpherical = false;
    template <typename T>
    static V2<T> ImgFromCam(const T* p, const V3<T>& X) {
        const T u = X[0] / X[2], v = X[1] / X[2];
        const T r2 = u * u + v * v, uv = u * v;
        const T radial = T(1) + r2 * (p[4] + p[5] * r2);
        return ToPixel<T>(p, u * radial + T(2) * p[6] * uv + p[7] * (r2 + T(2) * u * u),
                          v * radial + T(2) * p[7] * uv + p[6] * (r2 + T(2) * v * v));
    }
};

struct FullOpenCV {
    static constexpr int kNumParams = 12;
    static constexpr bool kIsSpherical = false;
    template <typename T>
    static V2<T> ImgFromCam(const T* p, const V3<T>& X) {
        const T u = X[0] / X[2], v = X[1] / X[2];
        const T r2 = u * u + v * v, uv = u * v;
        const T radial = (T(1) + r2 * (p[4] + r2 * (p[5] + r2 * p[8]))) /
                         (T(1) + r2 * (p[9] + r2 * (p[10] + r2 * p[11])));
        return ToPixel<T>(p, u * radial + T(2) * p[6] * uv + p[7] * (r2 + T(2) * u * u),
                          v * radial + T(2) * p[7] * uv + p[6] * (r2 + T(2) * v * v));
    }
};

struct OpenCVFisheye {
    static constexpr int kNumParams = 8;
    static constexpr bool kIsSpherical = false;
    template <typename T>
    static V2<T> ImgFromCam(const T* p, const V3<T>& X) {
        using std::atan2;
        using std::sqrt;
        const T r2_cam = X[0] * X[0] + X[1] * X[1];
        T scale;  // theta_d / |(X, Y)|
        if (r2_cam > T(std::numeric_limits<double>::epsilon())) {
            const T r = sqrt(r2_cam);
            const T theta = atan2(r, X[2]);
            const T t2 = theta * theta;
            scale = theta * (T(1) + t2 * (p[4] + t2 * (p[5] + t2 * (p[6] + t2 * p[7])))) / r;
        } else {
            scale = T(1) / X[2];  // on the optical axis, where sqrt has no derivative
        }
        return ToPixel<T>(p, X[0] * scale, X[1] * scale);
    }
};

// w, h: the size of the image
struct Equirectangular {
    static constexpr int kNumParams = 2;
    static constexpr bool kIsSpherical = true;
    template <typename T>
    static V2<T> ImgFromCam(const T* p, const V3<T>& X) {
        using std::atan2;
        using std::sqrt;
        const T theta = atan2(X[0], X[2]);
        const T phi = atan2(-X[1], sqrt(X[0] * X[0] + X[2] * X[2]));
        return V2<T>((theta / T(2.0 * M_PI) + T(0.5)) * p[0], (T(0.5) - phi / T(M_PI)) * p[1]);
    }
};

}  // namespace projection

// [px] Reprojection error, parameters: cam_from_world rotation (x, y, z, w) and translation, point, camera.
template <typename Projection>
class ReprojectionError {
   public:
    explicit ReprojectionError(const Vec2& xy) : xy_(xy) {}
    static ceres::CostFunction* Create(const Vec2& xy) {
        return new ceres::AutoDiffCostFunction<ReprojectionError, 2, 4, 3, 3, Projection::kNumParams>(
            new ReprojectionError(xy));
    }

    template <typename T>
    bool operator()(const T* q, const T* t, const T* point, const T* camera, T* residual) const {
        using V3 = Eigen::Matrix<T, 3, 1>;
        const V3 X = Eigen::Map<const Eigen::Quaternion<T>>(q) * Eigen::Map<const V3>(point) + Eigen::Map<const V3>(t);
        const T depth = Projection::kIsSpherical ? T(X[0] * X[0] + X[2] * X[2]) : X[2];
        if (depth < T(std::numeric_limits<double>::epsilon())) {  // behind the camera, or at a pole: no constraint
            residual[0] = residual[1] = T(0);
            return true;
        }
        const Eigen::Matrix<T, 2, 1> uv = Projection::template ImgFromCam<T>(camera, X);
        residual[0] = uv[0] - T(xy_[0]);
        residual[1] = uv[1] - T(xy_[1]);
        if constexpr (Projection::kIsSpherical) {  // the left and the right border of the image are the same direction
            using std::floor;
            residual[0] -= camera[0] * floor(residual[0] / camera[0] + T(0.5));
        }
        return true;
    }

   private:
    const Vec2 xy_;
};

// nullptr if the bundle adjustment does not support the camera model.
inline ceres::CostFunction* CreateReprojectionError(CameraModelId model, const Vec2& xy) {
    switch (model) {
        case CameraModelId::kSimplePinhole: return ReprojectionError<projection::SimplePinhole>::Create(xy);
        case CameraModelId::kPinhole: return ReprojectionError<projection::Pinhole>::Create(xy);
        case CameraModelId::kSimpleRadial: return ReprojectionError<projection::SimpleRadial>::Create(xy);
        case CameraModelId::kRadial: return ReprojectionError<projection::Radial>::Create(xy);
        case CameraModelId::kOpenCV: return ReprojectionError<projection::OpenCV>::Create(xy);
        case CameraModelId::kFullOpenCV: return ReprojectionError<projection::FullOpenCV>::Create(xy);
        case CameraModelId::kOpenCVFisheye: return ReprojectionError<projection::OpenCVFisheye>::Create(xy);
        case CameraModelId::kEquirectangular: return ReprojectionError<projection::Equirectangular>::Create(xy);
        default: return nullptr;
    }
}

// Distance of the point to a fixed plane, over sigma.
class PointToPlaneError {
   public:
    PointToPlaneError(const Vec3& plane_point, const Vec3& plane_normal, double sigma)
        : n_(plane_normal / sigma), d_(-n_.dot(plane_point)) {}
    static ceres::CostFunction* Create(const Vec3& plane_point, const Vec3& plane_normal, double sigma) {
        return new ceres::AutoDiffCostFunction<PointToPlaneError, 1, 3>(
            new PointToPlaneError(plane_point, plane_normal, sigma));
    }
    template <typename T>
    bool operator()(const T* point, T* residual) const {
        residual[0] = T(n_[0]) * point[0] + T(n_[1]) * point[1] + T(n_[2]) * point[2] + T(d_);
        return true;
    }

   private:
    const Vec3 n_;
    const double d_;
};

}  // namespace sfm
}  // namespace kuma_lio
