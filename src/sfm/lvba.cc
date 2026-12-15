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

#include "sfm/lvba.h"

#include <ceres/ceres.h>
#include <glog/logging.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "sfm/image_io.h"
#include "sfm/lidar_ba.h"

namespace kuma_lio {
namespace sfm {

namespace {

constexpr int kMaxPatchSize = 9;

double Scalar(double x) { return x; }
template <typename T, int N>
double Scalar(const ceres::Jet<T, N>& x) {
    return x.a;
}

// fx, fy, cx, cy of the original image; at pyramid level l they are divided by 2^l, the pixel coordinates having their
// origin at the corner of the image (COLMAP's).
struct PinholeIntrinsics {
    double fx, fy, cx, cy;
    PinholeIntrinsics AtLevel(int level) const {
        const double s = std::ldexp(1.0, -level);
        return {fx * s, fy * s, cx * s, cy * s};
    }
};

PinholeIntrinsics GetPinhole(const CamModel& camera) {
    CHECK(!IsSpherical(camera.model_id()) && !IsFisheye(camera.model_id()))
        << "run_lvba supports only pinhole cameras, not " << camera.model_name();
    const CameraParamGroups groups = GetParamGroups(camera);
    const std::vector<double>& p = camera.params();
    for (const int i : groups.extra)
        CHECK_EQ(p[i], 0.0) << "run_lvba supports only pinhole cameras without distortion: " << camera.model_name()
                            << " has a nonzero distortion parameter";
    CHECK(!groups.focal.empty() && groups.principal_point.size() == 2) << camera.model_name();
    const double fx = p[groups.focal[0]], fy = p[groups.focal.size() > 1 ? groups.focal[1] : groups.focal[0]];
    return {fx, fy, p[groups.principal_point[0]], p[groups.principal_point[1]]};
}

// RGB, float, interleaved; pixel (x, y) is centered at (x + 0.5, y + 0.5).
struct LevelImage {
    int w = 0, h = 0;
    std::vector<float> rgb;
    const float* At(int x, int y) const { return rgb.data() + 3 * (static_cast<size_t>(y) * w + x); }
};

LevelImage ToFloat(const RgbImage& image) {
    LevelImage out;
    out.w = image.width;
    out.h = image.height;
    out.rgb.assign(image.data.begin(), image.data.end());
    return out;
}

// 2 x 2 mean
LevelImage Downsample(const LevelImage& in) {
    LevelImage out;
    out.w = in.w / 2;
    out.h = in.h / 2;
    out.rgb.resize(3 * static_cast<size_t>(out.w) * out.h);
    for (int y = 0; y < out.h; ++y)
        for (int x = 0; x < out.w; ++x)
            for (int c = 0; c < 3; ++c)
                out.rgb[3 * (static_cast<size_t>(y) * out.w + x) + c] =
                    0.25f * (in.At(2 * x, 2 * y)[c] + in.At(2 * x + 1, 2 * y)[c] + in.At(2 * x, 2 * y + 1)[c] +
                             in.At(2 * x + 1, 2 * y + 1)[c]);
    return out;
}

// Bilinear interpolation, false where the 2 x 2 pixels are not all inside.
template <typename T>
bool Bilinear(const LevelImage& image, const T& u, const T& v, T* rgb) {
    const double x = Scalar(u) - 0.5, y = Scalar(v) - 0.5;
    if (!(x >= 0.0 && y >= 0.0 && x < image.w - 1 && y < image.h - 1)) return false;
    const int ix = static_cast<int>(x), iy = static_cast<int>(y);
    const T dx = u - T(ix + 0.5), dy = v - T(iy + 0.5);
    const float *p00 = image.At(ix, iy), *p10 = image.At(ix + 1, iy), *p01 = image.At(ix, iy + 1),
                *p11 = image.At(ix + 1, iy + 1);
    for (int c = 0; c < 3; ++c)
        rgb[c] = (T(1) - dy) * ((T(1) - dx) * T(p00[c]) + dx * T(p10[c])) +
                 dy * ((T(1) - dx) * T(p01[c]) + dx * T(p11[c]));
    return true;
}

// Gray image blurred by a Gaussian of sigma [px], separable, the border replicated.
std::vector<float> GaussianBlur(const std::vector<float>& gray, int w, int h, double sigma) {
    const int radius = static_cast<int>(std::ceil(3.0 * sigma));
    std::vector<float> kernel(2 * radius + 1);
    float sum = 0.0f;
    for (int i = -radius; i <= radius; ++i) sum += kernel[i + radius] = std::exp(-0.5 * i * i / (sigma * sigma));
    for (float& k : kernel) k /= sum;
    std::vector<float> tmp(gray.size()), out(gray.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float s = 0.0f;
            for (int i = -radius; i <= radius; ++i)
                s += kernel[i + radius] * gray[static_cast<size_t>(y) * w + std::clamp(x + i, 0, w - 1)];
            tmp[static_cast<size_t>(y) * w + x] = s;
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float s = 0.0f;
            for (int i = -radius; i <= radius; ++i)
                s += kernel[i + radius] * tmp[static_cast<size_t>(std::clamp(y + i, 0, h - 1)) * w + x];
            out[static_cast<size_t>(y) * w + x] = s;
        }
    return out;
}

// |difference of Gaussians| of the gray image
std::vector<float> DogScore(const LevelImage& image, double sigma1, double sigma2) {
    std::vector<float> gray(static_cast<size_t>(image.w) * image.h);
    for (size_t i = 0; i < gray.size(); ++i)
        gray[i] = 0.299f * image.rgb[3 * i] + 0.587f * image.rgb[3 * i + 1] + 0.114f * image.rgb[3 * i + 2];
    const std::vector<float> g1 = GaussianBlur(gray, image.w, image.h, sigma1),
                             g2 = GaussianBlur(gray, image.w, image.h, sigma2);
    for (size_t i = 0; i < gray.size(); ++i) gray[i] = std::abs(g1[i] - g2[i]);
    return gray;
}

// The patch of a scene point (p, n) in its reference frame and, warped by the homography of the plane, Eq. (7), in a
// target frame.  Poses world_from_cam, quaternion (x, y, z, w).  False if a pixel is outside of an image or the plane
// is behind a camera.
template <typename T>
bool SamplePatches(const LevelImage& ref_image, const LevelImage& target_image, const PinholeIntrinsics& K,
                   int patch_size, const Vec3& p, const Vec3& n, const T* q_r, const T* t_r, const T* q_t,
                   const T* t_t, T* I_r, T* I_t) {
    using V3 = Eigen::Matrix<T, 3, 1>;
    const Eigen::Matrix<T, 3, 3> R_r = Eigen::Map<const Eigen::Quaternion<T>>(q_r).toRotationMatrix(),
                                 R_t = Eigen::Map<const Eigen::Quaternion<T>>(q_t).toRotationMatrix();
    const V3 tr = Eigen::Map<const V3>(t_r), tt = Eigen::Map<const V3>(t_t);
    const V3 P = p.cast<T>(), N = n.cast<T>();
    const V3 X_r = R_r.transpose() * (P - tr);  // Eq. (5)
    if (Scalar(X_r[2]) < 1e-6) return false;
    const T u_r = T(K.fx) * X_r[0] / X_r[2] + T(K.cx), v_r = T(K.fy) * X_r[1] / X_r[2] + T(K.cy);
    const T plane_distance = N.dot(P - tr);  // n^T (p - t_r)
    const int half = patch_size / 2;
    int k = 0;
    for (int dy = -half; dy <= half; ++dy)
        for (int dx = -half; dx <= half; ++dx, k += 3) {
            const T u = u_r + T(dx), v = v_r + T(dy);
            // H u = K R_t^T [n^T (p - t_r) E + (t_r - t_t) n^T] R_r K^-1 u, Eq. (6, 7)
            const V3 ray = R_r * V3((u - T(K.cx)) / T(K.fx), (v - T(K.cy)) / T(K.fy), T(1));
            const V3 X_t = R_t.transpose() * (plane_distance * ray + (tr - tt) * N.dot(ray));
            // the plane is in front of the reference camera along this ray, and in front of the target one
            const double depth_r = Scalar(plane_distance) / Scalar(N.dot(ray));
            const double depth_t = Scalar(X_t[2]) / Scalar(N.dot(ray));
            if (!(depth_r > 0.0) || !(depth_t > 1e-6)) return false;
            const T u_t = T(K.fx) * X_t[0] / X_t[2] + T(K.cx), v_t = T(K.fy) * X_t[1] / X_t[2] + T(K.cy);
            if (!Bilinear(ref_image, u, v, I_r + k) || !Bilinear(target_image, u_t, v_t, I_t + k)) return false;
        }
    return true;
}

// Eq. (8): || eps_t^-1 I_t - eps_r^-1 I_r ||^2 over the covariance (eps_r^-2 + eps_t^-2) E.
class PhotometricError {
   public:
    PhotometricError(const LevelImage* ref, const LevelImage* target, const PinholeIntrinsics& K, int patch_size,
                     const Vec3& p, const Vec3& n)
        : ref_(ref), target_(target), K_(K), patch_size_(patch_size), p_(p), n_(n) {}

    template <typename T>
    bool operator()(const T* q_r, const T* t_r, const T* q_t, const T* t_t, const T* e_r, const T* e_t,
                    T* residual) const {
        const int m = 3 * patch_size_ * patch_size_;
        T I_r[3 * kMaxPatchSize * kMaxPatchSize], I_t[3 * kMaxPatchSize * kMaxPatchSize];
        if (!SamplePatches(*ref_, *target_, K_, patch_size_, p_, n_, q_r, t_r, q_t, t_t, I_r, I_t)) {
            std::fill(residual, residual + m, T(0));  // out of view at these poses: no constraint
            return true;
        }
        using std::sqrt;
        const T scale = T(1) / sqrt(T(1) / (e_r[0] * e_r[0]) + T(1) / (e_t[0] * e_t[0]));
        for (int i = 0; i < m; ++i) residual[i] = scale * (I_t[i] / e_t[0] - I_r[i] / e_r[0]);
        return true;
    }

   private:
    const LevelImage* ref_;
    const LevelImage* target_;
    const PinholeIntrinsics K_;
    const int patch_size_;
    const Vec3 p_, n_;
};

double Ncc(const double* a, const double* b, int m) {
    double ma = 0.0, mb = 0.0;
    for (int i = 0; i < m; ++i) {
        ma += a[i];
        mb += b[i];
    }
    ma /= m;
    mb /= m;
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (int i = 0; i < m; ++i) {
        ab += (a[i] - ma) * (b[i] - mb);
        aa += (a[i] - ma) * (a[i] - ma);
        bb += (b[i] - mb) * (b[i] - mb);
    }
    return aa > 0.0 && bb > 0.0 ? ab / std::sqrt(aa * bb) : -1.0;
}

uint64_t VoxelKey(const Vec3& p, double size) {
    uint64_t key = 0;
    for (int a = 0; a < 3; ++a) {
        const int64_t cell = static_cast<int64_t>(std::floor(p[a] / size)) + (1 << 20);
        key = key << 21 | (static_cast<uint64_t>(cell) & 0x1FFFFF);
    }
    return key;
}

// The map points by cubes, so that a camera only goes through the cubes in its range.
struct Block {
    std::vector<uint32_t> ids;
    Vec3 center;
    double radius;
};

std::vector<Block> BuildBlocks(const std::vector<Vec3f>& points) {
    constexpr double kEdge = 4.0;  // [m]
    std::unordered_map<uint64_t, size_t> index;
    std::vector<Block> blocks;
    for (uint32_t i = 0; i < points.size(); ++i) {
        const auto [it, is_new] = index.try_emplace(VoxelKey(points[i].cast<double>(), kEdge), blocks.size());
        if (is_new) blocks.emplace_back();
        blocks[it->second].ids.push_back(i);
    }
#pragma omp parallel for schedule(dynamic, 16)
    for (size_t b = 0; b < blocks.size(); ++b) {
        Vec3f lo = points[blocks[b].ids[0]], hi = lo;
        for (const uint32_t i : blocks[b].ids) {
            lo = lo.cwiseMin(points[i]);
            hi = hi.cwiseMax(points[i]);
        }
        blocks[b].center = 0.5 * (lo + hi).cast<double>();
        blocks[b].radius = 0.5 * (hi - lo).cast<double>().norm() + 1e-3;
    }
    return blocks;
}

struct Pose {
    double q[4];  // world_from_cam, x y z w
    double t[3];
    double exposure;
    Mat3 R() const { return Eigen::Quaterniond(q[3], q[0], q[1], q[2]).toRotationMatrix(); }
    Vec3 T() const { return Vec3(t[0], t[1], t[2]); }
};

struct ScenePoint {
    uint32_t ref;
    Vec3 p, n;
    float score;  // |DoG|
    std::vector<uint32_t> targets;
};

class Lvba {
   public:
    Lvba(const LvbaOptions& options, const LidarMap& map, const CamModel& camera, std::vector<LvbaFrame>* frames)
        : options_(options), map_(map), K_(GetPinhole(camera)), frames_(*frames) {
        CHECK(options_.patch_size % 2 == 1 && options_.patch_size >= 3 && options_.patch_size <= kMaxPatchSize)
            << "the patch size must be odd, 3 to " << kMaxPatchSize;
        CHECK_GE(options_.num_levels, 1);
        CHECK_GE(options_.grid_cells, 1);
        poses_.resize(frames_.size());
        for (size_t i = 0; i < frames_.size(); ++i) {
            const Eigen::Quaterniond q = frames_[i].q_world_cam.normalized();
            poses_[i] = {{q.x(), q.y(), q.z(), q.w()},
                         {frames_[i].t_world_cam.x(), frames_[i].t_world_cam.y(), frames_[i].t_world_cam.z()},
                         frames_[i].exposure};
        }
        originals_.resize(frames_.size());
        std::atomic<bool> ok(true);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < frames_.size(); ++i) {
            if (!ReadImage(frames_[i].image_fname, &originals_[i])) {
                LOG(ERROR) << "cannot read " << frames_[i].image_fname;
                ok = false;
            } else if (originals_[i].width != static_cast<int>(camera.w()) ||
                       originals_[i].height != static_cast<int>(camera.h())) {
                LOG(ERROR) << frames_[i].image_fname << " is not " << camera.w() << "x" << camera.h();
                ok = false;
            }
        }
        CHECK(ok) << "the images cannot be used";
        blocks_ = BuildBlocks(map_.points());
        LOG(INFO) << frames_.size() << " frames, map of " << map_.points().size() << " points in " << blocks_.size()
                  << " blocks";
    }

    void Run() {
        for (int level = options_.num_levels - 1; level >= 0; --level) {
            const auto start = std::chrono::steady_clock::now();
            BuildLevel(level);
            const std::vector<ScenePoint> points = SelectScenePoints(level);
            Optimize(level, points);
            LOG(INFO) << "level " << level << " took "
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s";
        }
        for (size_t i = 0; i < frames_.size(); ++i) {
            const Pose& pose = poses_[i];
            frames_[i].q_world_cam = Eigen::Quaterniond(pose.q[3], pose.q[0], pose.q[1], pose.q[2]).normalized();
            frames_[i].t_world_cam = pose.T();
            frames_[i].exposure = pose.exposure;
        }
    }

   private:
    void BuildLevel(int level) {
        images_.assign(frames_.size(), LevelImage());
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < frames_.size(); ++i) {
            LevelImage image = ToFloat(originals_[i]);
            for (int l = 0; l < level; ++l) image = Downsample(image);
            images_[i] = std::move(image);
        }
    }

    // What frame f sees at this level: its local scene points (the best one per grid cell) and the visibility voxels
    // of the map points it sees.
    void ProcessFrame(int level, uint32_t f, std::vector<ScenePoint>* local, std::vector<uint64_t>* voxels) const {
        const LevelImage& image = images_[f];
        const int w = image.w, h = image.h;
        const PinholeIntrinsics K = K_.AtLevel(level);
        const Mat3 R = poses_[f].R();
        const Vec3 t = poses_[f].T();
        const Mat3 Rt = R.transpose();
        const std::vector<Vec3f>& points = map_.points();
        const std::vector<Vec3f>& normals = map_.normals();

        auto project = [&](uint32_t i, Vec3* X, double* u, double* v) {
            *X = Rt * (points[i].cast<double>() - t);
            const double range = X->norm();
            if (X->z() < 1e-3 || range < options_.min_range || range > options_.max_range) return false;
            *u = K.fx * X->x() / X->z() + K.cx;
            *v = K.fy * X->y() / X->z() + K.cy;
            return *u >= 0.0 && *v >= 0.0 && *u < w && *v < h;
        };
        auto for_each_block = [&](const auto& visit) {
            for (const Block& block : blocks_) {
                const Vec3 c = Rt * (block.center - t);
                if (c.norm() - block.radius > options_.max_range || c.z() + block.radius < 1e-3) continue;
                for (const uint32_t i : block.ids) visit(i);
            }
        };

        // the depth buffer, each point covering 3 x 3 pixels
        std::vector<float> depth(static_cast<size_t>(w) * h, std::numeric_limits<float>::max());
        for_each_block([&](uint32_t i) {
            Vec3 X;
            double u, v;
            if (!project(i, &X, &u, &v)) return;
            const int x = static_cast<int>(u), y = static_cast<int>(v);
            for (int yy = std::max(0, y - 1); yy <= std::min(h - 1, y + 1); ++yy)
                for (int xx = std::max(0, x - 1); xx <= std::min(w - 1, x + 1); ++xx) {
                    float& d = depth[static_cast<size_t>(yy) * w + xx];
                    d = std::min(d, static_cast<float>(X.z()));
                }
        });

        const std::vector<float> score = DogScore(image, options_.dog_sigma1, options_.dog_sigma2);
        const int cells = options_.grid_cells;
        const double cell_w = static_cast<double>(w) / cells, cell_h = static_cast<double>(h) / cells;
        std::vector<std::pair<float, uint32_t>> best(cells * cells, {-1.0f, 0});
        const double margin = options_.patch_size / 2 + 1.0;
        std::unordered_set<uint64_t> seen;
        for_each_block([&](uint32_t i) {
            Vec3 X;
            double u, v;
            if (!project(i, &X, &u, &v)) return;
            const int x = static_cast<int>(u), y = static_cast<int>(v);
            if (X.z() > depth[static_cast<size_t>(y) * w + x] * (1.0 + options_.depth_tolerance)) return;  // occluded
            if (i % 4 == 0) seen.insert(VoxelKey(points[i].cast<double>(), options_.visibility_voxel));
            const Vec3f& normal = normals[i];
            if (normal.squaredNorm() < 0.5f) return;  // not planar
            if (std::abs(normal.cast<double>().dot(R * X) / X.norm()) <= options_.alpha0) return;  // Eq. (2)
            if (u < margin || v < margin || u > w - margin || v > h - margin) return;
            const float s = score[static_cast<size_t>(y) * w + x];
            const int cell = std::min(cells - 1, static_cast<int>(v / cell_h)) * cells +
                             std::min(cells - 1, static_cast<int>(u / cell_w));
            if (s > best[cell].first || (s == best[cell].first && i < best[cell].second)) best[cell] = {s, i};
        });
        for (const auto& [s, i] : best)
            if (s >= options_.min_score)
                local->push_back({f, points[i].cast<double>(), normals[i].cast<double>().normalized(), s, {}});
        voxels->assign(seen.begin(), seen.end());
        std::sort(voxels->begin(), voxels->end());
    }

    // Eq. (3) for target frame t of a scene point.
    bool IsVisible(int level, const ScenePoint& point, uint32_t t) const {
        const Vec3 center = poses_[t].T();
        const Vec3 d = (point.p - center).normalized();
        if (std::abs(d.dot(poses_[t].R().col(2))) <= options_.alpha1) return false;
        if (std::abs(d.dot(point.n)) <= options_.alpha2) return false;
        const int m = 3 * options_.patch_size * options_.patch_size;
        double I_r[3 * kMaxPatchSize * kMaxPatchSize], I_t[3 * kMaxPatchSize * kMaxPatchSize];
        const Pose &r = poses_[point.ref], &tp = poses_[t];
        if (!SamplePatches(images_[point.ref], images_[t], K_.AtLevel(level), options_.patch_size, point.p, point.n,
                           r.q, r.t, tp.q, tp.t, I_r, I_t))
            return false;
        return Ncc(I_r, I_t, m) > options_.alpha3;
    }

    std::vector<ScenePoint> SelectScenePoints(int level) const {
        const uint32_t n = static_cast<uint32_t>(frames_.size());
        std::vector<std::vector<ScenePoint>> local(n);
        std::vector<std::vector<uint64_t>> voxels(n);
#pragma omp parallel for schedule(dynamic, 1)
        for (uint32_t f = 0; f < n; ++f) ProcessFrame(level, f, &local[f], &voxels[f]);

        // local visibility: the frames of the sliding window
        std::vector<ScenePoint> points;
        for (auto& l : local) std::move(l.begin(), l.end(), std::back_inserter(points));
        const size_t num_local = points.size();
#pragma omp parallel for schedule(dynamic, 64)
        for (size_t k = 0; k < num_local; ++k) {
            ScenePoint& point = points[k];
            const int lo = std::max(0, static_cast<int>(point.ref) - options_.window),
                      hi = std::min(static_cast<int>(n) - 1, static_cast<int>(point.ref) + options_.window);
            for (int t = lo; t <= hi; ++t)
                if (t != static_cast<int>(point.ref) && IsVisible(level, point, t)) point.targets.push_back(t);
        }

        // the global visibility map: voxel -> the frames that see it
        std::unordered_map<uint64_t, std::vector<uint32_t>> frames_of;
        for (uint32_t f = 0; f < n; ++f)
            for (const uint64_t key : voxels[f]) frames_of[key].push_back(f);
        // global scene points: of the local points of a voxel, the one with the largest projected area, Eq. (4)
        std::unordered_map<uint64_t, size_t> best_of;
        auto area = [&](const ScenePoint& point) {
            const Vec3 d = point.p - poses_[point.ref].T();
            return std::abs(point.n.dot(d)) / d.squaredNorm();
        };
        for (size_t k = 0; k < num_local; ++k) {
            const auto [it, is_new] = best_of.try_emplace(VoxelKey(points[k].p, options_.visibility_voxel), k);
            if (!is_new && area(points[k]) > area(points[it->second])) it->second = k;
        }
        std::vector<size_t> chosen;
        for (const auto& [key, k] : best_of) chosen.push_back(k);
        std::sort(chosen.begin(), chosen.end());
        std::vector<ScenePoint> global(chosen.size());
#pragma omp parallel for schedule(dynamic, 16)
        for (size_t g = 0; g < chosen.size(); ++g) {
            const ScenePoint& local_point = points[chosen[g]];
            global[g] = {local_point.ref, local_point.p, local_point.n, local_point.score, {}};
            const auto it = frames_of.find(VoxelKey(local_point.p, options_.visibility_voxel));
            if (it == frames_of.end()) continue;
            std::vector<uint32_t> visible;
            for (const uint32_t t : it->second)  // the window is covered by the local point already
                if (std::abs(static_cast<int>(t) - static_cast<int>(local_point.ref)) > options_.window &&
                    IsVisible(level, global[g], t))
                    visible.push_back(t);
            const size_t m = std::min<size_t>(visible.size(), options_.max_global_targets);
            for (size_t j = 0; j < m; ++j) global[g].targets.push_back(visible[j * visible.size() / m]);
        }
        size_t num_local_targets = 0, num_global_targets = 0, num_global = 0;
        for (size_t k = 0; k < num_local; ++k) num_local_targets += points[k].targets.size();
        for (ScenePoint& point : global) {
            if (point.targets.empty()) continue;
            num_global_targets += point.targets.size();
            ++num_global;
            points.push_back(std::move(point));
        }
        LOG(INFO) << "level " << level << " (" << images_[0].w << "x" << images_[0].h << "): " << num_local
                  << " local scene points with " << num_local_targets << " targets, " << num_global
                  << " global ones with " << num_global_targets << " targets, " << frames_of.size()
                  << " visibility voxels";
        return points;
    }

    void Optimize(int level, const std::vector<ScenePoint>& points) {
        ceres::Problem::Options problem_options;
        problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
        ceres::Problem problem(problem_options);
        const int m = 3 * options_.patch_size * options_.patch_size;
        ceres::HuberLoss loss(options_.huber * std::sqrt(static_cast<double>(m)));
        const PinholeIntrinsics K = K_.AtLevel(level);
        std::vector<bool> used(frames_.size(), false);
        size_t num_residuals = 0;
        for (const ScenePoint& point : points)
            for (const uint32_t t : point.targets) {
                Pose &r = poses_[point.ref], &tp = poses_[t];
                auto* cost = new ceres::AutoDiffCostFunction<PhotometricError, ceres::DYNAMIC, 4, 3, 4, 3, 1, 1>(
                    new PhotometricError(&images_[point.ref], &images_[t], K, options_.patch_size, point.p, point.n),
                    m);
                problem.AddResidualBlock(cost, &loss, r.q, r.t, tp.q, tp.t, &r.exposure, &tp.exposure);
                used[point.ref] = used[t] = true;
                ++num_residuals;
            }
        size_t num_used = 0;
        for (size_t i = 0; i < frames_.size(); ++i) {
            if (!used[i]) continue;
            // the exposure of the first frame is 1, of the first one in the problem if it is not there
            const bool is_first = num_used++ == 0;
            if (!options_.estimate_exposure || is_first) {
                problem.SetParameterBlockConstant(&poses_[i].exposure);
            } else {
                problem.SetParameterLowerBound(&poses_[i].exposure, 0, 1e-2);
            }
            problem.SetParameterization(poses_[i].q, new ceres::EigenQuaternionParameterization);
        }
        if (num_residuals == 0) {
            LOG(WARNING) << "level " << level << ": no scene point is seen by two frames, nothing to optimize";
            return;
        }
        ceres::Solver::Options solver;
        solver.minimizer_type = ceres::TRUST_REGION;
        solver.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
        solver.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
        solver.max_num_iterations = options_.max_num_iterations;
        solver.num_threads = omp_get_max_threads();
        solver.logging_type = ceres::SILENT;
        ceres::Solver::Summary summary;
        ceres::Solve(solver, &problem, &summary);
        LOG(INFO) << "level " << level << ": " << num_used << " / " << frames_.size() << " frames, " << num_residuals
                  << " patches, " << summary.iterations.size() - 1 << " iterations, cost " << summary.initial_cost
                  << " -> " << summary.final_cost << ", " << summary.total_time_in_seconds << " s, "
                  << (summary.IsSolutionUsable() ? "" : "not usable: ") << summary.message;
        for (Pose& pose : poses_) {
            const double norm = Eigen::Map<Eigen::Vector4d>(pose.q).norm();
            for (double& c : pose.q) c /= norm;
        }
    }

    const LvbaOptions options_;
    const LidarMap& map_;
    const PinholeIntrinsics K_;
    std::vector<LvbaFrame>& frames_;
    std::vector<Pose> poses_;
    std::vector<RgbImage> originals_;
    std::vector<LevelImage> images_;  // of the current level
    std::vector<Block> blocks_;
};

}  // namespace

void RunLvba(const LvbaOptions& options, const LidarMap& map, const CamModel& camera, std::vector<LvbaFrame>* frames) {
    CHECK_GE(frames->size(), 2u) << "LVBA needs at least two frames";
    Lvba(options, map, camera, frames).Run();
}

}  // namespace sfm
}  // namespace kuma_lio
