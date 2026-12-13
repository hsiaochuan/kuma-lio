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

#include "sfm/lidar_colorizer.h"

#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <mutex>

#include "sfm/image_io.h"

namespace kuma_lio {
namespace sfm {

namespace {

// The color of a point in one view.  There is one per (point, kept view), so it is packed.
#pragma pack(push, 1)
struct Sample {
    float score;
    uint16_t view;
    uint8_t rgb[3];
};
#pragma pack(pop)
static_assert(sizeof(Sample) == 9, "Sample must stay packed");

double Luma(const Sample& s) { return 0.299 * s.rgb[0] + 0.587 * s.rgb[1] + 0.114 * s.rgb[2]; }

// At most max_per_point samples of every point, those with the highest score.
class PointSamples {
   public:
    PointSamples(size_t num_points, size_t max_per_point)
        : max_per_point_(max_per_point), slots_(num_points * max_per_point), count_(num_points, 0), locks_(kNumLocks) {}

    size_t NumPoints() const { return count_.size(); }
    size_t Count(size_t i) const { return count_[i]; }
    const Sample* begin(size_t i) const { return slots_.data() + i * max_per_point_; }
    const Sample* end(size_t i) const { return begin(i) + count_[i]; }

    void Insert(size_t i, const Sample& sample) {
        std::lock_guard<std::mutex> lock(locks_[i % kNumLocks]);
        Sample* slots = slots_.data() + i * max_per_point_;
        if (count_[i] < max_per_point_) {
            slots[count_[i]++] = sample;
            return;
        }
        // ties go to the first view, so that the result does not depend on the order of the threads
        auto worse = [](const Sample& a, const Sample& b) {
            return a.score < b.score || (a.score == b.score && a.view > b.view);
        };
        Sample* worst = std::min_element(slots, slots + max_per_point_, worse);
        if (worse(*worst, sample)) *worst = sample;
    }
    // By view: the insertion order is the one of the threads.
    void Sort() {
#pragma omp parallel for schedule(dynamic, 4096)
        for (size_t i = 0; i < count_.size(); ++i) {
            Sample* slots = slots_.data() + i * max_per_point_;
            std::sort(slots, slots + count_[i], [](const Sample& a, const Sample& b) { return a.view < b.view; });
        }
    }

   private:
    static constexpr size_t kNumLocks = 1 << 16;
    size_t max_per_point_;
    std::vector<Sample> slots_;
    std::vector<uint8_t> count_;
    std::vector<std::mutex> locks_;
};

// The points by cubes of kBlockEdge, so that a view only goes through the cubes it may see.
struct Block {
    size_t begin, end;  // in the point ids returned with the blocks
    Vec3 center;
    double radius;
};

std::vector<Block> BuildBlocks(const std::vector<Vec3f>& points, std::vector<uint32_t>* ids) {
    constexpr float kBlockEdge = 4.0f;  // [m]
    std::vector<std::pair<uint64_t, uint32_t>> order(points.size());
#pragma omp parallel for
    for (size_t i = 0; i < points.size(); ++i) {
        uint64_t key = 0;
        for (int a = 0; a < 3; ++a)
            key = key << 21 |
                  (static_cast<uint64_t>(static_cast<int64_t>(std::floor(points[i][a] / kBlockEdge)) + (1 << 20)) &
                   0x1FFFFF);
        order[i] = {key, static_cast<uint32_t>(i)};
    }
    std::sort(order.begin(), order.end());

    std::vector<Block> blocks;
    ids->resize(order.size());
    for (size_t s = 0; s < order.size(); ++s) {
        (*ids)[s] = order[s].second;
        if (s == 0 || order[s].first != order[s - 1].first) blocks.push_back({s, s, Vec3::Zero(), 0.0});
        blocks.back().end = s + 1;
    }
    for (Block& block : blocks) {
        Vec3f lo = points[(*ids)[block.begin]], hi = lo;
        for (size_t s = block.begin; s < block.end; ++s) {
            lo = lo.cwiseMin(points[(*ids)[s]]);
            hi = hi.cwiseMax(points[(*ids)[s]]);
        }
        block.center = 0.5 * (lo + hi).cast<double>();
        block.radius = 0.5 * (hi - lo).cast<double>().norm() + 1e-3;
    }
    return blocks;
}

// Largest (x^2 + y^2) / z^2 that the image sees, at its corners.  Beyond it the distortion polynomial may fold a point
// that is out of view back into the image.  Infinity if a corner has no ray.
double MaxSquaredRadius(const CamModel& camera) {
    double max_r2 = 0.0;
    for (const double u : {0.0, static_cast<double>(camera.w())})
        for (const double v : {0.0, static_cast<double>(camera.h())}) {
            Vec2 xy;
            if (!camera.CamFromImg(Vec2(u, v), &xy) || !xy.allFinite()) return std::numeric_limits<double>::infinity();
            max_r2 = std::max(max_r2, xy.squaredNorm());
        }
    return 1.02 * max_r2;
}

// luminance of a point in view v = gain[v] * albedo[point] + bias[v]
struct Exposure {
    std::vector<double> gain, bias;  // per view
    double Compensate(const Sample& s) const { return (Luma(s) - bias[s.view]) / gain[s.view]; }
};

// Alternating least squares between the albedo of the points and the exposure of the views.
Exposure FitExposure(const PointSamples& samples, size_t num_views) {
    constexpr int kNumIterations = 8;
    constexpr size_t kMinNumSamples = 32;  // of a view, fewer leave its exposure alone
    constexpr size_t kChunk = 1 << 18;     // points summed together: the rounding does not depend on the threads

    const size_t num_points = samples.NumPoints();
    Exposure exposure;
    exposure.gain.assign(num_views, 1.0);
    exposure.bias.assign(num_views, 0.0);
    struct Sums {
        double x = 0, y = 0, xx = 0, xy = 0;
        size_t n = 0;
    };
    const size_t num_chunks = (num_points + kChunk - 1) / kChunk;
    for (int iteration = 0; iteration < kNumIterations; ++iteration) {
        std::vector<std::vector<Sums>> chunks(num_chunks);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t c = 0; c < num_chunks; ++c) {
            chunks[c].resize(num_views);
            for (size_t i = c * kChunk; i < std::min(num_points, (c + 1) * kChunk); ++i) {
                const size_t n = samples.Count(i);
                if (n < 2) continue;  // nothing to compare with
                double albedo = 0.0;
                for (const Sample* s = samples.begin(i); s != samples.end(i); ++s) albedo += exposure.Compensate(*s);
                albedo /= static_cast<double>(n);
                for (const Sample* s = samples.begin(i); s != samples.end(i); ++s) {
                    const double luma = Luma(*s);
                    Sums& sums = chunks[c][s->view];
                    sums.x += albedo;
                    sums.y += luma;
                    sums.xx += albedo * albedo;
                    sums.xy += albedo * luma;
                    ++sums.n;
                }
            }
        }
        for (size_t v = 0; v < num_views; ++v) {
            Sums s;
            for (const std::vector<Sums>& chunk : chunks) {
                s.x += chunk[v].x;
                s.y += chunk[v].y;
                s.xx += chunk[v].xx;
                s.xy += chunk[v].xy;
                s.n += chunk[v].n;
            }
            if (s.n < kMinNumSamples) continue;
            const double n = static_cast<double>(s.n);
            const double determinant = n * s.xx - s.x * s.x;
            if (std::abs(determinant) < 1e-9) continue;
            const double gain = (n * s.xy - s.x * s.y) / determinant;
            if (!(gain > 0.2 && gain < 5.0)) continue;  // degenerate
            exposure.gain[v] = gain;
            exposure.bias[v] = (s.y - gain * s.x) / n;
        }
    }
    return exposure;
}

class Colorizer {
   public:
    Colorizer(const ColorizerOptions& options, const LidarMap& map, const CamModel& camera,
              const std::vector<ColorView>& views)
        : options_(options),
          points_(map.points()),
          normals_(map.normals()),
          camera_(camera),
          views_(views),
          max_r2_(MaxSquaredRadius(camera)),
          width_(static_cast<int>(camera.w())),
          height_(static_cast<int>(camera.h())),
          samples_(points_.size(), options.max_samples_per_point) {
        if (options_.mask_fname.empty()) return;
        CHECK(ReadImage(options_.mask_fname, &mask_)) << "cannot read the mask " << options_.mask_fname;
        CHECK(mask_.width == width_ && mask_.height == height_)
            << "the mask is " << mask_.width << "x" << mask_.height << ", the camera " << width_ << "x" << height_;
    }

    std::vector<ColoredPoint> Run() {
        std::vector<uint32_t> ids;
        const std::vector<Block> blocks = BuildBlocks(points_, &ids);
        std::atomic<size_t> num_used(0), num_done(0);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t v = 0; v < views_.size(); ++v) {
            num_used += SampleView(v, blocks, ids);
            const size_t done = ++num_done;
            if (done % 20 == 0 || done == views_.size())
                LOG(INFO) << "projected the map into " << done << " / " << views_.size() << " images";
        }
        LOG(INFO) << "used " << num_used << " / " << views_.size() << " images";
        if (num_used == 0) return {};
        samples_.Sort();
        return ChooseColors();
    }

   private:
    struct Projection {
        uint32_t point;
        float u, v, depth, range;
    };

    bool Project(const Vec3& X, Vec2* uv) const {
        if (X.z() <= 1e-6 || X.head<2>().squaredNorm() > max_r2_ * X.z() * X.z()) return false;
        // pixel centers are at + 0.5: this keeps the 2x2 pixels of the interpolation inside
        return camera_.ImgFromCam(X, uv) && uv->x() >= 0.5 && uv->y() >= 0.5 && uv->x() < width_ - 0.5 &&
               uv->y() < height_ - 0.5;
    }

    // One of the pixels of the interpolation at (u, v) is masked.
    bool IsMasked(float u, float v) const {
        const int x0 = static_cast<int>(std::floor(u - 0.5f)), y0 = static_cast<int>(std::floor(v - 0.5f));
        for (int y = y0; y <= y0 + 1; ++y)
            for (int x = x0; x <= x0 + 1; ++x) {
                const size_t pixel = static_cast<size_t>(std::clamp(y, 0, height_ - 1)) * width_ +
                                     static_cast<size_t>(std::clamp(x, 0, width_ - 1));
                if (mask_.data[3 * pixel] < 128) return true;
            }
        return false;
    }

    // Damps the views where the point is near the image border, where distortion and vignetting are the largest.
    double BorderWeight(double u, double v) const {
        const double bu = std::min(u, width_ - u) / (0.5 * width_), bv = std::min(v, height_ - v) / (0.5 * height_);
        return 0.05 + 0.95 * std::clamp(std::min(bu, bv) / std::max(1e-6, options_.border_margin), 0.0, 1.0);
    }

    // Calls f(projection) for every point in range that projects into the image of the view.
    template <typename F>
    void ForEachProjection(const ColorView& view, const std::vector<Block>& blocks, const std::vector<uint32_t>& ids,
                           const F& f) const {
        for (const Block& block : blocks) {
            const Vec3 center = view.cam_from_world * block.center;
            const double distance = center.norm();
            if (distance - block.radius > options_.max_range || distance + block.radius < options_.min_range ||
                center.z() + block.radius <= 1e-6)
                continue;
            for (size_t s = block.begin; s < block.end; ++s) {
                const Vec3 X = view.cam_from_world * points_[ids[s]].cast<double>();
                const double range = X.norm();
                Vec2 uv;
                if (range < options_.min_range || range > options_.max_range || !Project(X, &uv)) continue;
                f(Projection{ids[s], static_cast<float>(uv.x()), static_cast<float>(uv.y()),
                             static_cast<float>(X.z()), static_cast<float>(range)});
            }
        }
    }

    // Adds a sample to every point the view sees; false if its image cannot be used.
    bool SampleView(size_t view_index, const std::vector<Block>& blocks, const std::vector<uint32_t>& ids) {
        const ColorView& view = views_[view_index];
        RgbImage image;
        if (!ReadImage(view.image_fname, &image)) {
            LOG(WARNING) << "cannot read the image, skipped: " << view.image_fname;
            return false;
        }
        if (image.width != width_ || image.height != height_) {
            LOG(WARNING) << view.image_fname << " is " << image.width << "x" << image.height << " but the camera is "
                         << width_ << "x" << height_ << ", skipped";
            return false;
        }

        // The points are projected twice, for the depth image and then for the colors: a view may see most of the map,
        // and the projections kept by all the threads would take more memory than the map.
        const int radius = options_.splat_radius;
        std::vector<float> depth_image(static_cast<size_t>(width_) * height_, std::numeric_limits<float>::max());
        ForEachProjection(view, blocks, ids, [&](const Projection& p) {
            const int x = static_cast<int>(p.u), y = static_cast<int>(p.v);
            for (int yy = std::max(0, y - radius); yy <= std::min(height_ - 1, y + radius); ++yy)
                for (int xx = std::max(0, x - radius); xx <= std::min(width_ - 1, x + radius); ++xx) {
                    float& nearest = depth_image[static_cast<size_t>(yy) * width_ + xx];
                    nearest = std::min(nearest, p.depth);
                }
        });

        const Vec3 camera_center = view.cam_from_world.inverse().translation();
        const double min_cos_incidence = std::cos(options_.max_incidence_angle * M_PI / 180.0);
        ForEachProjection(view, blocks, ids, [&](const Projection& p) {
            const size_t pixel = static_cast<size_t>(p.v) * width_ + static_cast<size_t>(p.u);
            if (p.depth > depth_image[pixel] + options_.depth_tolerance) return;  // occluded
            double cos_incidence = 1.0;
            const Vec3f& normal = normals_[p.point];
            if (normal.squaredNorm() > 0.5f) {
                const Vec3 direction = (camera_center - points_[p.point].cast<double>()).normalized();
                cos_incidence = std::abs(normal.cast<double>().dot(direction));
                if (cos_incidence < min_cos_incidence) return;
            }
            if (!mask_.data.empty() && IsMasked(p.u, p.v)) return;
            Vec3f rgb;
            if (!InterpolateBilinear(image, p.u - 0.5, p.v - 0.5, &rgb)) return;
            Sample sample;
            sample.score = static_cast<float>(cos_incidence / (double(p.range) * p.range) * BorderWeight(p.u, p.v));
            sample.view = static_cast<uint16_t>(view_index);
            for (int c = 0; c < 3; ++c)
                sample.rgb[c] = static_cast<uint8_t>(std::lround(std::clamp(rgb[c], 0.f, 255.f)));
            samples_.Insert(p.point, sample);
        });
        return true;
    }

    std::vector<ColoredPoint> ChooseColors() const {
        const Exposure exposure = FitExposure(samples_, views_.size());
        std::vector<const Sample*> chosen(points_.size(), nullptr);
        size_t num_colored = 0;
#pragma omp parallel for schedule(dynamic, 4096) reduction(+ : num_colored)
        for (size_t i = 0; i < points_.size(); ++i) {
            const size_t n = samples_.Count(i);
            if (n == 0) continue;
            ++num_colored;
            const bool vote = options_.consensus_tolerance > 0 && n >= 3;
            double median = 0.0;
            if (vote) {
                std::vector<double> lumas;
                for (const Sample* s = samples_.begin(i); s != samples_.end(i); ++s)
                    lumas.push_back(exposure.Compensate(*s));
                std::nth_element(lumas.begin(), lumas.begin() + n / 2, lumas.end());
                median = lumas[n / 2];
            }
            // the highest score among the views that agree; the median view is one of them
            for (const Sample* s = samples_.begin(i); s != samples_.end(i); ++s) {
                if (vote && std::abs(exposure.Compensate(*s) - median) > options_.consensus_tolerance) continue;
                if (chosen[i] == nullptr || s->score > chosen[i]->score) chosen[i] = s;
            }
        }
        LOG(INFO) << "colored " << num_colored << " / " << points_.size() << " map points ("
                  << 100.0 * static_cast<double>(num_colored) / static_cast<double>(points_.size()) << " %)";

        std::vector<ColoredPoint> colored;
        colored.reserve(num_colored);
        for (size_t i = 0; i < points_.size(); ++i) {
            if (chosen[i] == nullptr) continue;
            const Sample& s = *chosen[i];
            uint8_t rgb[3] = {s.rgb[0], s.rgb[1], s.rgb[2]};
            if (options_.normalize_exposure)
                for (uint8_t& c : rgb)
                    c = static_cast<uint8_t>(
                        std::clamp((c - exposure.bias[s.view]) / exposure.gain[s.view], 0.0, 255.0));
            colored.push_back({points_[i], normals_[i], rgb[0], rgb[1], rgb[2]});
        }
        return colored;
    }

    const ColorizerOptions& options_;
    const std::vector<Vec3f>& points_;
    const std::vector<Vec3f>& normals_;
    const CamModel& camera_;
    const std::vector<ColorView>& views_;
    const double max_r2_;
    const int width_, height_;
    RgbImage mask_;
    PointSamples samples_;
};

}  // namespace

std::vector<ColoredPoint> ColorizeLidarMap(const ColorizerOptions& options, const LidarMap& map,
                                           const CamModel& camera, const std::vector<ColorView>& views) {
    CHECK_GE(options.min_range, 0.0);
    CHECK_GT(options.max_range, options.min_range);
    CHECK_GE(options.splat_radius, 0);
    CHECK(options.max_incidence_angle > 0.0 && options.max_incidence_angle <= 90.0);
    CHECK(options.max_samples_per_point >= 1 && options.max_samples_per_point <= 255);
    CHECK_LE(views.size(), size_t(std::numeric_limits<uint16_t>::max()) + 1) << "Sample::view is 16 bits";
    return Colorizer(options, map, camera, views).Run();
}

}  // namespace sfm
}  // namespace kuma_lio
