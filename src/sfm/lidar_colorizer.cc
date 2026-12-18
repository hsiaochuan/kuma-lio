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
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "sfm/image_io.h"
#include "sfm/photometric_model.h"

namespace kuma_lio {
namespace sfm {

namespace {

// The color of a point in one view.  There is one per (point, kept view), so it is packed.
#pragma pack(push, 1)
struct Sample : PhotoSample {
    float score;
};
#pragma pack(pop)
static_assert(sizeof(Sample) == 10, "Sample must stay packed");

double Luma(double r, double g, double b) { return 0.299 * r + 0.587 * g + 0.114 * b; }

// Of every point, at most num_best samples with the highest score and, of the others, at most num_dark with the lowest
// saturation and exposure: the best views are from about the same place, so they tend to be saturated together.
class PointSamples {
   public:
    PointSamples(size_t num_points, size_t num_best, size_t num_dark)
        : num_best_(num_best),
          num_dark_(num_dark),
          slots_(num_points * (num_best + num_dark)),
          best_count_(num_points, 0),
          dark_count_(num_points, 0),
          locks_(kNumLocks) {}

    size_t NumPoints() const { return best_count_.size(); }
    // valid after Finish
    size_t Count(size_t i) const { return best_count_[i]; }
    const Sample* begin(size_t i) const { return slots_.data() + i * (num_best_ + num_dark_); }
    const Sample* end(size_t i) const { return begin(i) + best_count_[i]; }
    Sample* begin(size_t i) { return slots_.data() + i * (num_best_ + num_dark_); }

    // exposure(sample) -> (saturated, exposure) is needed if num_dark > 0.  The result does not depend on the order of
    // the calls.
    template <typename Exposure>
    void Insert(size_t i, Sample sample, const Exposure& exposure) {
        // ties go to the first view
        auto better = [](const Sample& a, const Sample& b) {
            return a.score > b.score || (a.score == b.score && a.view < b.view);
        };
        auto darker = [&](const Sample& a, const Sample& b) {
            const auto ea = exposure(a), eb = exposure(b);
            return ea < eb || (ea == eb && a.view < b.view);
        };
        std::lock_guard<std::mutex> lock(locks_[i % kNumLocks]);
        Sample* best = slots_.data() + i * (num_best_ + num_dark_);
        if (Replace(best, num_best_, better, &best_count_[i], &sample)) return;
        Replace(best + num_best_, num_dark_, darker, &dark_count_[i], &sample);
    }
    // Both groups together, by view: the insertion order is the one of the threads.
    void Finish() {
#pragma omp parallel for schedule(dynamic, 4096)
        for (size_t i = 0; i < best_count_.size(); ++i) {
            Sample* slots = slots_.data() + i * (num_best_ + num_dark_);
            // there is a dark sample only if the best ones are full
            best_count_[i] += dark_count_[i];
            dark_count_[i] = 0;
            std::sort(slots, slots + best_count_[i], [](const Sample& a, const Sample& b) { return a.view < b.view; });
        }
    }

   private:
    // Puts the sample among the first by `less`; if one is left over, it is returned in the sample.
    template <typename Less>
    static bool Replace(Sample* slots, size_t capacity, const Less& less, uint8_t* count, Sample* sample) {
        if (*count < capacity) {
            slots[(*count)++] = *sample;
            return true;
        }
        if (capacity == 0) return false;
        Sample* last = std::max_element(slots, slots + capacity, less);
        if (less(*sample, *last)) std::swap(*last, *sample);
        return false;
    }

    static constexpr size_t kNumLocks = 1 << 16;
    size_t num_best_, num_dark_;
    std::vector<Sample> slots_;
    std::vector<uint8_t> best_count_, dark_count_;
    std::vector<std::mutex> locks_;
};

constexpr float kBlockEdge = 4.0f;  // [m]

// Cube (x, y, z) of some size, each in +- 2^20, as one number.
uint64_t CubeKey(const Eigen::Vector3i& cube) {
    uint64_t key = 0;
    for (int a = 0; a < 3; ++a) key = key << 21 | (static_cast<uint64_t>(cube[a] + (1 << 20)) & 0x1FFFFF);
    return key;
}

Eigen::Vector3i CubeOf(const Vec3f& point, float edge) { return (point / edge).array().floor().cast<int>(); }

// The points by cubes of kBlockEdge, so that a view only goes through the cubes it may see.
struct Block {
    size_t begin, end;  // in the point ids returned with the blocks
    Vec3 center;
    double radius;
};

std::vector<Block> BuildBlocks(const std::vector<Vec3f>& points, std::vector<uint32_t>* ids) {
    std::vector<std::pair<uint64_t, uint32_t>> order(points.size());
#pragma omp parallel for
    for (size_t i = 0; i < points.size(); ++i)
        order[i] = {CubeKey(CubeOf(points[i], kBlockEdge)), static_cast<uint32_t>(i)};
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

// How much the points around a place want each view, from Sample::score in [0, 1]: the mean of the points of a cell,
// interpolated between the cells.
class ViewVotes {
   public:
    ViewVotes(const std::vector<Vec3f>& points, const PointSamples& samples, const std::vector<Block>& blocks,
              const std::vector<uint32_t>& ids)
        : cells_(blocks.size()) {
        for (size_t b = 0; b < blocks.size(); ++b)
            block_of_.emplace(CubeKey(CubeOf(points[ids[blocks[b].begin]], kBlockEdge)), b);
#pragma omp parallel for schedule(dynamic, 16)
        for (size_t b = 0; b < blocks.size(); ++b) {
            cells_[b].resize(kCells * kCells * kCells);
            std::vector<uint32_t> count(cells_[b].size(), 0);
            for (size_t s = blocks[b].begin; s < blocks[b].end; ++s) {
                const uint32_t i = ids[s];
                const size_t cell = CellInBlock(CubeOf(points[i], kCellEdge));
                ++count[cell];
                for (const Sample* x = samples.begin(i); x != samples.end(i); ++x) {
                    auto& votes = cells_[b][cell];
                    const auto it =
                        std::find_if(votes.begin(), votes.end(), [&](const Vote& v) { return v.view == x->view; });
                    if (it == votes.end())
                        votes.push_back({x->view, x->score});
                    else
                        it->weight += x->score;
                }
            }
            for (size_t c = 0; c < count.size(); ++c)
                for (Vote& vote : cells_[b][c]) vote.weight /= static_cast<float>(count[c]);
        }
    }

    // votes[j] for the view of samples[j]
    void Get(const Vec3f& point, const Sample* samples, size_t n, double* votes) const {
        std::fill(votes, votes + n, 0.0);
        const Vec3f x = point / kCellEdge - Vec3f::Constant(0.5f);  // in cells, from their centers
        const Eigen::Vector3i low = x.array().floor().cast<int>();
        const Vec3f t = x - low.cast<float>();
        double total = 0.0;
        for (int corner = 0; corner < 8; ++corner) {
            const Eigen::Vector3i step(corner & 1, corner >> 1 & 1, corner >> 2);
            double weight = 1.0;
            for (int a = 0; a < 3; ++a) weight *= step[a] ? t[a] : 1.0f - t[a];
            const Eigen::Vector3i cell = low + step;
            Eigen::Vector3i block;
            for (int a = 0; a < 3; ++a) block[a] = (cell[a] - (cell[a] < 0 ? kCells - 1 : 0)) / kCells;
            const auto it = block_of_.find(CubeKey(block));
            if (it == block_of_.end()) continue;
            const std::vector<Vote>& cell_votes = cells_[it->second][CellInBlock(cell)];
            if (cell_votes.empty()) continue;
            total += weight;
            for (const Vote& vote : cell_votes)
                for (size_t j = 0; j < n; ++j)
                    if (samples[j].view == vote.view) votes[j] += weight * vote.weight;
        }
        if (total > 0.0) std::for_each(votes, votes + n, [&](double& v) { v /= total; });
    }

   private:
    struct Vote {
        uint16_t view;
        float weight;
    };
    static constexpr int kCells = 8;  // per block edge
    static constexpr float kCellEdge = kBlockEdge / kCells;

    static size_t CellInBlock(const Eigen::Vector3i& cell) {
        size_t index = 0;
        for (int a = 0; a < 3; ++a) index = index * kCells + static_cast<size_t>(cell[a] & (kCells - 1));
        return index;
    }

    std::unordered_map<uint64_t, size_t> block_of_;
    std::vector<std::vector<std::vector<Vote>>> cells_;  // [block][cell]
};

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

// Compresses the highlights: the identity up to the knee, then a smooth curve that reaches 255 at `white`.
class ToneCurve {
   public:
    ToneCurve(double knee, double white) : knee_(std::min(knee, 254.0)), white_(white) {}
    double operator()(double x) const {
        if (white_ <= 255.0 || x <= knee_) return std::min(x, 255.0);
        const double t = std::min(1.0, (x - knee_) / (white_ - knee_)), slope = (255.0 - knee_) / (white_ - knee_);
        return knee_ + (255.0 - knee_) * t / (t + slope * (1.0 - t));
    }

   private:
    double knee_, white_;
};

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
          photometric_(options.saturation_level) {
        if (options_.mask_fname.empty()) return;
        CHECK(ReadImage(options_.mask_fname, &mask_)) << "cannot read the mask " << options_.mask_fname;
        CHECK(mask_.width == width_ && mask_.height == height_)
            << "the mask is " << mask_.width << "x" << mask_.height << ", the camera " << width_ << "x" << height_;
    }

    std::vector<ColoredPoint> Run() {
        std::vector<uint32_t> ids;
        const std::vector<Block> blocks = BuildBlocks(points_, &ids);
        CalibratePhotometric(blocks, ids);
        const size_t num_dark = options_.max_samples_per_point / 2;
        PointSamples samples(points_.size(), options_.max_samples_per_point - num_dark, num_dark);
        auto exposure = [&](const Sample& s) {
            int num_saturated = 0;
            for (int c = 0; c < 3; ++c) num_saturated += photometric_.IsSaturated(s, c);
            return std::make_pair(num_saturated, photometric_.LogExposure(s, 1));
        };
        const size_t num_used = ForEachView([&](size_t v) {
            return SampleView(v, blocks, ids, 1,
                              [&](uint32_t point, const Sample& s) { samples.Insert(point, s, exposure); });
        });
        LOG(INFO) << "used " << num_used << " / " << views_.size() << " images";
        if (num_used == 0) return {};
        samples.Finish();
        return ChooseColors(blocks, ids, &samples);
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

    // Calls f(view index) -> bool for all the views, in parallel; returns how many are true.
    template <typename F>
    size_t ForEachView(const F& f) const {
        std::atomic<size_t> num_used(0), num_done(0);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t v = 0; v < views_.size(); ++v) {
            num_used += f(v);
            const size_t done = ++num_done;
            if (done % 100 == 0 || done == views_.size())
                LOG(INFO) << "projected the map into " << done << " / " << views_.size() << " images";
        }
        return num_used;
    }

    // Fits photometric_ to a regular subset of the points, with all their views.
    void CalibratePhotometric(const std::vector<Block>& blocks, const std::vector<uint32_t>& ids) {
        constexpr size_t kNumPoints = 300000, kNumViews = 64;
        const uint32_t step = static_cast<uint32_t>(std::max<size_t>(1, points_.size() / kNumPoints));
        PointSamples kept(points_.size() / step + 1, kNumViews, 0);
        ForEachView([&](size_t v) {
            return SampleView(v, blocks, ids, step, [&](uint32_t point, const Sample& s) {
                kept.Insert(point / step, s, [](const Sample&) { return 0.0; });
            });
        });
        kept.Finish();
        std::vector<PhotoSample> samples;
        std::vector<size_t> begin = {0};
        for (size_t i = 0; i < kept.NumPoints(); ++i) {
            if (kept.Count(i) < 2) continue;  // nothing to compare with
            samples.insert(samples.end(), std::as_const(kept).begin(i), kept.end(i));
            begin.push_back(samples.size());
        }
        LOG(INFO) << "calibrating the exposures with " << begin.size() - 1 << " points, " << samples.size()
                  << " observations";
        photometric_.Calibrate(samples, begin, views_.size());
    }

    // Calls f(point, sample) for the points that the view sees, of those with an index divisible by step; false if its
    // image cannot be used.
    template <typename F>
    bool SampleView(size_t view_index, const std::vector<Block>& blocks, const std::vector<uint32_t>& ids,
                    uint32_t step, const F& f) const {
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
            if (p.point % step != 0) return;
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
            sample.radius = static_cast<uint8_t>(
                std::lround(255.0 * std::min(1.0, std::hypot(2.0 * p.u / width_ - 1.0, 2.0 * p.v / height_ - 1.0) *
                                                      M_SQRT1_2)));
            for (int c = 0; c < 3; ++c)
                sample.rgb[c] = static_cast<uint8_t>(std::lround(std::clamp(rgb[c], 0.f, 255.f)));
            f(p.point, sample);
        });
        return true;
    }

    // Log radiance of a point with n views, only of the channels that are saturated in some view: the others are read
    // from the chosen view.
    struct SaturatedRadiance {
        Vec3 log_radiance = Vec3::Zero();
        std::array<bool, 3> some = {}, all = {};  // the views where the channel is saturated; all: only a lower bound
    };
    SaturatedRadiance EstimateSaturated(const Sample* first, size_t n) const {
        SaturatedRadiance result;
        std::array<const PhotoSample*, 255> views;
        for (size_t j = 0; j < n; ++j) views[j] = first + j;
        for (int c = 0; c < 3; ++c) {
            const size_t count =
                std::count_if(first, first + n, [&](const Sample& s) { return photometric_.IsSaturated(s, c); });
            if (count == 0) continue;
            result.some[c] = true;
            result.log_radiance[c] = photometric_.EstimateLogRadiance(views.data(), n, c, &result.all[c]);
        }
        // three lower bounds say nothing about the hue: the darkest gray that satisfies them
        if (result.all[0] && result.all[1] && result.all[2])
            result.log_radiance.setConstant(result.log_radiance.maxCoeff());
        return result;
    }

    // Radiance of the point by one of its views, in the mean exposure.  A saturated channel takes the estimate from all
    // the views, or the lower bound of this one if that is higher.
    Vec3 Radiance(const Sample& s, const SaturatedRadiance& saturated) const {
        Vec3 rgb;
        for (int c = 0; c < 3; ++c) {
            rgb[c] = s.rgb[c] * std::exp(-photometric_.LogExposure(s, c));
            if (photometric_.IsSaturated(s, c)) rgb[c] = std::max(rgb[c], std::exp(saturated.log_radiance[c]));
        }
        return rgb;
    }

    // Replaces the scores by those for the choice of the view, 1 for the best one of the point: the detail times the
    // probability of not being saturated; low or 0 if the brightness does not agree with the other views.
    void ScoreForColor(Sample* first, size_t n, const SaturatedRadiance& saturated) const {
        constexpr double kMaxDeviation = 4.0;  // [sigma]
        constexpr double kMinWeight = 0.01;    // not less: the neighbors can overrule what a point alone gets wrong
        std::array<double, 255> lumas, scores;
        for (size_t j = 0; j < n; ++j) {
            const Vec3 rgb = Radiance(first[j], saturated);
            lumas[j] = Luma(rgb[0], rgb[1], rgb[2]);
            double weight = 1.0;
            for (int c = 0; c < 3; ++c) {
                if (!saturated.some[c]) continue;
                const double a = saturated.log_radiance[c];
                if (photometric_.IsSaturated(first[j], c)) {
                    if (!saturated.all[c]) weight = 0.0;  // another view measures it
                } else {
                    weight *= photometric_.ProbabilityUnsaturated(first[j], c, a);
                    if (std::abs(photometric_.Deviation(first[j], c, a)) > kMaxDeviation) weight = 0.0;
                }
            }
            scores[j] = first[j].score * std::max(kMinWeight, weight);
        }
        // a vote where no view is saturated: those with a reflection may be more than the others
        if (options_.consensus_tolerance > 0 && n >= 3 &&
            !(saturated.some[0] || saturated.some[1] || saturated.some[2])) {
            std::array<double, 255> sorted = lumas;
            std::nth_element(sorted.begin(), sorted.begin() + n / 2, sorted.begin() + n);
            const double median = sorted[n / 2];  // of one of the views: that one agrees
            for (size_t j = 0; j < n; ++j)
                if (std::abs(lumas[j] - median) > options_.consensus_tolerance) scores[j] = 0.0;
        }
        const double best = *std::max_element(scores.begin(), scores.begin() + n);
        for (size_t j = 0; j < n; ++j) first[j].score = best > 0.0 ? static_cast<float>(scores[j] / best) : 1.0f;
    }

    std::vector<ColoredPoint> ChooseColors(const std::vector<Block>& blocks, const std::vector<uint32_t>& ids,
                                           PointSamples* samples_ptr) const {
        PointSamples& samples = *samples_ptr;
        size_t num_colored = 0, num_saturated = 0, num_all_saturated = 0;
#pragma omp parallel for schedule(dynamic, 4096) reduction(+ : num_colored, num_saturated, num_all_saturated)
        for (size_t i = 0; i < points_.size(); ++i) {
            const size_t n = samples.Count(i);
            if (n == 0) continue;
            const SaturatedRadiance saturated = EstimateSaturated(samples.begin(i), n);
            ScoreForColor(samples.begin(i), n, saturated);
            ++num_colored;
            num_saturated += saturated.some[0] || saturated.some[1] || saturated.some[2];
            num_all_saturated += saturated.all[0] || saturated.all[1] || saturated.all[2];
        }
        auto percent = [&](size_t count) {
            return 100.0 * static_cast<double>(count) / static_cast<double>(points_.size());
        };
        LOG(INFO) << "colored " << num_colored << " / " << points_.size() << " map points (" << percent(num_colored)
                  << " %), " << percent(num_saturated) << " % are saturated in some of their views, "
                  << percent(num_all_saturated) << " % have no reliable view that is not";

        // Neighbors should take the same view.  With a Potts prior on the choices, this is one mean field step from the
        // scores of the points alone.
        const ViewVotes votes(points_, samples, blocks, ids);
        std::vector<Vec3f> colors(points_.size());
#pragma omp parallel for schedule(dynamic, 4096)
        for (size_t i = 0; i < points_.size(); ++i) {
            const size_t n = samples.Count(i);
            if (n == 0) continue;
            const Sample* const first = samples.begin(i);
            std::array<double, 255> neighbors;
            votes.Get(points_[i], first, n, neighbors.data());
            size_t chosen = 0;
            double best = -1.0;
            for (size_t j = 0; j < n; ++j) {
                const double score = first[j].score * std::exp(options_.view_smoothness * neighbors[j]);
                if (score <= best) continue;
                chosen = j;
                best = score;
            }
            if (options_.normalize_exposure)
                colors[i] = Radiance(first[chosen], EstimateSaturated(first, n)).cast<float>();
            else
                colors[i] = Vec3f(first[chosen].rgb[0], first[chosen].rgb[1], first[chosen].rgb[2]);
        }

        // all the channels are scaled by the same factor: the hue stays and none is clipped
        const ToneCurve tone(options_.highlight_knee, WhiteLevel(samples, colors));
        std::vector<ColoredPoint> result;
        result.reserve(num_colored);
        for (size_t i = 0; i < points_.size(); ++i) {
            if (samples.Count(i) == 0) continue;
            const double brightest = std::max(1e-3f, colors[i].maxCoeff());
            const Vec3 rgb = colors[i].cast<double>() * tone(brightest) / brightest;
            uint8_t value[3];
            for (int c = 0; c < 3; ++c) value[c] = static_cast<uint8_t>(std::lround(std::clamp(rgb[c], 0.0, 255.0)));
            result.push_back({points_[i], normals_[i], value[0], value[1], value[2]});
        }
        return result;
    }

    // The radiance that becomes 255: only one point in a thousand is brighter.
    double WhiteLevel(const PointSamples& samples, const std::vector<Vec3f>& colors) const {
        std::vector<float> brightest;
        for (size_t i = 0; i < colors.size(); i += 16)
            if (samples.Count(i) > 0) brightest.push_back(colors[i].maxCoeff());
        if (brightest.empty()) return 255.0;
        const auto it = brightest.begin() + static_cast<size_t>(0.999 * static_cast<double>(brightest.size() - 1));
        std::nth_element(brightest.begin(), it, brightest.end());
        LOG(INFO) << "white level " << *it;
        return *it;
    }

    const ColorizerOptions& options_;
    const std::vector<Vec3f>& points_;
    const std::vector<Vec3f>& normals_;
    const CamModel& camera_;
    const std::vector<ColorView>& views_;
    const double max_r2_;
    const int width_, height_;
    RgbImage mask_;
    PhotometricModel photometric_;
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
