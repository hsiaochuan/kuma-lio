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

#include "sfm/photometric_model.h"

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

#include <Eigen/Dense>

namespace kuma_lio {
namespace sfm {

namespace {

constexpr double kHuber = 1.5;  // [sigma] larger residuals lose weight
constexpr double kGlareProbability = 0.1;  // prior of a view being saturated by a reflection

double TailProbability(double x) { return 0.5 * std::erfc(x * M_SQRT1_2); }  // of a standard normal variable above x

// E[x | x > a] of a standard normal variable
double TruncatedMean(double a) {
    if (a > 10.0) return a + 1.0 / a;  // the tail probability underflows
    return std::exp(-0.5 * a * a) / std::sqrt(2.0 * M_PI) / TailProbability(a);
}

// Derivatives of the log likelihood of a sample by its prediction: the gradient [1 / sigma] and minus the second
// derivative [1 / sigma^2], with a Huber weight.  saturated: log_value is the saturation level, below the value.
// Reflections (metal, glass, water) only add light.  So a saturated view that should not be, by the others, is probably
// one of them, and it is weighted by the probability that it is not.
struct Derivatives {
    double gradient, information;
    Derivatives(double log_value, double prediction, double sigma, bool saturated) {
        const double x = (log_value - prediction) / sigma;
        gradient = saturated ? TruncatedMean(x) : x;
        information = saturated ? gradient * (gradient - x) : 1.0;
        double weight = std::min(1.0, kHuber / std::max(std::abs(gradient), 1e-12));
        if (saturated) {
            const double diffuse = (1.0 - kGlareProbability) * TailProbability(x);
            weight *= diffuse / (diffuse + kGlareProbability);
        }
        gradient *= weight;
        information *= weight;
    }
};

double LogValue(uint8_t value) { return std::log(std::max<double>(value, 1.0)); }

Eigen::Vector3d VignettingBasis(uint8_t radius) {
    const double r2 = (radius / 255.0) * (radius / 255.0);
    return {r2, r2 * r2, r2 * r2 * r2};
}

}  // namespace

PhotometricModel::PhotometricModel(double saturation_level) : saturation_level_(saturation_level) {
    CHECK(saturation_level > 1.0 && saturation_level <= 255.0);
}

double PhotometricModel::Channel::Sigma(double log_radiance) const {
    const double x = std::clamp(log_radiance / kNoiseBinSize - 0.5, 0.0, kNumNoiseBins - 1.0);
    const int i = std::min(static_cast<int>(x), kNumNoiseBins - 2);
    return sigma[i] + (x - i) * (sigma[i + 1] - sigma[i]);
}

void PhotometricModel::Calibrate(const std::vector<PhotoSample>& samples, const std::vector<size_t>& begin,
                                 size_t num_views) {
    CHECK(!begin.empty());
    CHECK_EQ(begin.back(), samples.size());
    for (int c = 0; c < 3; ++c) {
        channels_[c].gain.assign(num_views, 0.0);
        channels_[c].vignetting.fill(0.0);
        channels_[c].sigma.fill(0.1);
        CalibrateChannel(samples, begin, c);
    }
}

void PhotometricModel::CalibrateChannel(const std::vector<PhotoSample>& samples, const std::vector<size_t>& begin,
                                        int channel) {
    constexpr int kMaxNumIterations = 50;
    constexpr double kConvergence = 1e-3;     // largest change of a log gain
    constexpr int kMinValue = 8;              // darker values are mostly quantization and black level
    constexpr double kGainPrior = 0.5;        // sigma of the log gain, for the views that share few points
    constexpr double kMaxStep = 0.5;          // of a log radiance
    constexpr size_t kMaxNumSums = 1 << 26;   // numbers in the normal equations of all the chunks

    Channel& model = channels_[channel];
    const size_t num_points = begin.size() - 1, num_views = model.gain.size();
    const double log_saturation = std::log(saturation_level_);
    auto is_used = [&](const PhotoSample& s) { return s.rgb[channel] >= kMinValue; };

    // a point that is saturated in all its views says nothing about the exposures
    std::vector<double> log_radiance(num_points, 0.0);
    std::vector<size_t> num_unsaturated(num_points, 0);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < num_points; ++i) {
        double sum = 0.0;
        for (size_t j = begin[i]; j < begin[i + 1]; ++j) {
            if (!is_used(samples[j]) || IsSaturated(samples[j], channel)) continue;
            sum += LogValue(samples[j].rgb[channel]);
            ++num_unsaturated[i];
        }
        if (num_unsaturated[i] > 0) log_radiance[i] = sum / static_cast<double>(num_unsaturated[i]);
    }

    // Newton steps on the gains and the 3 parameters of the vignetting, the radiances are eliminated.  Alternating
    // between the two instead hardly moves a drift of the gains along the flight.
    const Eigen::Index size = static_cast<Eigen::Index>(num_views) + 3;
    const size_t num_chunks = std::clamp<size_t>(kMaxNumSums / (size * size), 1, 16);  // the rounding does not depend
                                                                                       // on the number of threads
    struct Sums {
        Eigen::MatrixXd A;
        Eigen::VectorXd b;
        double exposure = 0, n = 0;
    };
    struct Term {
        Eigen::Index view;
        Eigen::Vector3d basis;
        double information;
    };
    // Terms of the samples of point i; returns its information and gradient.
    auto linearize = [&](size_t i, std::vector<Term>* terms, std::vector<double>* gradients) {
        const double sigma = model.Sigma(log_radiance[i]);
        double information = 0.0, gradient = 0.0;
        terms->clear();
        gradients->clear();
        for (size_t j = begin[i]; j < begin[i + 1]; ++j) {
            const PhotoSample& s = samples[j];
            if (!is_used(s)) continue;
            const bool saturated = IsSaturated(s, channel);
            const Derivatives d(saturated ? log_saturation : LogValue(s.rgb[channel]),
                                log_radiance[i] + LogExposure(s, channel), sigma, saturated);
            terms->push_back({s.view, VignettingBasis(s.radius), d.information / (sigma * sigma)});
            gradients->push_back(d.gradient / sigma);
            information += terms->back().information;
            gradient += gradients->back();
        }
        return std::make_pair(information, gradient);
    };

    Eigen::Vector3d vignetting = Eigen::Vector3d::Zero();
    int iteration = 0;
    double change = 0.0;
    for (; iteration < kMaxNumIterations; ++iteration) {
        std::vector<Sums> chunks(num_chunks);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t k = 0; k < num_chunks; ++k) {
            Sums& sums = chunks[k];
            sums.A = Eigen::MatrixXd::Zero(size, size);
            sums.b = Eigen::VectorXd::Zero(size);
            std::vector<Term> terms;
            std::vector<double> gradients;
            std::vector<std::pair<Eigen::Index, double>> cross;  // row of the point: the views, then the vignetting
            for (size_t i = num_points * k / num_chunks; i < num_points * (k + 1) / num_chunks; ++i) {
                if (num_unsaturated[i] == 0) continue;
                const auto [information, gradient] = linearize(i, &terms, &gradients);
                cross.clear();
                Eigen::Vector3d cross_vignetting = Eigen::Vector3d::Zero();
                for (size_t j = 0; j < terms.size(); ++j) {
                    const Term& t = terms[j];
                    sums.A(t.view, t.view) += t.information;
                    sums.A.block<3, 1>(size - 3, t.view) += t.information * t.basis;
                    sums.A.bottomRightCorner<3, 3>() += t.information * t.basis * t.basis.transpose();
                    sums.b[t.view] += gradients[j];
                    sums.b.tail<3>() += gradients[j] * t.basis;
                    cross.emplace_back(t.view, t.information);
                    cross_vignetting += t.information * t.basis;
                    sums.exposure += model.gain[t.view] + t.basis.dot(vignetting);
                    sums.n += 1.0;
                }
                for (int a = 0; a < 3; ++a) cross.emplace_back(size - 3 + a, cross_vignetting[a]);
                for (const auto& [row, x] : cross) {
                    sums.b[row] -= x * gradient / information;
                    for (const auto& [col, y] : cross)
                        if (col <= row) sums.A(row, col) -= x * y / information;
                }
            }
        }
        for (size_t k = 1; k < num_chunks; ++k) {
            chunks[0].A += chunks[k].A;
            chunks[0].b += chunks[k].b;
            chunks[0].exposure += chunks[k].exposure;
            chunks[0].n += chunks[k].n;
        }
        Sums& total = chunks[0];
        if (total.n == 0) break;
        // the gains are near their mean; the mean itself is free, it is fixed below
        const double mean_gain =
            std::accumulate(model.gain.begin(), model.gain.end(), 0.0) / static_cast<double>(num_views);
        for (size_t v = 0; v < num_views; ++v) {
            total.A(v, v) += 1.0 / (kGainPrior * kGainPrior);
            total.b[v] -= (model.gain[v] - mean_gain) / (kGainPrior * kGainPrior);
        }
        total.A.diagonal().tail<3>().array() += 1.0;
        total.b.tail<3>() -= vignetting;
        const Eigen::VectorXd step = total.A.selfadjointView<Eigen::Lower>().llt().solve(total.b);
        CHECK(step.allFinite()) << "degenerate exposures";

        // the mean exposure of the samples is the unit of the radiances
        const double mean_exposure = total.exposure / total.n;
#pragma omp parallel
        {
            std::vector<Term> terms;
            std::vector<double> gradients;
#pragma omp for schedule(static)
            for (size_t i = 0; i < num_points; ++i) {
                if (num_unsaturated[i] == 0) continue;
                auto [information, gradient] = linearize(i, &terms, &gradients);
                for (const Term& t : terms) gradient -= t.information * (step[t.view] + t.basis.dot(step.tail<3>()));
                log_radiance[i] += std::clamp(gradient / information, -kMaxStep, kMaxStep) + mean_exposure;
            }
        }
        for (size_t v = 0; v < num_views; ++v) model.gain[v] += step[v] - mean_exposure;
        vignetting += step.tail<3>();
        for (int r = 0; r < 256; ++r) model.vignetting[r] = VignettingBasis(static_cast<uint8_t>(r)).dot(vignetting);
        FitNoise(samples, begin, log_radiance, num_unsaturated, kMinValue, channel);

        change = (step.head(size - 3).array() - mean_exposure).abs().maxCoeff();
        if (change < kConvergence) break;
    }
    const auto range = std::minmax_element(model.gain.begin(), model.gain.end());
    LOG(INFO) << "exposure of channel " << "RGB"[channel] << ": views x" << std::exp(*range.first) << " .. x"
              << std::exp(*range.second) << ", image corners x" << std::exp(vignetting.sum()) << ", noise "
              << 100.0 * model.Sigma(std::log(60.0)) << " % at 60, " << 100.0 * model.Sigma(std::log(200.0))
              << " % at 200, " << std::min(iteration + 1, kMaxNumIterations) << " iterations, last change " << change;
}

void PhotometricModel::FitNoise(const std::vector<PhotoSample>& samples, const std::vector<size_t>& begin,
                                const std::vector<double>& log_radiance, const std::vector<size_t>& num_unsaturated,
                                int min_value, int channel) {
    constexpr size_t kMinNumResiduals = 500;  // in a bin
    constexpr size_t kMinNumUnsaturated = 4;  // samples of a point
    Channel& model = channels_[channel];
    std::array<std::vector<float>, kNumNoiseBins> residuals;
    for (size_t i = 0; i < log_radiance.size(); ++i) {
        if (num_unsaturated[i] < kMinNumUnsaturated) continue;
        const int bin = std::clamp(static_cast<int>(log_radiance[i] / kNoiseBinSize), 0, kNumNoiseBins - 1);
        const double n = static_cast<double>(num_unsaturated[i]);
        const double correction = std::sqrt(n / (n - 1.0));  // the radiance is fitted to the residuals
        for (size_t j = begin[i]; j < begin[i + 1]; ++j) {
            const PhotoSample& s = samples[j];
            if (s.rgb[channel] < min_value || IsSaturated(s, channel)) continue;
            residuals[bin].push_back(static_cast<float>(
                correction * std::abs(LogValue(s.rgb[channel]) - log_radiance[i] - LogExposure(s, channel))));
        }
    }
    int last = -1;  // last bin with enough residuals; those between two such bins are interpolated
    for (int b = 0; b < kNumNoiseBins; ++b) {
        std::vector<float>& bin = residuals[b];
        if (bin.size() < kMinNumResiduals) continue;
        std::nth_element(bin.begin(), bin.begin() + bin.size() / 2, bin.end());
        const double sigma = std::max(0.01, 1.4826 * bin[bin.size() / 2]);
        for (int e = last + 1; e <= b; ++e)
            model.sigma[e] =
                last < 0 ? sigma : model.sigma[last] + (sigma - model.sigma[last]) * (e - last) / (b - last);
        last = b;
    }
    if (last >= 0) std::fill(model.sigma.begin() + last, model.sigma.end(), model.sigma[last]);
}

double PhotometricModel::EstimateLogRadiance(const PhotoSample* const* samples, size_t n, int channel,
                                             bool* is_bound) const {
    constexpr int kMaxNumIterations = 30;
    constexpr double kConvergence = 1e-3;
    CHECK(n >= 1 && n <= 255);
    const Channel& model = channels_[channel];
    const double log_saturation = std::log(saturation_level_);
    std::array<double, 255> values, measured;  // of the radiance; values: lower bounds for the saturated samples
    size_t num_measured = 0;
    double bound = -std::numeric_limits<double>::infinity();
    for (size_t j = 0; j < n; ++j) {
        const bool saturated = IsSaturated(*samples[j], channel);
        values[j] =
            (saturated ? log_saturation : LogValue(samples[j]->rgb[channel])) - LogExposure(*samples[j], channel);
        if (saturated)
            bound = std::max(bound, values[j]);
        else
            measured[num_measured++] = values[j];
    }
    *is_bound = num_measured == 0;
    if (*is_bound) return bound;

    std::nth_element(measured.begin(), measured.begin() + num_measured / 2, measured.begin() + num_measured);
    double a = measured[num_measured / 2];
    // Newton steps, or the middle of the interval where the gradient changes its sign if they leave it: where most of
    // the views are saturated the information is almost 0 and the steps alone do not converge.
    const auto range = std::minmax_element(values.begin(), values.begin() + n);
    double low = *range.first, high = *range.second + model.Sigma(*range.second);
    for (int iteration = 0; iteration < kMaxNumIterations && high - low > kConvergence; ++iteration) {
        const double sigma = model.Sigma(a);
        double information = 0.0, gradient = 0.0;
        for (size_t j = 0; j < n; ++j) {
            const Derivatives d(values[j], a, sigma, IsSaturated(*samples[j], channel));
            information += d.information;
            gradient += d.gradient;
        }
        (gradient > 0.0 ? low : high) = a;
        double next = a + sigma * gradient / information;
        if (!(next >= low && next <= high)) next = 0.5 * (low + high);
        const double step = next - a;
        a = next;
        if (std::abs(step) < kConvergence) break;
    }
    if (a >= bound) return a;  // no contradiction
    *is_bound = LogLikelihood(samples, n, channel, bound) > LogLikelihood(samples, n, channel, a);
    return *is_bound ? bound : a;
}

double PhotometricModel::LogLikelihood(const PhotoSample* const* samples, size_t n, int channel,
                                       double log_radiance) const {
    constexpr double kOutlierProbability = 0.05;       // prior of a view seeing something else
    constexpr double kOutlierDensity = 1.0 / 3.0;      // of its log value: uniform between 12 and 250
    constexpr double kMeanReflection = 0.3;            // of the log brightness: an exponential distribution
    const double sigma = channels_[channel].Sigma(log_radiance);
    double sum = 0.0;
    for (size_t j = 0; j < n; ++j) {
        if (IsSaturated(*samples[j], channel)) {
            const double p = 1.0 - ProbabilityUnsaturated(*samples[j], channel, log_radiance);
            const double missing = std::log(saturation_level_) - LogExposure(*samples[j], channel) - log_radiance;
            const double glare = kGlareProbability * std::exp(-std::max(0.0, missing) / kMeanReflection);
            sum += std::log(p + (1.0 - p) * glare);
        } else {
            const double x = Deviation(*samples[j], channel, log_radiance);
            const double density = std::exp(-0.5 * x * x) / (std::sqrt(2.0 * M_PI) * sigma);
            sum += std::log((1.0 - kOutlierProbability) * density + kOutlierProbability * kOutlierDensity);
        }
    }
    return sum;
}

double PhotometricModel::Deviation(const PhotoSample& s, int channel, double log_radiance) const {
    const double residual = LogValue(s.rgb[channel]) - log_radiance - LogExposure(s, channel);
    return residual / channels_[channel].Sigma(log_radiance);
}

double PhotometricModel::ProbabilityUnsaturated(const PhotoSample& s, int channel, double log_radiance) const {
    const double prediction = log_radiance + LogExposure(s, channel);
    return 1.0 - TailProbability((std::log(saturation_level_) - prediction) / channels_[channel].Sigma(log_radiance));
}

}  // namespace sfm
}  // namespace kuma_lio
