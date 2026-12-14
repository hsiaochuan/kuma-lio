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

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace kuma_lio {
namespace sfm {

// The color of a map point in one view.  There is one per (point, kept view), so it is packed.
#pragma pack(push, 1)
struct PhotoSample {
    uint16_t view;
    uint8_t radius;  // distance to the image center, 255: the corners
    uint8_t rgb[3];
};
#pragma pack(pop)

/**
 * @brief Radiance of the map points from 8 bit images of unknown exposure, with the saturated pixels.
 *
 * A point of radiance exp(a) is seen in view v at image radius r, per color channel, as
 *     log y = min(a + g_v + w(r) + noise, log saturation)
 * g_v: exposure (and white balance) of the view, w: vignetting.  The overlapping views of a survey have different
 * g_v + w(r), so together they are the exposure bracket of a high dynamic range image.  A saturated pixel is not a
 * measurement of the radiance but a lower bound on it: it enters the likelihood as the probability of the noisy value
 * being above the saturation level (a censored, Tobit, regression), mixed with the probability of a reflection, which
 * only adds light.  The noise depends on the brightness and is learned from the residuals.
 *
 * Radiances are in gray levels of the mean exposure of all the images; they may exceed 255.
 */
class PhotometricModel {
   public:
    // Pixels with a channel at saturation_level [gray levels] or above are saturated: below 255, as JPEG and the
    // interpolation spread the clipped values.
    explicit PhotometricModel(double saturation_level);

    // g, w and the noise from points with all their views: those of point i are samples[begin[i]] .. [begin[i + 1]).
    void Calibrate(const std::vector<PhotoSample>& samples, const std::vector<size_t>& begin, size_t num_views);

    bool IsSaturated(const PhotoSample& s, int channel) const { return s.rgb[channel] >= saturation_level_; }
    // g_v + w(r)
    double LogExposure(const PhotoSample& s, int channel) const {
        return channels_[channel].gain[s.view] + channels_[channel].vignetting[s.radius];
    }
    // Maximum likelihood log radiance of a point from its n >= 1 views (at most 255), robust to outliers.  If all the
    // views are saturated, or it is more likely that the others see something else (a shadow, an occluder), there is
    // only a lower bound: *is_bound is true and this is the largest one.
    double EstimateLogRadiance(const PhotoSample* const* samples, size_t n, int channel, bool* is_bound) const;
    // Distance of an unsaturated sample to the prediction, in sigmas of the noise.
    double Deviation(const PhotoSample& s, int channel, double log_radiance) const;
    // Probability that a point of this log radiance is not saturated in the view of the sample.
    double ProbabilityUnsaturated(const PhotoSample& s, int channel, double log_radiance) const;

   private:
    double LogLikelihood(const PhotoSample* const* samples, size_t n, int channel, double log_radiance) const;

    static constexpr int kNumNoiseBins = 50;
    static constexpr double kNoiseBinSize = 0.15;  // of the log radiance

    struct Channel {
        std::vector<double> gain;            // by view
        std::array<double, 256> vignetting;  // by PhotoSample::radius
        std::array<double, kNumNoiseBins> sigma;  // noise of log y, by log radiance
        double Sigma(double log_radiance) const;
    };
    void CalibrateChannel(const std::vector<PhotoSample>& samples, const std::vector<size_t>& begin, int channel);
    void FitNoise(const std::vector<PhotoSample>& samples, const std::vector<size_t>& begin,
                  const std::vector<double>& log_radiance, const std::vector<size_t>& num_unsaturated, int min_value,
                  int channel);

    double saturation_level_;
    std::array<Channel, 3> channels_;
};

}  // namespace sfm
}  // namespace kuma_lio
