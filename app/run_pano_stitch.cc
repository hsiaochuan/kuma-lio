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

// Stitches the synchronized images of a calibrated camera rig into equirectangular panoramas, after OpenPano
// (github.com/ppwwyyxx/OpenPano, src/stitch): its spherical projection, output resolution, LinearBlender and
// MultiBandBlender.  The intrinsics and the extrinsics are known, so OpenPano's feature matching, camera estimation and
// bundle adjustment are not needed: a panorama pixel's ray is mapped into every camera with the calibration.
//
// The panorama is an EQUIRECTANGULAR camera of the rig (camera frame x right, y down, z forward): it looks along the
// body x axis with the body z axis up (OpenPano's straightening), centered at the mean of the camera centers.  It is
// written as camera.yaml, so the panoramas can be used with the trajectory of the body, like any camera of the rig.
// OpenPano assumes the cameras share their center; the offsets of real ones give parallax, which a sphere of
// --sphere_radius removes at that distance.

#include <glog/logging.h>
#include <omp.h>
#include <boost/program_options.hpp>

#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>

#include "cameras/camera_calib.h"
#include "cameras/spherical.h"
#include "sfm/image_io.h"

namespace fs = std::filesystem;
namespace po = boost::program_options;
using namespace kuma_lio;

namespace {

constexpr float kEps = 1e-6f;  // OpenPano's EPS
constexpr int kGaussWindowFactor = 6;

// The pixel of every panorama pixel in one camera, over the bounding box of the panorama pixels it sees (OpenPano's
// range of an image on the target).
struct CameraMap {
    int x0 = 0, y0 = 0, w = 0, h = 0;
    std::vector<Eigen::Vector2f> uv;  // camera pixel, pixel centers at + 0.5; NaN where not seen
    const Eigen::Vector2f& at(int x, int y) const { return uv[static_cast<size_t>(y - y0) * w + (x - x0)]; }
    bool Contains(int x, int y) const { return x >= x0 && y >= y0 && x < x0 + w && y < y0 + h; }
};

struct Color {
    float r = 0, g = 0, b = 0;
    Color() = default;
    Color(float r, float g, float b) : r(r), g(g), b(b) {}
    Color operator-(const Color& o) const { return {r - o.r, g - o.g, b - o.b}; }
    Color operator*(float v) const { return {r * v, g * v, b * v}; }
    Color& operator+=(const Color& o) {
        r += o.r;
        g += o.g;
        b += o.b;
        return *this;
    }
};

// MultiBandBlender::WeightedPixel: blurred as a whole, color and weight
struct WeightedPixel {
    Color c;
    float w = 0;
    WeightedPixel operator*(float v) const { return {c * v, w * v}; }
    WeightedPixel& operator+=(const WeightedPixel& p) {
        c += p.c;
        w += p.w;
        return *this;
    }
};

// GaussCache and GaussianBlur::blur of OpenPano: a separable kernel, the border value repeated
class GaussianBlur {
   public:
    explicit GaussianBlur(float sigma) {
        int kw = static_cast<int>(std::ceil(0.3 * (sigma / 2 - 1) + 0.8)) * kGaussWindowFactor;
        if (kw % 2 == 0) ++kw;
        center_ = kw / 2;
        kernel_.assign(kw, 0.0f);
        const float exp_coeff = -1.0f / (sigma * sigma * 2);
        float wsum = 1;
        for (int i = 1; i <= center_; ++i) wsum += (kernel_[center_ + i] = std::exp(i * i * exp_coeff)) * 2;
        kernel_[center_] = 1.0f / wsum;
        for (int i = 1; i <= center_; ++i) kernel_[center_ - i] = (kernel_[center_ + i] /= wsum);
    }

    std::vector<WeightedPixel> Blur(const std::vector<WeightedPixel>& image, int w, int h) const {
        std::vector<WeightedPixel> out(image.size());
        std::vector<WeightedPixel> line(2 * center_ + std::max(w, h));
        WeightedPixel* cur = line.data() + center_;
        for (int j = 0; j < w; ++j) {
            for (int i = 0; i < h; ++i) cur[i] = image[static_cast<size_t>(i) * w + j];
            Pad(cur, h);
            for (int i = 0; i < h; ++i) out[static_cast<size_t>(i) * w + j] = Convolve(cur + i);
        }
        for (int i = 0; i < h; ++i) {
            WeightedPixel* row = out.data() + static_cast<size_t>(i) * w;
            std::copy(row, row + w, cur);
            Pad(cur, w);
            for (int j = 0; j < w; ++j) row[j] = Convolve(cur + j);
        }
        return out;
    }

   private:
    void Pad(WeightedPixel* cur, int n) const {
        for (int i = 1; i <= center_; ++i) cur[-i] = cur[0];
        for (int i = 0; i < center_; ++i) cur[n + i] = cur[n - 1];
    }
    WeightedPixel Convolve(const WeightedPixel* p) const {
        WeightedPixel sum;
        for (int k = -center_; k <= center_; ++k) sum += p[k] * kernel_[center_ + k];
        return sum;
    }

    int center_;
    std::vector<float> kernel_;
};

bool Sample(const RgbImage& image, const Eigen::Vector2f& uv, Color* color) {
    Vec3f rgb;
    if (!std::isfinite(uv.x()) || !sfm::InterpolateBilinear(image, uv.x() - 0.5, uv.y() - 0.5, &rgb)) return false;
    *color = {rgb[0], rgb[1], rgb[2]};
    return true;
}

// OpenPano's blending weight: largest at the image center, 0 at its border
float BorderWeight(const Eigen::Vector2f& uv, const CamModel& camera) {
    return (0.5f - std::abs((uv.x() - 0.5f) / camera.w() - 0.5f)) *
           (0.5f - std::abs((uv.y() - 0.5f) / camera.h() - 0.5f));
}

// LinearBlender::run
std::vector<Color> BlendLinear(const std::vector<CamModel::Ptr>& cameras, const std::vector<CameraMap>& maps,
                               const std::vector<RgbImage>& images, int width, int height, std::vector<char>* valid) {
    std::vector<Color> target(static_cast<size_t>(width) * height);
    std::vector<float> weight(target.size(), 0.0f);
    for (size_t k = 0; k < maps.size(); ++k) {
        const CameraMap& m = maps[k];
        for (int y = m.y0; y < m.y0 + m.h; ++y)
            for (int x = m.x0; x < m.x0 + m.w; ++x) {
                Color color;
                const Eigen::Vector2f& uv = m.at(x, y);
                if (!Sample(images[k], uv, &color)) continue;
                const float w = BorderWeight(uv, *cameras[k]);
                const size_t i = static_cast<size_t>(y) * width + x;
                target[i] += color * w;
                weight[i] += w;
            }
    }
    valid->assign(target.size(), 0);
    for (size_t i = 0; i < target.size(); ++i)
        if (weight[i] != 0) {
            target[i] = target[i] * (1.0f / weight[i]);
            (*valid)[i] = 1;
        }
    return target;
}

// MultiBandBlender::run
std::vector<Color> BlendMultiBand(const std::vector<CamModel::Ptr>& cameras, const std::vector<CameraMap>& maps,
                                  const std::vector<RgbImage>& images, int width, int height, int band_level,
                                  std::vector<char>* valid) {
    const size_t n = maps.size();
    // create_first_level
    std::vector<std::vector<WeightedPixel>> level(n);
    std::vector<std::vector<char>> mask(n);  // 1: invalid
    for (size_t k = 0; k < n; ++k) {
        const CameraMap& m = maps[k];
        level[k].resize(static_cast<size_t>(m.w) * m.h);
        mask[k].assign(level[k].size(), 0);
        for (int i = 0; i < m.h; ++i)
            for (int j = 0; j < m.w; ++j) {
                const size_t p = static_cast<size_t>(i) * m.w + j;
                const Eigen::Vector2f& uv = m.uv[p];
                Color color;
                if (!Sample(images[k], uv, &color)) {
                    level[k][p] = WeightedPixel();  // black: -1 would mess up the blur
                    mask[k][p] = 1;
                } else {
                    level[k][p] = {color, std::max(0.0f, BorderWeight(uv, *cameras[k])) + kEps};
                }
            }
    }
    // update_weight_map: 1 for the image of the largest weight, 0 for the others
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            float max = 0.0f;
            float* maxp = nullptr;
            for (size_t k = 0; k < n; ++k) {
                const CameraMap& m = maps[k];
                if (!m.Contains(x, y)) continue;
                float& w = level[k][static_cast<size_t>(y - m.y0) * m.w + (x - m.x0)].w;
                if (w > max) {
                    max = w;
                    maxp = &w;
                }
                w = 0;
            }
            if (maxp) *maxp = 1;
        }

    std::vector<Color> target(static_cast<size_t>(width) * height);
    valid->assign(target.size(), 0);
    std::vector<std::vector<WeightedPixel>> next = level;
    for (int l = 0; l < band_level; ++l) {
        const bool is_last = l == band_level - 1;
        if (!is_last) {  // create_next_level
            const GaussianBlur blur(std::sqrt(l * 2 + 1.0f) * 4);
            for (size_t k = 0; k < n; ++k) next[k] = blur.Blur(level[k], maps[k].w, maps[k].h);
        }
#pragma omp parallel for schedule(dynamic, 16)
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                Color isum;
                float wsum = 0;
                for (size_t k = 0; k < n; ++k) {
                    const CameraMap& m = maps[k];
                    if (!m.Contains(x, y)) continue;
                    const size_t p = static_cast<size_t>(y - m.y0) * m.w + (x - m.x0);
                    if (mask[k][p]) continue;
                    const float w = level[k][p].w;
                    if (w <= 0) continue;
                    isum += (is_last ? level[k][p].c : level[k][p].c - next[k][p].c) * w;
                    wsum += w;
                }
                if (wsum < kEps) continue;
                const size_t i = static_cast<size_t>(y) * width + x;
                const Color c = isum * (1.0f / wsum);
                if (!(*valid)[i]) {
                    target[i] = c;
                    (*valid)[i] = 1;
                } else {
                    target[i] += c;
                }
            }
        std::swap(next, level);
    }
    return target;
}

bool WriteJpg(const fs::path& fname, const std::vector<Color>& image, const std::vector<char>& valid, int width,
              int height, int quality) {
    std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * 3, 0);
    for (size_t i = 0; i < image.size(); ++i) {
        if (!valid[i]) continue;
        const Color& c = image[i];
        pixels[3 * i] = static_cast<uint8_t>(std::clamp(c.r, 0.0f, 255.0f) + 0.5f);
        pixels[3 * i + 1] = static_cast<uint8_t>(std::clamp(c.g, 0.0f, 255.0f) + 0.5f);
        pixels[3 * i + 2] = static_cast<uint8_t>(std::clamp(c.b, 0.0f, 255.0f) + 0.5f);
    }
    return stbi_write_jpg(fname.c_str(), width, height, 3, pixels.data(), quality) != 0;
}

std::map<std::string, fs::path> ListImages(const std::string& dir) {
    std::map<std::string, fs::path> images;
    for (const auto& entry : fs::directory_iterator(dir)) {
        const std::string ext = entry.path().extension().string();
        if (entry.is_regular_file() && (ext == ".png" || ext == ".jpg" || ext == ".jpeg"))
            images.emplace(entry.path().stem().string(), entry.path());
    }
    return images;
}

}  // namespace

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = true;
    std::vector<std::string> calib_fnames, images_dirs;
    std::string out_dir;
    int pano_width = 0, max_output_size = 8000, multiband = 0, jpeg_quality = 95, num_threads = 8, max_frames = 0;
    double sphere_radius = 0.0;
    po::options_description desc("run_pano_stitch --calib_fnames <cam0.yaml> <cam1.yaml> ... --images_dirs <dir0> "
                                 "<dir1> ... --out <dir> [options]");
    // clang-format off
    desc.add_options()
        ("help,h", "show this help")
        ("calib_fnames", po::value(&calib_fnames)->multitoken(), "camera yaml of each camera (extrin_Ric, extrin_tic: T_body_cam; camera: a COLMAP cameras.txt line)")
        ("images_dirs", po::value(&images_dirs)->multitoken(), "image folder of each camera, in the order of --calib_fnames; a frame is the images of the same file name in all of them")
        ("out,o", po::value(&out_dir), "output folder: images/<name>.jpg, camera.yaml of the panorama, coverage.png")
        ("pano_width", po::value(&pano_width)->default_value(pano_width), "panorama width (height = width / 2); 0: the angular resolution of the middle camera, as OpenPano")
        ("max_output_size", po::value(&max_output_size)->default_value(max_output_size), "largest automatic panorama width (OpenPano's MAX_OUTPUT_SIZE)")
        ("sphere_radius", po::value(&sphere_radius)->default_value(sphere_radius), "[m] distance at which the parallax of the camera offsets vanishes; 0: infinite (rotations only, as OpenPano)")
        ("multiband", po::value(&multiband)->default_value(multiband), "number of bands of the multi-band blending; 0: linear blending (OpenPano's MULTIBAND)")
        ("jpeg_quality", po::value(&jpeg_quality)->default_value(jpeg_quality), "")
        ("num_threads", po::value(&num_threads)->default_value(num_threads), "frames stitched in parallel")
        ("max_frames", po::value(&max_frames)->default_value(max_frames), "stitch only the first frames (0: all)");
    // clang-format on
    po::variables_map vm;
    try {
        po::store(po::command_line_parser(argc, argv).options(desc).run(), vm);
        po::notify(vm);
    } catch (const po::error& e) {
        std::cerr << e.what() << "\n" << desc << std::endl;
        return 1;
    }
    if (vm.count("help") || calib_fnames.empty() || out_dir.empty() || calib_fnames.size() != images_dirs.size()) {
        std::cerr << desc << std::endl;
        return vm.count("help") ? 0 : 1;
    }
    const auto start = std::chrono::steady_clock::now();
    const size_t n = calib_fnames.size();

    std::vector<CamModel::Ptr> cameras(n);
    std::vector<Eigen::Isometry3d> T_body_cam(n);
    Vec3 center = Vec3::Zero();
    for (size_t k = 0; k < n; ++k) {
        cameras[k] = LoadCamera(calib_fnames[k], &T_body_cam[k]);
        CHECK(!IsSpherical(cameras[k]->model_id())) << "the cameras to stitch cannot be panoramas";
        center += T_body_cam[k].translation() / static_cast<double>(n);
    }
    // the panorama looks along body x with body z up: x_pano = -y_body, y_pano = -z_body, z_pano = x_body
    Eigen::Isometry3d T_body_pano = Eigen::Isometry3d::Identity();
    T_body_pano.linear() << 0, 0, 1, -1, 0, 0, 0, -1, 0;
    T_body_pano.translation() = center;

    // ConnectedImages::get_final_resolution: the angles per pixel of the middle image, between its corners
    if (pano_width <= 0) {
        const size_t ref = n >> 1;
        const Eigen::Matrix3d R_pano_cam = T_body_pano.linear().transpose() * T_body_cam[ref].linear();
        Vec3 ray0, ray1;
        CHECK(cameras[ref]->CamRayFromImg(Vec2(0, 0.5 * cameras[ref]->h()), &ray0) &&
              cameras[ref]->CamRayFromImg(Vec2(cameras[ref]->w(), 0.5 * cameras[ref]->h()), &ray1));
        ray0 = R_pano_cam * ray0;
        ray1 = R_pano_cam * ray1;
        double range = std::atan2(ray1.x(), ray1.z()) - std::atan2(ray0.x(), ray0.z());
        if (range < 0) range += 2 * EIGEN_PI;
        pano_width = static_cast<int>(2 * EIGEN_PI / (range / cameras[ref]->w()));
        pano_width = std::min(pano_width, max_output_size);
        LOG(INFO) << "the middle camera spans " << range * 180 / EIGEN_PI << " deg over " << cameras[ref]->w()
                  << " px";
    }
    pano_width += pano_width % 2;
    const int width = pano_width, height = pano_width / 2;
    const EquirectangularCamera pano(width, height, {static_cast<double>(width), static_cast<double>(height)});
    LOG(INFO) << "panorama " << width << "x" << height << ", center (" << center.x() << ", " << center.y() << ", " << center.z() << ") in the body frame, "
              << (multiband > 0 ? std::to_string(multiband) + "-band" : std::string("linear")) << " blending";

    // the pixel of every panorama pixel in every camera, for all the frames
    std::vector<CameraMap> maps(n);
    std::vector<uint8_t> coverage(static_cast<size_t>(width) * height, 0);
    for (size_t k = 0; k < n; ++k) {
        const Eigen::Isometry3d T_cam_body = T_body_cam[k].inverse();
        std::vector<Eigen::Vector2f> uv(static_cast<size_t>(width) * height,
                                        Eigen::Vector2f::Constant(std::numeric_limits<float>::quiet_NaN()));
        int x0 = width, y0 = height, x1 = -1, y1 = -1;
#pragma omp parallel for reduction(min : x0, y0) reduction(max : x1, y1)
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                Vec3 ray;
                pano.CamRayFromImg(Vec2(x + 0.5, y + 0.5), &ray);
                const Vec3 ray_body = T_body_pano.linear() * ray;
                const Vec3 X = sphere_radius > 0 ? Vec3(T_cam_body * (center + sphere_radius * ray_body))
                                                 : Vec3(T_cam_body.linear() * ray_body);
                Vec2 p;
                // as OpenPano: rays behind a camera are not seen by it
                if (X.z() <= 0 || !cameras[k]->ImgFromCam(X, &p)) continue;
                if (!(p.x() >= 0.5 && p.y() >= 0.5 && p.x() < cameras[k]->w() - 0.5 && p.y() < cameras[k]->h() - 0.5))
                    continue;
                uv[static_cast<size_t>(y) * width + x] = p.cast<float>();
                x0 = std::min(x0, x);
                y0 = std::min(y0, y);
                x1 = std::max(x1, x);
                y1 = std::max(y1, y);
            }
        CHECK_GE(x1, x0) << "camera " << k << " sees nothing of the panorama";
        CameraMap& m = maps[k];
        m.x0 = x0;
        m.y0 = y0;
        m.w = x1 - x0 + 1;
        m.h = y1 - y0 + 1;
        m.uv.resize(static_cast<size_t>(m.w) * m.h);
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                const Eigen::Vector2f& p = uv[static_cast<size_t>(y) * width + x];
                m.uv[static_cast<size_t>(y - y0) * m.w + (x - x0)] = p;
                if (std::isfinite(p.x())) coverage[static_cast<size_t>(y) * width + x] = 255;
            }
        LOG(INFO) << "camera " << k << ": panorama pixels [" << x0 << ", " << x1 << "] x [" << y0 << ", " << y1 << "]";
    }
    size_t covered = 0;
    for (const uint8_t c : coverage) covered += c != 0;
    LOG(INFO) << "the cameras see " << 100.0 * covered / coverage.size() << " % of the panorama";

    // the frames: the images of the same name in all the folders
    std::vector<std::map<std::string, fs::path>> lists(n);
    for (size_t k = 0; k < n; ++k) lists[k] = ListImages(images_dirs[k]);
    std::vector<std::string> names;
    for (const auto& [name, path] : lists[0]) {
        bool in_all = true;
        for (size_t k = 1; k < n; ++k) in_all = in_all && lists[k].count(name);
        if (in_all) names.push_back(name);
    }
    LOG(INFO) << lists[0].size() << " images of camera 0, " << names.size() << " frames with an image of every camera";
    if (max_frames > 0 && static_cast<int>(names.size()) > max_frames) names.resize(max_frames);

    const fs::path out = out_dir, images_out = out / "images";
    fs::create_directories(images_out);
    std::atomic<int> done(0), failed(0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
    for (size_t f = 0; f < names.size(); ++f) {
        std::vector<RgbImage> images(n);
        bool ok = true;
        for (size_t k = 0; k < n && ok; ++k) {
            const fs::path& fname = lists[k].at(names[f]);
            ok = sfm::ReadImage(fname.string(), &images[k]) && images[k].width == static_cast<int>(cameras[k]->w()) &&
                 images[k].height == static_cast<int>(cameras[k]->h());
            if (!ok) LOG(ERROR) << "cannot read " << fname << " as a " << cameras[k]->w() << "x" << cameras[k]->h() << " image";
        }
        if (ok) {
            std::vector<char> valid;
            const std::vector<Color> panorama =
                multiband > 0 ? BlendMultiBand(cameras, maps, images, width, height, multiband, &valid)
                              : BlendLinear(cameras, maps, images, width, height, &valid);
            ok = WriteJpg(images_out / (names[f] + ".jpg"), panorama, valid, width, height, jpeg_quality);
            if (!ok) LOG(ERROR) << "cannot write " << images_out / (names[f] + ".jpg");
        }
        if (!ok) ++failed;
        const int d = ++done;
        if (d % 50 == 0 || d == static_cast<int>(names.size())) LOG(INFO) << "stitched " << d << " / " << names.size();
    }

    std::ofstream calib(out / "camera.yaml");
    calib << std::setprecision(12);
    const Mat3 R = T_body_pano.linear();
    const Vec3 t = T_body_pano.translation();
    calib << "# run_pano_stitch: T_body_pano of the panoramas in images/\n"
          << "extrin_Ric: [" << R(0, 0) << ", " << R(0, 1) << ", " << R(0, 2) << ", " << R(1, 0) << ", " << R(1, 1)
          << ", " << R(1, 2) << ", " << R(2, 0) << ", " << R(2, 1) << ", " << R(2, 2) << "]\n"
          << "extrin_tic: [" << t.x() << ", " << t.y() << ", " << t.z() << "]\n"
          << "camera: |\n  1 EQUIRECTANGULAR " << width << ' ' << height << ' ' << width << ' ' << height << '\n';
    calib.close();
    CHECK(calib.good()) << "cannot write " << out / "camera.yaml";
    CHECK(stbi_write_png((out / "coverage.png").c_str(), width, height, 1, coverage.data(), width))
        << "cannot write " << out / "coverage.png";
    LOG(INFO) << "wrote " << names.size() - failed << " panoramas to " << images_out << ", " << out / "camera.yaml"
              << " and " << out / "coverage.png" << " (" << failed << " failed) in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s";
    return failed > 0 ? 1 : 0;
}
