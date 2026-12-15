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

#include "sfm/reconstruction.h"

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>

#include "cameras/cameras.h"
#include "sfm/image_io.h"

namespace kuma_lio {
namespace sfm {

// ---- Image -------------------------------------------------------------------------------------------------------

Eigen::Isometry3d Image::CamFromWorld() const {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = R_;
    T.translation() = t_;
    return T;
}

void Image::SetCamFromWorld(const Eigen::Quaterniond& q, const Vec3& t) {
    q_ = q.normalized();
    t_ = t;
    R_ = q_.toRotationMatrix();
    center_ = -R_.transpose() * t_;
    P_ << R_, t_;
}

// ---- CorrespondenceGraph -----------------------------------------------------------------------------------------

void CorrespondenceGraph::Build(const std::vector<size_t>& num_points2D, std::vector<PairMatches> pairs) {
    pairs_.clear();
    nodes_.assign(num_points2D.size(), Node());
    for (size_t i = 0; i < nodes_.size(); ++i) nodes_[i].begins.assign(num_points2D[i] + 1, 0);

    size_t num_invalid = 0, num_duplicated = 0;
    for (PairMatches& pair : pairs) {
        CHECK(pair.image1 != pair.image2);
        auto& matches = pair.matches;
        const size_t n1 = num_points2D[pair.image1], n2 = num_points2D[pair.image2];
        const size_t num_all = matches.size();
        matches.erase(std::remove_if(matches.begin(), matches.end(),
                                     [&](const auto& m) { return m.first >= n1 || m.second >= n2; }),
                      matches.end());
        const size_t num_valid = matches.size();
        std::sort(matches.begin(), matches.end());
        matches.erase(std::unique(matches.begin(), matches.end()), matches.end());
        num_invalid += num_all - num_valid;
        num_duplicated += num_valid - matches.size();
        // count, one slot further: begins[k + 1] is the number of correspondences of keypoint k
        for (const auto& m : matches) {
            ++nodes_[pair.image1].begins[m.first + 1];
            ++nodes_[pair.image2].begins[m.second + 1];
        }
    }
    if (num_invalid + num_duplicated > 0)
        LOG(WARNING) << "dropped " << num_invalid << " matches of keypoints that do not exist and " << num_duplicated
                     << " duplicated matches";

    std::vector<std::vector<uint32_t>> cursor(nodes_.size());
    for (size_t i = 0; i < nodes_.size(); ++i) {
        std::vector<uint32_t>& begins = nodes_[i].begins;
        for (size_t k = 1; k < begins.size(); ++k) begins[k] += begins[k - 1];
        nodes_[i].corrs.resize(begins.back());
        cursor[i].assign(begins.begin(), begins.end() - 1);
    }
    for (PairMatches& pair : pairs) {
        const uint32_t id = static_cast<uint32_t>(pairs_.size());
        pairs_.push_back({pair.image1, pair.image2, static_cast<uint32_t>(pair.matches.size())});
        for (const auto& m : pair.matches) {
            nodes_[pair.image1].corrs[cursor[pair.image1][m.first]++] = {pair.image2, m.second, id};
            nodes_[pair.image2].corrs[cursor[pair.image2][m.second]++] = {pair.image1, m.first, id};
        }
        std::vector<std::pair<uint32_t, uint32_t>>().swap(pair.matches);
    }
}

std::vector<std::pair<uint32_t, uint32_t>> CorrespondenceGraph::MatchesOfPair(uint32_t pair) const {
    std::vector<std::pair<uint32_t, uint32_t>> matches;
    matches.reserve(pairs_[pair].num_matches);
    const uint32_t image1 = pairs_[pair].image1;
    const uint32_t num_points2D = static_cast<uint32_t>(nodes_[image1].begins.size() - 1);
    for (uint32_t k = 0; k < num_points2D; ++k)
        for (const Correspondence& corr : Find({image1, k}))
            if (corr.pair == pair) matches.emplace_back(k, corr.point2D);
    return matches;
}

bool CorrespondenceGraph::IsTwoViewObservation(const Observation& obs) const {
    const Range range = Find(obs);
    return range.size() == 1 && Find({range.b->image, range.b->point2D}).size() == 1;
}

// ---- Reconstruction ----------------------------------------------------------------------------------------------

Reconstruction::Reconstruction(CamModel::Ptr camera, std::vector<Image> images,
                               std::vector<CorrespondenceGraph::PairMatches> pairs)
    : images_(std::move(images)) {
    std::vector<size_t> num_points2D;
    for (const Image& image : images_) num_points2D.push_back(image.points2D.size());
    graph_.Build(num_points2D, std::move(pairs));
    num_tri_.assign(graph_.pairs().size(), 0);
    SetCamera(std::move(camera));
}

void Reconstruction::SetCamera(CamModel::Ptr camera) {
    CHECK(camera);
    camera_ = std::move(camera);
    const bool is_spherical = IsSpherical(camera_->model_id());
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < images_.size(); ++i)
        for (Point2D& p : images_[i].points2D) {
            if (is_spherical) {  // CamFromImg has only the rays with z > 0
                p.ray = camera_->bearing(p.xy);
                continue;
            }
            Vec2 xy;
            p.ray = camera_->CamFromImg(p.xy, &xy) ? Vec3(xy.homogeneous().normalized())
                                                   : Vec3::Constant(std::numeric_limits<double>::quiet_NaN());
        }
}

std::vector<Point3DId> Reconstruction::Point3DIds() const {
    std::vector<Point3DId> ids;
    ids.reserve(points3D_.size());
    for (const auto& it : points3D_) ids.push_back(it.first);
    std::sort(ids.begin(), ids.end());
    return ids;
}

// Call these two with the point set at `obs`; a match between two observations of one point counts once: from its
// first image when the whole track is (un)set, from `obs` when only that observation is.
void Reconstruction::SetTriangulated(const Observation& obs, bool continued) {
    const Point3DId id = GetPoint2D(obs).point3D_id;
    for (const auto& corr : graph_.Find(obs))
        if (GetPoint2D({corr.image, corr.point2D}).point3D_id == id && (continued || obs.image < corr.image))
            ++num_tri_[corr.pair];
}

void Reconstruction::ResetTriangulated(const Observation& obs, bool point_deleted) {
    const Point3DId id = GetPoint2D(obs).point3D_id;
    for (const auto& corr : graph_.Find(obs))
        if (GetPoint2D({corr.image, corr.point2D}).point3D_id == id && (!point_deleted || obs.image < corr.image)) {
            DCHECK_GT(num_tri_[corr.pair], 0u);
            --num_tri_[corr.pair];
        }
}

Point3DId Reconstruction::AddPoint3D(const Vec3& xyz, const Track& track) {
    const Point3DId id = next_id_++;
    Point3D& point = points3D_[id];
    point.xyz = xyz;
    point.track = track;
    for (const Observation& obs : track) {
        Image& image = images_[obs.image];
        Point2D& point2D = image.points2D[obs.point2D];
        DCHECK(!point2D.HasPoint3D());
        point2D.point3D_id = id;
        ++image.num_points3D;
    }
    for (const Observation& obs : track) SetTriangulated(obs, /*continued=*/false);
    return id;
}

void Reconstruction::AddObservation(Point3DId id, const Observation& obs) {
    Image& image = images_[obs.image];
    Point2D& point2D = image.points2D[obs.point2D];
    DCHECK(!point2D.HasPoint3D());
    points3D_.at(id).track.push_back(obs);
    point2D.point3D_id = id;
    ++image.num_points3D;
    SetTriangulated(obs, /*continued=*/true);
}

void Reconstruction::DeletePoint3D(Point3DId id) {
    const auto it = points3D_.find(id);
    for (const Observation& obs : it->second.track) ResetTriangulated(obs, /*point_deleted=*/true);
    for (const Observation& obs : it->second.track) {
        Image& image = images_[obs.image];
        image.points2D[obs.point2D].point3D_id = kNoPoint3D;
        --image.num_points3D;
    }
    points3D_.erase(it);
}

void Reconstruction::DeleteObservation(const Observation& obs) {
    Image& image = images_[obs.image];
    Point2D& point2D = image.points2D[obs.point2D];
    Track& track = points3D_.at(point2D.point3D_id).track;
    if (track.size() <= 2) {
        DeletePoint3D(point2D.point3D_id);
        return;
    }
    ResetTriangulated(obs, /*point_deleted=*/false);
    track.erase(std::find_if(track.begin(), track.end(), [&](const Observation& o) {
        return o.image == obs.image && o.point2D == obs.point2D;
    }));
    point2D.point3D_id = kNoPoint3D;
    --image.num_points3D;
}

Point3DId Reconstruction::MergePoints3D(Point3DId id1, Point3DId id2) {
    const Point3D& p1 = points3D_.at(id1);
    const Point3D& p2 = points3D_.at(id2);
    const double n1 = static_cast<double>(p1.track.size()), n2 = static_cast<double>(p2.track.size());
    const Vec3 xyz = (n1 * p1.xyz + n2 * p2.xyz) / (n1 + n2);
    Track track = p1.track;
    track.insert(track.end(), p2.track.begin(), p2.track.end());
    DeletePoint3D(id1);
    DeletePoint3D(id2);
    return AddPoint3D(xyz, track);
}

bool Reconstruction::HasPositiveDepth(const Observation& obs, const Vec3& xyz) const {
    const Vec3 X = images_[obs.image].CamFromWorld(xyz);
    if (IsSpherical(camera_->model_id())) return X.dot(GetPoint2D(obs).ray) > 0.0;
    return X.z() >= std::numeric_limits<double>::epsilon();
}

double Reconstruction::SquaredReprojectionError(const Observation& obs, const Vec3& xyz) const {
    const Image& image = images_[obs.image];
    if (IsSpherical(camera_->model_id())) {
        const double cos_angle = GetPoint2D(obs).ray.dot(image.CamFromWorld(xyz).normalized());
        const double error = std::acos(std::clamp(cos_angle, -1.0, 1.0)) * camera_->w() / (2.0 * M_PI);
        return error * error;
    }
    Vec2 uv;
    if (!camera_->ImgFromCam(image.CamFromWorld(xyz), &uv)) return std::numeric_limits<double>::max();
    return (uv - image.points2D[obs.point2D].xy).squaredNorm();
}

size_t Reconstruction::FilterNegativeDepth() {
    if (IsSpherical(camera_->model_id())) return 0;
    size_t num_filtered = 0;
    for (uint32_t i = 0; i < images_.size(); ++i)
        for (uint32_t k = 0; k < images_[i].points2D.size(); ++k) {
            const Point3DId id = images_[i].points2D[k].point3D_id;
            if (id == kNoPoint3D) continue;
            if (HasPositiveDepth({i, k}, points3D_.at(id).xyz)) continue;
            DeleteObservation({i, k});
            ++num_filtered;
        }
    return num_filtered;
}

size_t Reconstruction::FilterPoints3D(double max_reproj_error, double min_tri_angle) {
    const double max_squared_error = max_reproj_error * max_reproj_error;
    const double min_angle = min_tri_angle * M_PI / 180.0;
    const std::vector<Point3DId> ids = Point3DIds();
    size_t num_filtered = 0;

    // The large reprojection errors first: an outlier must not make a point stable with its large angle.
    for (const Point3DId id : ids) {
        const Point3D& point = points3D_.at(id);
        Track outliers;
        for (const Observation& obs : point.track)
            if (SquaredReprojectionError(obs, point.xyz) > max_squared_error) outliers.push_back(obs);
        if (outliers.size() + 1 >= point.track.size()) {
            num_filtered += point.track.size();
            DeletePoint3D(id);
        } else {
            num_filtered += outliers.size();
            for (const Observation& obs : outliers) DeleteObservation(obs);
        }
    }

    for (const Point3DId id : ids) {
        const auto it = points3D_.find(id);
        if (it == points3D_.end()) continue;
        const Point3D& point = it->second;
        bool stable = false;
        for (size_t i = 1; i < point.track.size() && !stable; ++i)
            for (size_t j = 0; j < i && !stable; ++j)
                stable = TriangulationAngle(images_[point.track[i].image].center(),
                                            images_[point.track[j].image].center(), point.xyz) >= min_angle;
        if (stable) continue;
        num_filtered += point.track.size();
        DeletePoint3D(id);
    }
    return num_filtered;
}

double Reconstruction::MeanReprojectionError(const Point3D& point) const {
    double sum = 0.0;
    for (const Observation& obs : point.track) sum += std::sqrt(SquaredReprojectionError(obs, point.xyz));
    return sum / static_cast<double>(point.track.size());
}

double Reconstruction::MeanReprojectionError() const {
    double sum = 0.0;
    for (const auto& it : points3D_) sum += MeanReprojectionError(it.second);
    return points3D_.empty() ? 0.0 : sum / static_cast<double>(points3D_.size());
}

double Reconstruction::MeanTrackLength() const {
    size_t sum = 0;
    for (const Image& image : images_) sum += image.num_points3D;
    return points3D_.empty() ? 0.0 : static_cast<double>(sum) / static_cast<double>(points3D_.size());
}

void Reconstruction::ExtractColors(const std::string& images_dir) {
    std::unordered_map<Point3DId, Vec4f> sums;  // r, g, b, count
    for (const auto& it : points3D_) sums.emplace(it.first, Vec4f::Zero());
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < images_.size(); ++i) {
        const Image& image = images_[i];
        if (image.num_points3D == 0) continue;
        const std::string fname = (std::filesystem::path(images_dir) / image.name).string();
        RgbImage pixels;
        if (!ReadImage(fname, &pixels)) {
            LOG(WARNING) << "cannot read the image, no color from it: " << fname;
            continue;
        }
        std::vector<std::pair<Point3DId, Vec3f>> colors;
        for (const Point2D& p : image.points2D) {
            Vec3f rgb;
            if (p.HasPoint3D() && InterpolateBilinear(pixels, p.xy.x() - 0.5, p.xy.y() - 0.5, &rgb))
                colors.emplace_back(p.point3D_id, rgb);
        }
#pragma omp critical(sfm_colors)
        for (const auto& c : colors) sums.at(c.first) += c.second.homogeneous();
    }
    for (auto& it : points3D_) {
        const Vec4f& sum = sums.at(it.first);
        it.second.color.setZero();
        if (sum.w() > 0)
            it.second.color = (sum.head<3>() / sum.w()).array().round().cwiseMin(255.f).matrix().cast<uint8_t>();
    }
}

bool Reconstruction::WriteColmapText(const std::string& dir) const {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::filesystem::path folder(dir);
    if (!WriteCameraToCamerasText((folder / "cameras.txt").string(), camera_, 1)) return false;

    const std::vector<Point3DId> ids = Point3DIds();
    size_t num_observations = 0;
    for (const Image& image : images_) num_observations += image.num_points3D;

    std::ofstream images(folder / "images.txt");
    images << std::setprecision(17);
    images << "# Image list with two lines of data per image:\n"
           << "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
           << "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
           << "# Number of images: " << images_.size() << ", mean observations per image: "
           << static_cast<double>(num_observations) / std::max<size_t>(images_.size(), 1) << "\n";
    for (const Image& image : images_) {
        const Eigen::Quaterniond& q = image.rotation();
        const Vec3& t = image.translation();
        images << std::setprecision(17) << image.id << ' ' << q.w() << ' ' << q.x() << ' ' << q.y() << ' ' << q.z()
               << ' ' << t.x() << ' ' << t.y() << ' ' << t.z() << " 1 " << image.name << '\n';
        images << std::setprecision(9);  // the database has float keypoints
        for (const Point2D& p : image.points2D) {
            images << p.xy.x() << ' ' << p.xy.y() << ' ';
            if (p.HasPoint3D())
                images << p.point3D_id + 1 << ' ';  // COLMAP ids start at 1
            else
                images << "-1 ";
        }
        images << '\n';
    }

    std::ofstream points(folder / "points3D.txt");
    points << std::setprecision(17);
    points << "# 3D point list with one line of data per point:\n"
           << "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
           << "# Number of points: " << ids.size() << ", mean track length: " << MeanTrackLength() << "\n";
    for (const Point3DId id : ids) {
        const Point3D& p = points3D_.at(id);
        points << id + 1 << ' ' << p.xyz.x() << ' ' << p.xyz.y() << ' ' << p.xyz.z() << ' ' << int(p.color[0]) << ' '
               << int(p.color[1]) << ' ' << int(p.color[2]) << ' ' << MeanReprojectionError(p);
        for (const Observation& obs : p.track) points << ' ' << images_[obs.image].id << ' ' << obs.point2D;
        points << '\n';
    }
    images.close();
    points.close();
    return images.good() && points.good();
}

double TriangulationAngle(const Vec3& center1, const Vec3& center2, const Vec3& xyz) {
    const Vec3 ray1 = xyz - center1, ray2 = xyz - center2;
    const double denominator = ray1.norm() * ray2.norm();
    if (denominator == 0.0) return 0.0;
    const double angle = std::acos(std::clamp(ray1.dot(ray2) / denominator, -1.0, 1.0));
    // both an acute angle (a far point) and an obtuse one (a point between the cameras) are unstable
    return std::min(angle, M_PI - angle);
}

}  // namespace sfm
}  // namespace kuma_lio
