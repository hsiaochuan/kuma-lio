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

#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Geometry>

#include "cameras/camera_base.h"
#include "eigen_type.h"

namespace kuma_lio {
namespace sfm {

using Point3DId = uint32_t;
constexpr Point3DId kNoPoint3D = std::numeric_limits<Point3DId>::max();

// A keypoint of an image; `image` indexes Reconstruction::images(), `point2D` its points2D.
struct Observation {
    uint32_t image = 0;
    uint32_t point2D = 0;
};
using Track = std::vector<Observation>;

struct Point2D {
    Vec2 xy;   // [px]
    Vec3 ray;  // unit ray in the camera frame, z > 0 except for a spherical camera; NaN if the pixel has none
    Point3DId point3D_id = kNoPoint3D;
    bool HasPoint3D() const { return point3D_id != kNoPoint3D; }
    bool HasRay() const { return ray.allFinite(); }
};

struct Image {
    uint32_t id = 0;   // in the database
    std::string name;  // in the database
    std::vector<Point2D> points2D;
    size_t num_points3D = 0;  // points2D with a 3D point

    const Eigen::Quaterniond& rotation() const { return q_; }  // of cam_from_world
    const Vec3& translation() const { return t_; }
    const Vec3& center() const { return center_; }  // in the world
    Vec3 CamFromWorld(const Vec3& X) const { return R_ * X + t_; }
    const Mat34& ProjectionMatrix() const { return P_; }
    Eigen::Isometry3d CamFromWorld() const;
    void SetCamFromWorld(const Eigen::Quaterniond& q, const Vec3& t);

   private:
    Eigen::Quaterniond q_ = Eigen::Quaterniond::Identity();
    Vec3 t_ = Vec3::Zero();
    // derived from q_, t_
    Mat3 R_ = Mat3::Identity();
    Vec3 center_ = Vec3::Zero();
    Mat34 P_ = Mat34::Identity();
};

struct Point3D {
    Vec3 xyz = Vec3::Zero();
    Track track;
    Eigen::Matrix<uint8_t, 3, 1> color = Eigen::Matrix<uint8_t, 3, 1>::Zero();
};

/**
 * @brief The verified matches of all the image pairs, as a graph over the keypoints (COLMAP's CorrespondenceGraph).
 */
class CorrespondenceGraph {
   public:
    struct Correspondence {
        uint32_t image;
        uint32_t point2D;
        uint32_t pair;  // index into pairs()
    };
    struct ImagePair {
        uint32_t image1;
        uint32_t image2;
        uint32_t num_matches;
    };
    struct Range {
        const Correspondence* b;
        const Correspondence* e;
        const Correspondence* begin() const { return b; }
        const Correspondence* end() const { return e; }
        size_t size() const { return static_cast<size_t>(e - b); }
    };
    struct PairMatches {
        uint32_t image1;
        uint32_t image2;
        std::vector<std::pair<uint32_t, uint32_t>> matches;
    };

    // num_points2D: the number of keypoints of every image.  Duplicated and out of range matches are dropped.
    void Build(const std::vector<size_t>& num_points2D, std::vector<PairMatches> pairs);

    const std::vector<ImagePair>& pairs() const { return pairs_; }
    Range Find(const Observation& obs) const {
        const Node& node = nodes_[obs.image];
        return {node.corrs.data() + node.begins[obs.point2D], node.corrs.data() + node.begins[obs.point2D + 1]};
    }
    std::vector<std::pair<uint32_t, uint32_t>> MatchesOfPair(uint32_t pair) const;
    // The keypoint and its only correspondence match nothing but each other.
    bool IsTwoViewObservation(const Observation& obs) const;

   private:
    struct Node {
        std::vector<Correspondence> corrs;  // of keypoint 0, then of keypoint 1, ...
        std::vector<uint32_t> begins;       // num_points2D + 1
    };
    std::vector<Node> nodes_;
    std::vector<ImagePair> pairs_;
};

/**
 * @brief Posed images of one camera, their matches and the 3D points: COLMAP's Reconstruction together with the part
 * of its ObservationManager that the triangulator needs (triangulated matches per image pair).
 */
class Reconstruction {
   public:
    Reconstruction(CamModel::Ptr camera, std::vector<Image> images,
                   std::vector<CorrespondenceGraph::PairMatches> pairs);

    const CamModel& camera() const { return *camera_; }
    const CamModel::Ptr& camera_ptr() const { return camera_; }
    void SetCamera(CamModel::Ptr camera);  // and the ray of every keypoint
    const std::vector<Image>& images() const { return images_; }
    void SetCamFromWorld(uint32_t image, const Eigen::Quaterniond& q, const Vec3& t) {
        images_[image].SetCamFromWorld(q, t);
    }
    const CorrespondenceGraph& graph() const { return graph_; }
    uint32_t NumTriangulatedMatches(uint32_t pair) const { return num_tri_[pair]; }

    const Point2D& GetPoint2D(const Observation& obs) const { return images_[obs.image].points2D[obs.point2D]; }
    size_t NumPoints3D() const { return points3D_.size(); }
    bool ExistsPoint3D(Point3DId id) const { return points3D_.count(id) > 0; }
    const Point3D& GetPoint3D(Point3DId id) const { return points3D_.at(id); }
    std::vector<Point3DId> Point3DIds() const;  // sorted, so that every loop over the points is deterministic
    void SetPoint3DPosition(Point3DId id, const Vec3& xyz) { points3D_.at(id).xyz = xyz; }

    Point3DId AddPoint3D(const Vec3& xyz, const Track& track);
    void AddObservation(Point3DId id, const Observation& obs);
    void DeletePoint3D(Point3DId id);
    void DeleteObservation(const Observation& obs);  // with its point if only one observation would remain
    Point3DId MergePoints3D(Point3DId id1, Point3DId id2);

    // The point is in front of the camera, for a spherical camera on the side that the ray of the keypoint points to.
    bool HasPositiveDepth(const Observation& obs, const Vec3& xyz) const;
    // [px^2], the largest double if the point does not project into the image.  For a spherical camera it is the angle
    // to the ray, in pixels at the equator: pixels jump at the seam of the image and are stretched at the poles.
    double SquaredReprojectionError(const Observation& obs, const Vec3& xyz) const;

    // The filters return the number of removed observations.
    size_t FilterNegativeDepth();  // not for a spherical camera, it sees all the directions
    // Observations above max_reproj_error [px], then points without a pair of rays min_tri_angle [deg] apart.
    size_t FilterPoints3D(double max_reproj_error, double min_tri_angle);

    double MeanReprojectionError(const Point3D& point) const;  // [px] over its observations
    double MeanReprojectionError() const;                      // [px] of the above, over the points
    double MeanTrackLength() const;

    // Color every point with the mean of its observations; the images are <images_dir>/<Image::name>.
    void ExtractColors(const std::string& images_dir);

    // cameras.txt, images.txt, points3D.txt, the model format of COLMAP.  False if a file cannot be written.
    bool WriteColmapText(const std::string& dir) const;

   private:
    void SetTriangulated(const Observation& obs, bool continued);
    void ResetTriangulated(const Observation& obs, bool point_deleted);

    CamModel::Ptr camera_;
    std::vector<Image> images_;
    CorrespondenceGraph graph_;
    std::vector<uint32_t> num_tri_;  // per image pair: matches whose two keypoints observe the same point
    std::unordered_map<Point3DId, Point3D> points3D_;
    Point3DId next_id_ = 0;
};

// [rad] Angle between the rays from two centers to a point, in [0, pi / 2].
double TriangulationAngle(const Vec3& center1, const Vec3& center2, const Vec3& xyz);

}  // namespace sfm
}  // namespace kuma_lio
