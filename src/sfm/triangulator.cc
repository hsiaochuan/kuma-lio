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

#include "sfm/triangulator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

namespace kuma_lio {
namespace sfm {

namespace {
constexpr double kDeg = M_PI / 180.0;

// RANSAC trials after which, with probability `confidence`, one minimal sample (2 observations) had no outlier.
size_t NumTrials(size_t num_inliers, size_t num_samples) {
    constexpr double kConfidence = 0.9999;
    constexpr double kMultiplier = 3.0;
    const double inlier_ratio = static_cast<double>(num_inliers) / static_cast<double>(num_samples);
    const double prob_outlier = 1.0 - inlier_ratio * inlier_ratio;
    if (prob_outlier <= 0.0) return 1;
    if (prob_outlier == 1.0) return std::numeric_limits<size_t>::max();
    return static_cast<size_t>(std::ceil(std::log(1.0 - kConfidence) / std::log(prob_outlier) * kMultiplier));
}

// [rad]
double AngularError(const Reconstruction& recon, const Observation& obs, const Vec3& xyz) {
    const Vec3 ray = recon.images()[obs.image].CamFromWorld(xyz).normalized();
    return std::acos(std::clamp(recon.GetPoint2D(obs).ray.dot(ray), -1.0, 1.0));
}

// Linear triangulation; false if it lies behind a camera or no two rays are min_angle [rad] apart.
bool Triangulate(const Reconstruction& recon, const std::vector<Observation>& observations, double min_angle,
                 Vec3* xyz) {
    Vec4 X;
    if (observations.size() == 2 && IsSpherical(recon.camera().model_id())) {
        Eigen::Matrix<double, 6, 4> A;
        for (int i = 0; i < 2; ++i) {
            const Mat34& P = recon.images()[observations[i].image].ProjectionMatrix();
            const Vec3& ray = recon.GetPoint2D(observations[i]).ray;
            A.middleRows<3>(3 * i) = P - ray * (ray.transpose() * P);
        }
        X = Eigen::JacobiSVD<Eigen::Matrix<double, 6, 4>>(A, Eigen::ComputeFullV).matrixV().col(3);
    } else if (observations.size() == 2) {
        Mat4 A;
        for (int i = 0; i < 2; ++i) {
            const Mat34& P = recon.images()[observations[i].image].ProjectionMatrix();
            const Vec2 xy = recon.GetPoint2D(observations[i]).ray.hnormalized();
            A.row(2 * i) = xy.x() * P.row(2) - P.row(0);
            A.row(2 * i + 1) = xy.y() * P.row(2) - P.row(1);
        }
        X = Eigen::JacobiSVD<Mat4>(A, Eigen::ComputeFullV).matrixV().col(3);
    } else {
        Mat4 A = Mat4::Zero();
        for (const Observation& obs : observations) {
            const Mat34& P = recon.images()[obs.image].ProjectionMatrix();
            const Vec3& ray = recon.GetPoint2D(obs).ray;
            const Mat34 term = P - ray * (ray.transpose() * P);
            A += term.transpose() * term;
        }
        const Eigen::SelfAdjointEigenSolver<Mat4> solver(A);
        if (solver.info() != Eigen::Success) return false;
        X = solver.eigenvectors().col(0);
    }
    if (X.w() == 0.0) return false;
    *xyz = X.hnormalized();

    for (const Observation& obs : observations)
        if (!recon.HasPositiveDepth(obs, *xyz)) return false;
    for (size_t i = 1; i < observations.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            if (TriangulationAngle(recon.images()[observations[i].image].center(),
                                   recon.images()[observations[j].image].center(), *xyz) >= min_angle)
                return true;
    return false;
}

// LO-RANSAC over the pairs of observations, with an angular residual.  False without a point that two observations
// agree on.
bool EstimatePoint(const TriangulatorOptions& options, const Reconstruction& recon,
                   const std::vector<Observation>& observations, Vec3* xyz, std::vector<char>* inliers) {
    constexpr size_t kExhaustiveSamplingThreshold = 15;  // try all the pairs up to this number of observations
    constexpr size_t kMaxNumTrials = 10000;
    constexpr int kMaxNumLocalTrials = 10;
    const double max_error = options.create_max_angle_error * kDeg;
    const double min_angle = options.min_angle * kDeg;
    const size_t n = observations.size();

    struct Support {
        size_t num_inliers = 0;
        double residual_sum = std::numeric_limits<double>::max();
        bool BetterThan(const Support& other) const {
            return num_inliers > other.num_inliers ||
                   (num_inliers == other.num_inliers && residual_sum < other.residual_sum);
        }
    };
    auto evaluate = [&](const Vec3& point, std::vector<double>* errors) {
        Support support;
        support.residual_sum = 0.0;
        errors->resize(n);
        for (size_t i = 0; i < n; ++i) {
            const double error = (*errors)[i] = AngularError(recon, observations[i], point);
            if (error > max_error) continue;
            ++support.num_inliers;
            support.residual_sum += error * error;
        }
        return support;
    };

    Support best;
    std::vector<double> errors, best_errors;
    size_t num_trials = 0;
    size_t max_num_trials = kMaxNumTrials;
    bool done = false;
    for (size_t i = 0; i < n && !done; ++i)
        for (size_t j = i + 1; j < n && !done; ++j, ++num_trials) {
            if (num_trials >= kMaxNumTrials) {
                done = true;
                break;
            }
            Vec3 point;
            if (!Triangulate(recon, {observations[i], observations[j]}, min_angle, &point)) continue;
            const Support support = evaluate(point, &errors);
            if (support.BetterThan(best)) {
                best = support;
                *xyz = point;
                best_errors = errors;
                // local optimization: triangulate again from all the inliers while their number grows
                for (int k = 0; k < kMaxNumLocalTrials && best.num_inliers > 2; ++k) {
                    std::vector<Observation> inlier_observations;
                    for (size_t s = 0; s < n; ++s)
                        if (best_errors[s] <= max_error) inlier_observations.push_back(observations[s]);
                    const size_t prev_num_inliers = best.num_inliers;
                    if (!Triangulate(recon, inlier_observations, min_angle, &point)) break;
                    const Support local = evaluate(point, &errors);
                    if (local.BetterThan(best)) {
                        best = local;
                        *xyz = point;
                        best_errors = errors;
                    }
                    if (best.num_inliers <= prev_num_inliers) break;
                }
                max_num_trials = NumTrials(best.num_inliers, n);
            }
            if (n > kExhaustiveSamplingThreshold && num_trials >= max_num_trials) done = true;
        }
    if (best.num_inliers < 2) return false;
    inliers->resize(n);
    for (size_t i = 0; i < n; ++i) (*inliers)[i] = best_errors[i] <= max_error;
    return true;
}

size_t Create(const TriangulatorOptions& options, std::vector<Observation> observations, Reconstruction& recon) {
    constexpr size_t kMinNumRemaining = 3;
    size_t num_created = 0;
    while (true) {
        observations.erase(std::remove_if(observations.begin(), observations.end(),
                                          [&](const Observation& obs) {
                                              const Point2D& p = recon.GetPoint2D(obs);
                                              return p.HasPoint3D() || !p.HasRay();
                                          }),
                           observations.end());
        if (observations.size() < 2) break;
        if (observations.size() == 2 && options.ignore_two_view_tracks &&
            recon.graph().IsTwoViewObservation(observations[0]))
            break;
        Vec3 xyz;
        std::vector<char> inliers;
        if (!EstimatePoint(options, recon, observations, &xyz, &inliers)) break;
        Track track;
        for (size_t i = 0; i < observations.size(); ++i)
            if (inliers[i]) track.push_back(observations[i]);
        recon.AddPoint3D(xyz, track);
        num_created += track.size();
        // the outliers may be another point
        if (observations.size() - track.size() < kMinNumRemaining) break;
    }
    return num_created;
}

size_t Continue(double max_angle_error, const Observation& ref, const std::vector<Observation>& matches,
                Reconstruction& recon) {
    const Point2D& ref_point2D = recon.GetPoint2D(ref);
    if (ref_point2D.HasPoint3D() || !ref_point2D.HasRay()) return 0;
    double best_error = std::numeric_limits<double>::max();
    Point3DId best_id = kNoPoint3D;
    for (const Observation& match : matches) {
        const Point3DId id = recon.GetPoint2D(match).point3D_id;
        if (id == kNoPoint3D) continue;
        const double error = AngularError(recon, ref, recon.GetPoint3D(id).xyz);
        if (error < best_error) {
            best_error = error;
            best_id = id;
        }
    }
    if (best_id == kNoPoint3D || best_error > max_angle_error * kDeg) return 0;
    recon.AddObservation(best_id, ref);
    return 1;
}

size_t Complete(const TriangulatorOptions& options, Point3DId id, Reconstruction& recon) {
    const double max_squared_error = options.complete_max_reproj_error * options.complete_max_reproj_error;
    const Vec3 xyz = recon.GetPoint3D(id).xyz;
    size_t num_completed = 0;
    Track queue = recon.GetPoint3D(id).track, next;
    for (int transitivity = 1; transitivity <= options.complete_max_transitivity && !queue.empty(); ++transitivity) {
        next.clear();
        for (auto it = queue.rbegin(); it != queue.rend(); ++it)
            for (const auto& corr : recon.graph().Find(*it)) {
                const Observation obs{corr.image, corr.point2D};
                if (recon.GetPoint2D(obs).HasPoint3D() || recon.SquaredReprojectionError(obs, xyz) > max_squared_error)
                    continue;
                recon.AddObservation(id, obs);
                next.push_back(obs);
                ++num_completed;
            }
        std::swap(queue, next);
    }
    return num_completed;
}

// merge_trials: the pairs of points already tried, they are not tried again.
size_t Merge(const TriangulatorOptions& options, Point3DId id, std::unordered_set<uint64_t>* merge_trials,
             Reconstruction& recon) {
    const double max_squared_error = options.merge_max_reproj_error * options.merge_max_reproj_error;
    // The point that `id` merges into with one of its matching points, kNoPoint3D if none fits.
    auto merge_once = [&](Point3DId id1) -> Point3DId {
        const Point3D& p1 = recon.GetPoint3D(id1);
        for (const Observation& obs : p1.track)
            for (const auto& corr : recon.graph().Find(obs)) {
                const Point3DId id2 = recon.GetPoint2D({corr.image, corr.point2D}).point3D_id;
                if (id2 == kNoPoint3D || id2 == id1) continue;
                const uint64_t trial = static_cast<uint64_t>(std::min(id1, id2)) << 32 | std::max(id1, id2);
                if (!merge_trials->insert(trial).second) continue;
                const Point3D& p2 = recon.GetPoint3D(id2);
                const double n1 = static_cast<double>(p1.track.size()), n2 = static_cast<double>(p2.track.size());
                const Vec3 xyz = (n1 * p1.xyz + n2 * p2.xyz) / (n1 + n2);
                auto fits = [&](const Observation& o) {
                    return recon.SquaredReprojectionError(o, xyz) <= max_squared_error;
                };
                if (std::all_of(p1.track.begin(), p1.track.end(), fits) &&
                    std::all_of(p2.track.begin(), p2.track.end(), fits))
                    return recon.MergePoints3D(id1, id2);
            }
        return kNoPoint3D;
    };
    size_t num_merged = 0;
    for (Point3DId merged = merge_once(id); merged != kNoPoint3D; merged = merge_once(merged))
        num_merged = recon.GetPoint3D(merged).track.size();
    return num_merged;
}

}  // namespace

size_t TriangulateImage(const TriangulatorOptions& options, uint32_t image, Reconstruction* reconstruction) {
    Reconstruction& recon = *reconstruction;
    size_t num_tris = 0;
    std::vector<Observation> observations;
    const uint32_t num_points2D = static_cast<uint32_t>(recon.images()[image].points2D.size());
    for (uint32_t k = 0; k < num_points2D; ++k) {
        const Observation ref{image, k};
        observations.clear();
        bool triangulated = false;
        for (const auto& corr : recon.graph().Find(ref)) {
            observations.push_back({corr.image, corr.point2D});
            triangulated = triangulated || recon.GetPoint2D(observations.back()).HasPoint3D();
        }
        if (observations.empty()) continue;
        if (triangulated) num_tris += Continue(options.continue_max_angle_error, ref, observations, recon);
        observations.push_back(ref);
        num_tris += Create(options, observations, recon);
    }
    return num_tris;
}

size_t Retriangulate(const TriangulatorOptions& options, std::vector<int>* num_retrials,
                     Reconstruction* reconstruction) {
    Reconstruction& recon = *reconstruction;
    size_t num_tris = 0;
    const auto& pairs = recon.graph().pairs();
    num_retrials->resize(pairs.size(), 0);
    for (uint32_t pair = 0; pair < pairs.size(); ++pair) {
        if (pairs[pair].num_matches == 0) continue;
        const double ratio = static_cast<double>(recon.NumTriangulatedMatches(pair)) / pairs[pair].num_matches;
        if (ratio >= options.re_min_ratio || (*num_retrials)[pair] >= options.re_max_trials) continue;
        ++(*num_retrials)[pair];
        for (const auto& match : recon.graph().MatchesOfPair(pair)) {
            const Observation obs1{pairs[pair].image1, match.first}, obs2{pairs[pair].image2, match.second};
            const bool has1 = recon.GetPoint2D(obs1).HasPoint3D(), has2 = recon.GetPoint2D(obs2).HasPoint3D();
            if (has1 && has2) continue;  // the same point, or two that merging here would likely destroy
            if (has1)
                num_tris += Continue(options.re_max_angle_error, obs2, {obs1}, recon);
            else if (has2)
                num_tris += Continue(options.re_max_angle_error, obs1, {obs2}, recon);
            else
                num_tris += Create(options, {obs1, obs2}, recon);
        }
    }
    return num_tris;
}

size_t CompleteAllTracks(const TriangulatorOptions& options, Reconstruction* reconstruction) {
    Reconstruction& recon = *reconstruction;
    size_t num_completed = 0;
    for (const Point3DId id : recon.Point3DIds()) num_completed += Complete(options, id, recon);
    return num_completed;
}

size_t MergeAllTracks(const TriangulatorOptions& options, Reconstruction* reconstruction) {
    Reconstruction& recon = *reconstruction;
    std::unordered_set<uint64_t> merge_trials;  // pairs of points already tried
    size_t num_merged = 0;
    for (const Point3DId id : recon.Point3DIds())
        if (recon.ExistsPoint3D(id)) num_merged += Merge(options, id, &merge_trials, recon);
    return num_merged;
}

}  // namespace sfm
}  // namespace kuma_lio
