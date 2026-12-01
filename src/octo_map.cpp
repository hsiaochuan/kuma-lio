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

#include "octo_map.h"

#include <glog/logging.h>

#include <Eigen/Eigenvalues>
#include <cmath>

namespace kuma_lio {
namespace {

using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat9 = Eigen::Matrix<double, 9, 9>;

// Covariance of a point's contribution to the six unique entries of pp^T
// and the three entries of p. This is the sufficient-statistics form of
// paper equations (7)-(8), also used by LocalBA.
void AddPointCov(const Vec3& p, const Mat3& var, Mat9* cov) {
    Eigen::Matrix<double, 6, 3> B;
    B << 2 * p.x(), 0, 0, p.y(), p.x(), 0, p.z(), 0, p.x(), 0, 2 * p.y(), 0, 0, p.z(), p.y(), 0, 0,
        2 * p.z();
    const Eigen::Matrix<double, 6, 3> BV = B * var;
    cov->block<6, 6>(0, 0).noalias() += BV * B.transpose();
    cov->block<6, 3>(0, 6) += BV;
    cov->block<3, 6>(6, 0) += BV.transpose();
    cov->block<3, 3>(6, 6) += var;
}

Mat6 PlaneCovariance(const Vec3& center, const Mat3& U, const Vec3& eig, int n, const Mat9& point_cov) {
    const double inv_n = 1.0 / n;
    Eigen::Matrix<double, 3, 9> dn_ds = Eigen::Matrix<double, 3, 9>::Zero();
    for (int k = 1; k < 3; ++k) {
        const Mat3 uk_n = U.col(k) * U.col(0).transpose();
        Eigen::Matrix<double, 1, 9> df;
        df.head<6>() << uk_n(0, 0), uk_n(1, 0) + uk_n(0, 1), uk_n(2, 0) + uk_n(0, 2), uk_n(1, 1),
            uk_n(1, 2) + uk_n(2, 1), uk_n(2, 2);
        df.tail<3>() =
            -(U.col(k).dot(center) * U.col(0) + U.col(0).dot(center) * U.col(k)).transpose();
        // An almost repeated eigenvalue means the normal direction is poorly
        // determined. Keep the derivative finite but correspondingly large.
        const double gap = std::min(eig[0] - eig[k], -1e-12);
        dn_ds += inv_n / gap * U.col(k) * df;
    }
    const Eigen::Matrix<double, 3, 9> normal_cov_cross = dn_ds * point_cov;
    Mat6 plane_cov = Mat6::Zero();
    plane_cov.block<3, 3>(0, 0) = normal_cov_cross * dn_ds.transpose();
    plane_cov.block<3, 3>(0, 3) = inv_n * normal_cov_cross.block<3, 3>(0, 6);
    plane_cov.block<3, 3>(3, 0) = plane_cov.block<3, 3>(0, 3).transpose();
    plane_cov.block<3, 3>(3, 3) = inv_n * inv_n * point_cov.block<3, 3>(6, 6);
    plane_cov = 0.5 * (plane_cov + plane_cov.transpose()).eval();
    if (!plane_cov.allFinite()) plane_cov = 1e6 * Mat6::Identity();
    return plane_cov;
}

}  // namespace

OctoMap::Root::Root(int max_layer) : layers(max_layer + 1) {
    for (int layer = 0, node_cnt = 1; layer <= max_layer; ++layer, node_cnt *= 8)
        layers[layer].resize(node_cnt);
    layers[0][0].exists = true;
}

OctoMap::OctoMap(const OctoMapParam& param) : param_(param) {
    CHECK_GT(param_.root_voxel, 0.0);
    CHECK_GE(param_.max_layer, 0);
    // The configured maps use depth 2 (three layers), as does LocalBA. Keep
    // complete-level storage bounded instead of silently allocating 8^N nodes.
    CHECK_LE(param_.max_layer, 3);
    CHECK_GT(param_.min_points, 0);
}

void OctoMap::Insert(const std::vector<OctoPoint>& points) {
    // cut_voxel: every point into the pending list of its root voxel
    std::vector<Root*> touched_roots;
    for (const OctoPoint& point : points) {
        const Vec3& p = point.p;
        const VOXEL_LOCATION loc(p, param_.root_voxel);
        std::unique_ptr<Root>& root = map_[loc];
        if (!root) {
            root = std::make_unique<Root>(param_.max_layer);
            Node& node = root->layers[0][0];
            node.center = (Vec3(loc.x, loc.y, loc.z) + Vec3::Constant(0.5)) * param_.root_voxel;
            node.quarter = param_.root_voxel / 4.0;
        }
        root->layers[0][0].points.push_back(point);
        if (!root->touched) {
            root->touched = true;
            touched_roots.push_back(root.get());
        }
    }
    // refit the touched roots: their plane lists are rebuilt from the whole tree
    const int N_touched = static_cast<int>(touched_roots.size());
#pragma omp parallel for num_threads(param_.num_threads) schedule(dynamic, 16) if (N_touched > 64)
    for (int i = 0; i < N_touched; ++i) {
        Root* root = touched_roots[i];
        RefitRoot(root);
        root->touched = false;
    }
}

void OctoMap::RefitRoot(Root* root) const {
    root->planes.clear();
    std::vector<std::vector<char>> reach_nodes(param_.max_layer + 1);
    for (int layer = 0; layer <= param_.max_layer; ++layer)
        reach_nodes[layer].assign(root->layers[layer].size(), false);
    reach_nodes[0][0] = true;

    // The former recursive pre-order traversal is equivalent to this
    // level-major pass because nodes only pass pending points downward.
    for (int layer = 0; layer <= param_.max_layer; ++layer) {
        std::vector<Node>& nodes = root->layers[layer];
        for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
            Node& node = nodes[i];
            if (!reach_nodes[layer][i] || !node.exists) continue;

            if (static_cast<int>(node.points.size()) + node.n < param_.min_points) continue;
            for (const OctoPoint& point : node.points) {
                node.sum += point.p;
                node.sum_ppt += point.p * point.p.transpose();
                AddPointCov(point.p, point.var, &node.point_cov);
            }
            node.n += static_cast<int>(node.points.size());
            const Vec3 center = node.sum / node.n;
            const Mat3 cov = node.sum_ppt / node.n - center * center.transpose();
            const Eigen::SelfAdjointEigenSolver<Mat3> saes(cov);
            const Vec3 eig = saes.eigenvalues();
            if (eig[1] >= param_.planar_ratio * eig[0] || eig[0] < param_.planar_eig) {
                Plane plane;
                plane.center = center;
                plane.normal = saes.eigenvectors().col(0).normalized();
                plane.var = PlaneCovariance(center, saes.eigenvectors(), eig, node.n, node.point_cov);
                root->planes.push_back(std::move(plane));
                std::vector<OctoPoint>().swap(node.points);
                continue;
            }
            if (layer == param_.max_layer) {
                std::vector<OctoPoint>().swap(node.points);
                continue;
            }

            // A non-planar node distributes only its new points. Existing
            // children are all made reachable, as in the former recursion.
            for (const OctoPoint& point : node.points) {
                const Vec3& p = point.p;
                int xyz[3];
                for (int k = 0; k < 3; ++k) xyz[k] = p[k] > node.center[k] ? 1 : 0;
                const int octant = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
                Node& child = root->layers[layer + 1][8 * i + octant];
                if (!child.exists) {
                    child.exists = true;
                    for (int k = 0; k < 3; ++k)
                        child.center[k] = node.center[k] + (2 * xyz[k] - 1) * node.quarter;
                    child.quarter = node.quarter / 2.0;
                }
                child.points.push_back(point);
            }
            std::vector<OctoPoint>().swap(node.points);
            for (int octant = 0; octant < 8; ++octant) {
                const int child_idx = 8 * i + octant;
                if (root->layers[layer + 1][child_idx].exists) reach_nodes[layer + 1][child_idx] = true;
            }
        } // for node
    } // for layer
}

bool OctoMap::MatchRoot(const VOXEL_LOCATION& loc, const Vec3& p, OctoPlaneHit* hit) const {
    const auto it = map_.find(loc);
    if (it == map_.end() || it->second->planes.empty()) return false;
    // h_share_model: the plane with the smallest |distance| among the root's planes
    const Plane* best = nullptr;
    double best_dist = 0.0;
    for (const Plane& pl : it->second->planes) {
        const double s = pl.normal.dot(p - pl.center);
        if (!best || std::abs(s) < std::abs(best_dist)) {
            best = &pl;
            best_dist = s;
        }
    }
    if (std::abs(best_dist) >= param_.max_dist) return false;
    hit->center = best->center;
    hit->normal = best->normal;
    hit->d = -best->normal.dot(best->center);
    hit->signed_dist = best_dist;
    Eigen::Matrix<double, 1, 6> J_nq;
    J_nq << (p - best->center).transpose(), -best->normal.transpose();
    hit->plane_sigma = std::max(static_cast<double>(J_nq * best->var * J_nq.transpose()), 0.0);
    return true;
}

bool OctoMap::Query(const Vec3& p, OctoPlaneHit* hit) const {
    const VOXEL_LOCATION loc(p, param_.root_voxel);
    if (MatchRoot(loc, p, hit)) return true;
    // the neighbour across every near face at once (CTE-MLO's second try)
    const Vec3 rel = p / param_.root_voxel - Vec3(loc.x, loc.y, loc.z);  // in [0, 1)
    VOXEL_LOCATION near = loc;
    if (rel[0] > 0.75) near.x++; else if (rel[0] < 0.25) near.x--;
    if (rel[1] > 0.75) near.y++; else if (rel[1] < 0.25) near.y--;
    if (rel[2] > 0.75) near.z++; else if (rel[2] < 0.25) near.z--;
    if (near == loc) return false;
    return MatchRoot(near, p, hit);
}

}  // namespace kuma_lio
