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

#include <Eigen/Eigenvalues>
#include <cmath>

namespace kuma_lio {

void OctoMap::Insert(const std::vector<Vec3>& points) {
    // cut_voxel: every point into the pending list of its root voxel
    std::vector<Root*> touched;
    for (const Vec3& p : points) {
        const VOXEL_LOCATION loc(p, param_.root_voxel);
        std::unique_ptr<Root>& root = map_[loc];
        if (!root) {
            root = std::make_unique<Root>();
            root->node.center = (Vec3(loc.x, loc.y, loc.z) + Vec3::Constant(0.5)) * param_.root_voxel;
            root->node.quarter = param_.root_voxel / 4.0;
        }
        root->node.pending.push_back(p);
        if (!root->touched) {
            root->touched = true;
            touched.push_back(root.get());
        }
    }
    // refit the touched roots: their plane lists are rebuilt from the whole tree
    const int n = static_cast<int>(touched.size());
#pragma omp parallel for num_threads(param_.num_threads) schedule(dynamic, 16) if (n > 64)
    for (int i = 0; i < n; ++i) {
        Root* root = touched[i];
        root->planes.clear();
        Recut(&root->node, 0, &root->planes);
        root->touched = false;
    }
}

void OctoMap::Recut(Node* node, int layer, std::vector<Plane>* planes) const {
    // OCTO_TREE::recut: too few points, wait (the pending ones stay)
    if (static_cast<int>(node->pending.size()) + node->n < param_.min_points) return;
    // calc_eigen: absorb the new points into the running statistics
    for (const Vec3& p : node->pending) {
        node->sum += p;
        node->sum_ppt += p * p.transpose();
    }
    node->n += static_cast<int>(node->pending.size());
    const Vec3 c = node->sum / node->n;
    const Mat3 cov = node->sum_ppt / node->n - c * c.transpose();
    const Eigen::SelfAdjointEigenSolver<Mat3> saes(cov);
    const Vec3 eig = saes.eigenvalues();
    if (eig[1] >= param_.planar_ratio * eig[0] || eig[0] < param_.planar_eig) {
        planes->push_back(Plane{c, saes.eigenvectors().col(0).normalized()});
        std::vector<Vec3>().swap(node->pending);
        return;
    }
    if (layer == param_.max_layer) {
        std::vector<Vec3>().swap(node->pending);
        return;
    }
    // not a plane: the new points go to the children, and every existing child is visited
    for (const Vec3& p : node->pending) {
        int xyz[3];
        for (int k = 0; k < 3; ++k) xyz[k] = p[k] > node->center[k] ? 1 : 0;
        std::unique_ptr<Node>& leaf = node->leaves[4 * xyz[0] + 2 * xyz[1] + xyz[2]];
        if (!leaf) {
            leaf = std::make_unique<Node>();
            for (int k = 0; k < 3; ++k) leaf->center[k] = node->center[k] + (2 * xyz[k] - 1) * node->quarter;
            leaf->quarter = node->quarter / 2.0;
        }
        leaf->pending.push_back(p);
    }
    std::vector<Vec3>().swap(node->pending);
    for (std::unique_ptr<Node>& leaf : node->leaves)
        if (leaf) Recut(leaf.get(), layer + 1, planes);
}

bool OctoMap::MatchRoot(const VOXEL_LOCATION& loc, const Vec3& p, Vec3* normal, double* d, double* dist) const {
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
    *normal = best->normal;
    *d = -best->normal.dot(best->center);
    *dist = best_dist;
    return true;
}

bool OctoMap::Query(const Vec3& p, Vec3* normal, double* d, double* dist) const {
    const VOXEL_LOCATION loc(p, param_.root_voxel);
    if (MatchRoot(loc, p, normal, d, dist)) return true;
    // the neighbour across every near face at once (CTE-MLO's second try)
    const Vec3 rel = p / param_.root_voxel - Vec3(loc.x, loc.y, loc.z);  // in [0, 1)
    VOXEL_LOCATION near = loc;
    if (rel[0] > 0.75) near.x++; else if (rel[0] < 0.25) near.x--;
    if (rel[1] > 0.75) near.y++; else if (rel[1] < 0.25) near.y--;
    if (rel[2] > 0.75) near.z++; else if (rel[2] < 0.25) near.z--;
    if (near == loc) return false;
    return MatchRoot(near, p, normal, d, dist);
}

}  // namespace kuma_lio
