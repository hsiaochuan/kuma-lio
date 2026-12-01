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

OctoMap::Root::Root(int max_layer) : layers(max_layer + 1) {
    for (int layer = 0, nodes = 1; layer <= max_layer; ++layer, nodes *= 8) layers[layer].resize(nodes);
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

void OctoMap::Insert(const std::vector<Vec3>& points) {
    // cut_voxel: every point into the pending list of its root voxel
    std::vector<Root*> touched;
    for (const Vec3& p : points) {
        const VOXEL_LOCATION loc(p, param_.root_voxel);
        std::unique_ptr<Root>& root = map_[loc];
        if (!root) {
            root = std::make_unique<Root>(param_.max_layer);
            Node& node = root->layers[0][0];
            node.center = (Vec3(loc.x, loc.y, loc.z) + Vec3::Constant(0.5)) * param_.root_voxel;
            node.quarter = param_.root_voxel / 4.0;
        }
        root->layers[0][0].pending.push_back(p);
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
        RefitRoot(root);
        root->touched = false;
    }
}

void OctoMap::RefitRoot(Root* root) const {
    root->planes.clear();
    std::vector<std::vector<char>> reachable(param_.max_layer + 1);
    for (int layer = 0; layer <= param_.max_layer; ++layer)
        reachable[layer].assign(root->layers[layer].size(), false);
    reachable[0][0] = true;

    // The former recursive pre-order traversal is equivalent to this
    // level-major pass because nodes only pass pending points downward.
    for (int layer = 0; layer <= param_.max_layer; ++layer) {
        std::vector<Node>& nodes = root->layers[layer];
        for (int node_idx = 0; node_idx < static_cast<int>(nodes.size()); ++node_idx) {
            Node& node = nodes[node_idx];
            if (!reachable[layer][node_idx] || !node.exists) continue;

            // OCTO_TREE::recut: too few points, wait; pending points remain.
            if (static_cast<int>(node.pending.size()) + node.n < param_.min_points) continue;
            for (const Vec3& p : node.pending) {
                node.sum += p;
                node.sum_ppt += p * p.transpose();
            }
            node.n += static_cast<int>(node.pending.size());
            const Vec3 center = node.sum / node.n;
            const Mat3 cov = node.sum_ppt / node.n - center * center.transpose();
            const Eigen::SelfAdjointEigenSolver<Mat3> saes(cov);
            const Vec3 eig = saes.eigenvalues();
            if (eig[1] >= param_.planar_ratio * eig[0] || eig[0] < param_.planar_eig) {
                root->planes.push_back(Plane{center, saes.eigenvectors().col(0).normalized()});
                std::vector<Vec3>().swap(node.pending);
                continue;
            }
            if (layer == param_.max_layer) {
                std::vector<Vec3>().swap(node.pending);
                continue;
            }

            // A non-planar node distributes only its new points. Existing
            // children are all made reachable, as in the former recursion.
            for (const Vec3& p : node.pending) {
                int xyz[3];
                for (int k = 0; k < 3; ++k) xyz[k] = p[k] > node.center[k] ? 1 : 0;
                const int octant = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
                Node& child = root->layers[layer + 1][8 * node_idx + octant];
                if (!child.exists) {
                    child.exists = true;
                    for (int k = 0; k < 3; ++k)
                        child.center[k] = node.center[k] + (2 * xyz[k] - 1) * node.quarter;
                    child.quarter = node.quarter / 2.0;
                }
                child.pending.push_back(p);
            }
            std::vector<Vec3>().swap(node.pending);
            for (int octant = 0; octant < 8; ++octant) {
                const int child_idx = 8 * node_idx + octant;
                if (root->layers[layer + 1][child_idx].exists) reachable[layer + 1][child_idx] = true;
            }
        }
    }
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
