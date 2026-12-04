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

#include "gp_ba.h"

#include <glog/logging.h>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

namespace kuma_lio {
namespace {
constexpr int kPose = 6;  // (R, p) per frame
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat9 = Eigen::Matrix<double, 9, 9>;

// Voxel-SLAM Bf_var: covariance of a point's contribution to the moments (pp^T upper six, p)
void AddPointCov(const Vec3& p, const Mat3& var, Mat9* cov) {
    Eigen::Matrix<double, 6, 3> B;
    B << 2 * p.x(), 0, 0, p.y(), p.x(), 0, p.z(), 0, p.x(), 0, 2 * p.y(), 0, 0, p.z(), p.y(), 0, 0, 2 * p.z();
    const Eigen::Matrix<double, 6, 3> BV = B * var;
    cov->block<6, 6>(0, 0).noalias() += BV * B.transpose();
    cov->block<6, 3>(0, 6) += BV;
    cov->block<3, 6>(6, 0) += BV.transpose();
    cov->block<3, 3>(6, 6) += var;
}

// Voxel-SLAM plane_update (as OctoMap PlaneCovariance): (normal, center) covariance from the moment covariance
Mat6 PlaneCovariance(const Vec3& center, const Mat3& U, const Vec3& eig, int n, const Mat9& point_cov) {
    const double inv_n = 1.0 / n;
    Eigen::Matrix<double, 3, 9> dn_ds = Eigen::Matrix<double, 3, 9>::Zero();
    for (int k = 1; k < 3; ++k) {
        const Mat3 uk_n = U.col(k) * U.col(0).transpose();
        Eigen::Matrix<double, 1, 9> df;
        df.head<6>() << uk_n(0, 0), uk_n(1, 0) + uk_n(0, 1), uk_n(2, 0) + uk_n(0, 2), uk_n(1, 1),
            uk_n(1, 2) + uk_n(2, 1), uk_n(2, 2);
        df.tail<3>() = -(U.col(k).dot(center) * U.col(0) + U.col(0).dot(center) * U.col(k)).transpose();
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

GpBA::GpBA(const GpBaParam& param) : param_(param) {
    CHECK_GE(param_.win_size, 2);
    CHECK_GT(param_.voxel_size, 0.0);
    CHECK_GE(param_.max_layer, 0);
    CHECK_GT(param_.min_points, 0);
    CHECK_GT(param_.max_iter, 0);
}

GpBA::~GpBA() = default;

// ---------------------------------------------------------------------------------------------------------------
// map

GpBA::Root& GpBA::RootAt(const Vec3& pw, bool* created) {
    const VOXEL_LOCATION loc(pw, param_.voxel_size);
    Root& root = map_[loc];
    *created = !root.node;
    if (*created) {
        root.node = std::make_unique<Node>();
        root.node->center = (Vec3(loc.x, loc.y, loc.z) + Vec3::Constant(0.5)) * param_.voxel_size;
        root.node->quarter = param_.voxel_size / 4.0;
    }
    return root;
}

GpBA::Node* GpBA::Child(Node* node, const Vec3& pw) {
    int xyz[3];
    for (int k = 0; k < 3; ++k) xyz[k] = pw[k] > node->center[k] ? 1 : 0;
    std::unique_ptr<Node>& leaf = node->leaves[4 * xyz[0] + 2 * xyz[1] + xyz[2]];
    if (!leaf) {
        leaf = std::make_unique<Node>();
        leaf->layer = node->layer + 1;
        for (int k = 0; k < 3; ++k) leaf->center[k] = node->center[k] + (2 * xyz[k] - 1) * node->quarter;
        leaf->quarter = node->quarter / 2.0;
    }
    return leaf.get();
}

// Voxel-SLAM allocate / push: down to the leaf, into the slot of frame `id`
void GpBA::PushWindow(Node* node, int id, const BaPoint& body, const Vec3& pw, const Mat3& var_w) const {
    while (!node->leaf) node = Child(node, pw);
    if (node->win.empty() || node->win.back().id != id) {
        node->win.emplace_back();
        node->win.back().id = id;
    }
    Slot& slot = node->win.back();
    slot.clu.Push(body.p);
    AddPointCov(pw, var_w, &slot.cov);
    if (node->layer < param_.max_layer) slot.pts.push_back(body);
}

// Voxel-SLAM allocate_fix / push_fix (world point, world covariance)
void GpBA::PushFix(Node* node, const BaPoint& world) const {
    while (!node->leaf) node = Child(node, world.p);
    node->fix.Push(world.p);
    AddPointCov(world.p, world.var, &node->fix_cov);
    if (node->layer < param_.max_layer) node->fix_pts.push_back(world);
}

// Voxel-SLAM recut: a leaf is judged on all its points at the current poses; a non-planar leaf above max_layer is cut
// and its fixed and window points go to its children. Returns whether the subtree holds window points.
bool GpBA::Recut(Node* node) const {
    if (!node->leaf) {
        bool any = false;
        for (auto& leaf : node->leaves)
            if (leaf) any = Recut(leaf.get()) || any;
        return any;
    }
    const int base = frames_.empty() ? 0 : frames_.front().id;
    PointCluster total = node->fix, tr;
    Mat9 cov = node->fix_cov;
    for (const Slot& s : node->win) {
        const BaPose& x = frames_[s.id - base].x;
        tr.Transform(s.clu, x.R, x.p);
        total += tr;
        cov += s.cov;
    }
    node->is_plane = false;
    if (total.N < param_.min_points) return !node->win.empty();
    const Eigen::SelfAdjointEigenSolver<Mat3> saes(total.Cov());
    node->eig = saes.eigenvalues();
    if (Planar(node->eig)) {
        node->is_plane = true;
        node->plane_center = total.Mean();
        node->plane_normal = saes.eigenvectors().col(0);
        node->plane_var = PlaneCovariance(node->plane_center, saes.eigenvectors(), node->eig, total.N, cov);
        return !node->win.empty();
    }
    if (node->layer >= param_.max_layer) return !node->win.empty();
    // cut: fixed points and window points (at the current poses) to the children
    node->leaf = false;
    for (const BaPoint& pv : node->fix_pts) PushFix(node, pv);
    for (const Slot& s : node->win) {
        const BaPose& x = frames_[s.id - base].x;
        for (const BaPoint& pt : s.pts) {
            const Vec3 pw = x.R * pt.p + x.p;
            PushWindow(node, s.id, pt, pw, x.R * pt.var * x.R.transpose() + param_.pose_var * Mat3::Identity());
        }
    }
    node->fix = PointCluster();
    node->fix_cov.setZero();
    std::vector<BaPoint>().swap(node->fix_pts);
    std::vector<Slot>().swap(node->win);
    return Recut(node);
}

// Voxel-SLAM margi: the slot of the leaving frame becomes fixed points while the node holds fewer than max_fix_points
void GpBA::Marginalize(Node* node, const Frame& frame) const {
    if (!node->leaf) {
        for (auto& leaf : node->leaves)
            if (leaf) Marginalize(leaf.get(), frame);
        return;
    }
    if (node->win.empty() || node->win.front().id != frame.id) return;
    const Slot& s = node->win.front();
    if (node->fix.N < param_.max_fix_points) {
        PointCluster world;
        world.Transform(s.clu, frame.x.R, frame.x.p);
        node->fix += world;
        node->fix_cov += s.cov;
        if (node->layer < param_.max_layer) {
            for (const BaPoint& pt : s.pts)
                node->fix_pts.push_back({frame.x.R * pt.p + frame.x.p, frame.x.R * pt.var * frame.x.R.transpose() +
                                                                          param_.pose_var * Mat3::Identity()});
        }
    }
    node->win.erase(node->win.begin());
}

void GpBA::CollectPlanes(const Node* node, std::vector<const Node*>* planes) const {
    if (node->leaf) {
        if (node->is_plane) planes->push_back(node);
        return;
    }
    for (const auto& leaf : node->leaves)
        if (leaf) CollectPlanes(leaf.get(), planes);
}

void GpBA::Refit(const std::vector<Root*>& roots) {
    const int n = static_cast<int>(roots.size());
#pragma omp parallel for num_threads(param_.num_threads) schedule(dynamic, 16) if (n > 64)
    for (int i = 0; i < n; ++i) {
        Root& root = *roots[i];
        root.active = Recut(root.node.get());
        root.planes.clear();
        CollectPlanes(root.node.get(), &root.planes);
        root.touched = false;
    }
}

void GpBA::InitMap(const std::vector<Vec3>& points, double var) {
    std::vector<Root*> roots;
    for (const Vec3& p : points) {
        bool created;
        Root& root = RootAt(p, &created);
        PushFix(root.node.get(), {p, var * Mat3::Identity()});
        if (!root.touched) {
            root.touched = true;
            roots.push_back(&root);
        }
    }
    Refit(roots);
    LOG(INFO) << "GpBA: map seeded with " << points.size() << " points, " << map_.size() << " voxels";
}

void GpBA::AddFrame(int64_t time_ns, const BaPose& pose, std::vector<BaPoint> points, bool optimize) {
    Frame frame;
    frame.id = frames_.empty() ? 0 : frames_.back().id + 1;
    frame.time_ns = time_ns;
    frame.x = pose;
    frame.points = std::move(points);
    frames_.push_back(std::move(frame));
    const Frame& cur = frames_.back();

    // cut_voxel: the frame into the map right away
    std::vector<Root*> touched;
    for (const BaPoint& pt : cur.points) {
        const Vec3 pw = cur.x.R * pt.p + cur.x.p;
        bool created;
        Root& root = RootAt(pw, &created);
        PushWindow(root.node.get(), cur.id, pt, pw,
                   cur.x.R * pt.var * cur.x.R.transpose() + param_.pose_var * Mat3::Identity());
        if (!root.touched) {
            root.touched = true;
            touched.push_back(&root);
        }
        if (!root.active) {
            root.active = true;
            active_.push_back(&root);
        }
    }
    // recut of the touched voxels, then the BA over the planes of every voxel the window sees
    Refit(touched);
    if (optimize && frames_.size() >= 2) {
        BuildFactors();
        if (!factors_.empty()) Optimize();
    }
    if (static_cast<int>(frames_.size()) >= param_.win_size) {
        for (Root* root : active_) Marginalize(root->node.get(), frames_.front());
        frames_.pop_front();
    }
    // plane_update at the optimized poses, for the next frame's matches
    Refit(active_);
    std::vector<Root*> still;
    for (Root* root : active_)
        if (root->active) still.push_back(root);
    active_.swap(still);
}

bool GpBA::MatchRoot(const VOXEL_LOCATION& loc, const Vec3& p, BaHit* hit) const {
    const auto it = map_.find(loc);
    if (it == map_.end() || it->second.planes.empty()) return false;
    const Node* best = nullptr;
    double best_dist = 0.0;
    for (const Node* pl : it->second.planes) {
        const double s = pl->plane_normal.dot(p - pl->plane_center);
        if (!best || std::abs(s) < std::abs(best_dist)) {
            best = pl;
            best_dist = s;
        }
    }
    if (std::abs(best_dist) >= param_.max_dist) return false;
    hit->normal = best->plane_normal;
    hit->d = -best->plane_normal.dot(best->plane_center);
    Eigen::Matrix<double, 1, 6> J;
    J << (p - best->plane_center).transpose(), -best->plane_normal.transpose();
    hit->plane_sigma = std::max(static_cast<double>(J * best->plane_var * J.transpose()), 0.0);
    return true;
}

bool GpBA::Query(const Vec3& p, BaHit* hit) const {
    const VOXEL_LOCATION loc(p, param_.voxel_size);
    if (MatchRoot(loc, p, hit)) return true;
    const Vec3 rel = p / param_.voxel_size - Vec3(loc.x, loc.y, loc.z);  // in [0, 1)
    VOXEL_LOCATION near = loc;
    if (rel[0] > 0.75) near.x++; else if (rel[0] < 0.25) near.x--;
    if (rel[1] > 0.75) near.y++; else if (rel[1] < 0.25) near.y--;
    if (rel[2] > 0.75) near.z++; else if (rel[2] < 0.25) near.z--;
    if (near == loc) return false;
    return MatchRoot(near, p, hit);
}

// ---------------------------------------------------------------------------------------------------------------
// BA

// Voxel-SLAM tras_opt: plane leaves with window points and lambda_0 / lambda_1 <= ba_plane_ratio
void GpBA::BuildFactors() {
    const int W = static_cast<int>(frames_.size());
    const int base = frames_.front().id;
    factors_.clear();
    std::vector<const Node*> planes;
    for (const Root* root : active_)
        for (const Node* node : root->planes)
            if (!node->win.empty() && node->eig[0] <= param_.ba_plane_ratio * node->eig[1]) planes.push_back(node);
    factors_.resize(planes.size());
    for (size_t k = 0; k < planes.size(); ++k) {
        factors_[k].fix = planes[k]->fix;
        factors_[k].clus.resize(W);
        for (const Slot& s : planes[k]->win) factors_[k].clus[s.id - base] = s.clu;
    }
}

// Voxel-SLAM LidarFactor::acc_evaluate2 (as LocalBA::EvaluateLidar): the cost of a plane is the smallest eigenvalue
// of the covariance of all its points, with its closed-form gradient and Hessian over the window poses (R, p).
double GpBA::EvaluateLidar(const PoseVec& xs, Eigen::MatrixXd* hess, Eigen::VectorXd* jact) const {
    const int W = static_cast<int>(xs.size());
    const int F = static_cast<int>(factors_.size());
    std::vector<double> lambda0(F);
    std::vector<double> NNs(hess ? F : 0);
    Eigen::aligned_vector<Mat3> ukukTs(hess ? F : 0), umumTs(hess ? F : 0);
    Eigen::aligned_vector<Eigen::Matrix<double, 3, 6>> Auks(hess ? F * W : 0);
    Eigen::aligned_vector<Vec3> viRiTuks(hess ? F * W : 0);
    Eigen::aligned_vector<Mat3> viRiTukukTs(hess ? F * W : 0);
    Eigen::aligned_vector<Eigen::Matrix<double, 6, 1>> jjts(hess ? F * W : 0);
    Eigen::aligned_vector<Eigen::Matrix<double, 6, 6>> Hdiags(hess ? F * W : 0);
    for (int k = 0; k < F; ++k) {
        const Factor& factor = factors_[k];
        PointCluster tr_clu;
        PointCluster total = factor.fix;
        for (int i = 0; i < W; ++i) {
            if (factor.clus[i].N == 0) continue;
            tr_clu.Transform(factor.clus[i], xs[i].R, xs[i].p);
            total += tr_clu;
        }
        const double NN = total.N;
        const Vec3 vBar = total.v / NN;
        const Eigen::SelfAdjointEigenSolver<Mat3> saes(total.P / NN - vBar * vBar.transpose());
        const Vec3 lmbd = saes.eigenvalues();
        lambda0[k] = lmbd[0];
        if (!hess) continue;

        const Mat3 U = saes.eigenvectors();
        const Vec3 uk = U.col(0);
        const Mat3 ukukT = uk * uk.transpose();
        Mat3 umumT = Mat3::Zero();
        for (int i = 1; i < 3; ++i) umumT += 2.0 / (lmbd[0] - lmbd[i]) * U.col(i) * U.col(i).transpose();
        NNs[k] = NN;
        ukukTs[k] = ukukT;
        umumTs[k] = umumT;

        for (int i = 0; i < W; ++i) {
            if (factor.clus[i].N == 0) continue;
            const Mat3& Pi = factor.clus[i].P;
            const Vec3& vi = factor.clus[i].v;
            const Mat3& Ri = xs[i].R;
            const double ni = factor.clus[i].N;
            Vec3& viRiTuk = viRiTuks[k * W + i];
            Mat3& viRiTukukT = viRiTukukTs[k * W + i];
            Eigen::Matrix<double, 3, 6>& Auk = Auks[k * W + i];

            const Mat3 vihat = Hat(vi);
            const Vec3 RiTuk = Ri.transpose() * uk;
            const Mat3 RiTukhat = Hat(RiTuk);
            const Vec3 PiRiTuk = Pi * RiTuk;
            viRiTuk = vihat * RiTuk;
            viRiTukukT = viRiTuk * uk.transpose();

            const Vec3 ti_v = xs[i].p - vBar;
            const double ukTti_v = uk.dot(ti_v);
            const Mat3 combo1 = Hat(PiRiTuk) + vihat * ukTti_v;
            const Vec3 combo2 = Ri * vi + ni * ti_v;
            Auk.block<3, 3>(0, 0) = (Ri * Pi + ti_v * vi.transpose()) * RiTukhat - Ri * combo1;
            Auk.block<3, 3>(0, 3) = combo2 * uk.transpose() + combo2.dot(uk) * Mat3::Identity();
            Auk /= NN;

            const Eigen::Matrix<double, 6, 1> jjt = Auk.transpose() * uk;
            jjts[k * W + i] = jjt;

            const Mat3 HRt = 2.0 / NN * (1.0 - ni / NN) * viRiTukukT;
            Eigen::Matrix<double, 6, 6> Hb = Auk.transpose() * umumT * Auk;
            Hb.block<3, 3>(0, 0) += 2.0 / NN * (combo1 - RiTukhat * Pi) * RiTukhat -
                                    2.0 / NN / NN * viRiTuk * viRiTuk.transpose() - 0.5 * Hat(jjt.head<3>());
            Hb.block<3, 3>(0, 3) += HRt;
            Hb.block<3, 3>(3, 0) += HRt.transpose();
            Hb.block<3, 3>(3, 3) += 2.0 / NN * (ni - ni * ni / NN) * ukukT;
            Hdiags[k * W + i] = Hb;
        }
    }
    double residual = 0.0;
    for (int k = 0; k < F; ++k) residual += lambda0[k];
    if (!hess) return residual;

    for (int i = 0; i < W; ++i) {
        for (int j = i; j < W; ++j) {
            Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
            if (i == j) {
                Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
                for (int k = 0; k < F; ++k) {
                    if (factors_[k].clus[i].N == 0) continue;
                    g += jjts[k * W + i];
                    H += Hdiags[k * W + i];
                }
                jact->segment<6>(kPose * i) += g;
            } else {
                for (int k = 0; k < F; ++k) {
                    const Factor& f = factors_[k];
                    if (f.clus[i].N == 0 || f.clus[j].N == 0) continue;
                    const double NN = NNs[k];
                    const double ni = f.clus[i].N;
                    const double nj = f.clus[j].N;
                    Eigen::Matrix<double, 6, 6> Hb = Auks[k * W + i].transpose() * umumTs[k] * Auks[k * W + j];
                    Hb.block<3, 3>(0, 0) += -2.0 / NN / NN * viRiTuks[k * W + i] * viRiTuks[k * W + j].transpose();
                    Hb.block<3, 3>(0, 3) += -2.0 * nj / NN / NN * viRiTukukTs[k * W + i];
                    Hb.block<3, 3>(3, 0) += -2.0 * ni / NN / NN * viRiTukukTs[k * W + j].transpose();
                    Hb.block<3, 3>(3, 3) += -2.0 * ni * nj / NN / NN * ukukTs[k];
                    H += Hb;
                }
            }
            hess->block<6, 6>(kPose * i, kPose * j) += H;
            if (j != i) hess->block<6, 6>(kPose * j, kPose * i) += H.transpose();
        }
    }
    return residual;
}

// Voxel-SLAM damping_iter: Levenberg-Marquardt, the oldest pose held fixed.
void GpBA::Optimize() {
    const int W = static_cast<int>(frames_.size());
    const int n = kPose * W;
    PoseVec xs(W), xs_temp(W);
    for (int i = 0; i < W; ++i) xs[i] = frames_[i].x;

    double u = 0.01, v = 2;
    Eigen::MatrixXd Hess(n, n), D = Eigen::MatrixXd::Zero(n, n);
    Eigen::VectorXd JacT(n), dxi(n);
    double residual0 = 0.0, residual1 = 0.0, residual2 = 0.0;
    bool calc_hess = true;
    for (int iter = 0; iter < param_.max_iter; ++iter) {
        if (calc_hess) {
            Hess.setZero();
            JacT.setZero();
            residual1 = EvaluateLidar(xs, &Hess, &JacT);
            if (iter == 0) residual0 = residual1;
            Hess.topRows(kPose).setZero();
            Hess.leftCols(kPose).setZero();
            Hess.block<kPose, kPose>(0, 0).setIdentity();
            JacT.head(kPose).setZero();
        }
        D.diagonal() = Hess.diagonal();
        dxi = (Hess + u * D).ldlt().solve(-JacT);
        for (int j = 0; j < W; ++j) {
            xs_temp[j].R = xs[j].R * ExpMat(Vec3(dxi.segment<3>(kPose * j)));
            xs_temp[j].p = xs[j].p + dxi.segment<3>(kPose * j + 3);
        }
        const double q1 = 0.5 * dxi.dot(u * D * dxi - JacT);
        residual2 = EvaluateLidar(xs_temp, nullptr, nullptr);
        double q = residual1 - residual2;
        if (q > 0) {
            xs = xs_temp;
            q = q / q1;
            v = 2;
            q = 1 - std::pow(2 * q - 1, 3);
            u *= (q < 1.0 / 3 ? 1.0 / 3 : q);
            calc_hess = true;
        } else {
            u = u * v;
            v = 2 * v;
            calc_hess = false;
        }
        if (std::abs((residual1 - residual2) / residual1) < 1e-6) break;
    }
    const double moved = (xs.back().p - frames_.back().x.p).norm();
    for (int i = 0; i < W; ++i) frames_[i].x = xs[i];
    LOG(INFO) << "GpBA: frame " << frames_.back().id << " planes " << factors_.size() << " cost " << residual0 << " -> " << std::min(residual1, residual2) << " moved " << moved
              << " voxels " << map_.size();
}

}  // namespace kuma_lio
