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
#include "time_profiler.h"
#include "timer.h"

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
    CHECK_LE(param_.max_layer, 3);
    CHECK_GT(param_.min_points, 0);
    CHECK_GT(param_.planar_ratio, 0.0);
    CHECK_GE(param_.near_cells, 3);
    CHECK_GT(param_.near_radius, 0.0);
    CHECK_GT(param_.near_fit_dist, 0.0);
    CHECK_GT(param_.max_iter, 0);
}

GpBA::~GpBA() = default;

// ---------------------------------------------------------------------------------------------------------------
// map

int GpBA::CellIndex(const Vec3& pw, const VOXEL_LOCATION& loc) const {
    const int n = 1 << param_.max_layer;
    const Vec3 corner(loc.x * param_.voxel_size, loc.y * param_.voxel_size, loc.z * param_.voxel_size);
    const Eigen::Vector3i c = ((pw - corner) * (n / param_.voxel_size)).cast<int>().cwiseMax(0).cwiseMin(n - 1);
    return (c.x() << (2 * param_.max_layer)) | (c.y() << param_.max_layer) | c.z();
}

GpBA::Cell& GpBA::CellAt(const Vec3& pw, Root** root_out, int* index) {
    const VOXEL_LOCATION loc(pw, param_.voxel_size);
    const int idx = CellIndex(pw, loc);
    Root& root = map_[loc];
    root.dirty = true;
    if (!root.active) {
        root.active = true;
        active_.push_back(&root);
    }
    std::vector<Cell>& cells = root.cells;
    if (root.slot.empty()) root.slot.assign(1 << (3 * param_.max_layer), -1);
    if (root.slot[idx] < 0) {
        root.slot[idx] = static_cast<int16_t>(cells.size());
        cells.emplace_back();
        root.cell_cov.emplace_back(Mat9::Zero());
        cells.back().idx = idx;
    }
    const auto cell = cells.begin() + root.slot[idx];
    if (root_out) *root_out = &root;
    if (index) *index = static_cast<int>(cell - cells.begin());
    return *cell;
}

// The layers top down: a node is judged only when its parent held min_points or more and was not planar
// (Voxel-SLAM recut), a planar node is a plane, and a plane holding window points is a BA factor (Voxel-SLAM
// tras_opt). The cells' body-frame clusters are summed per node and window frame first, so a frame is moved to the
// world once per node; the plane covariance is gathered for the planes only. Each cell's world mean is kept for
// MatchNear.
void GpBA::RefitRoot(Root* root_ptr, Scratch* sc) const {
    const int W = static_cast<int>(frames_.size());
    const int base = frames_.empty() ? 0 : frames_.front().id;
    const int L = param_.max_layer;
    const int num_cells = 1 << (3 * L);
    Root& root = *root_ptr;
    std::vector<Cell>& cells = root.cells;

    std::vector<PointCluster>& node_fix = sc->node_fix;
    std::vector<PointCluster>& node_win = sc->node_win;
    std::vector<char>& split = sc->split;
    std::vector<char>& touched = sc->touched;
    node_fix.resize(num_cells);
    if (static_cast<int>(node_win.size()) < num_cells * W) node_win.resize(num_cells * W);
    split.assign((L + 1) * num_cells, 0);
    touched.resize(num_cells);

    root.active = std::any_of(cells.begin(), cells.end(), [](const Cell& c) { return !c.win.empty(); });
    root.planes.clear();
    root.factors.clear();
    PointCluster tr;
    for (Cell& cell : cells) {
        cell.in_plane = false;
        PointCluster all = cell.fix;
        for (const Cluster& c : cell.win) {
            const Frame& f = frames_[c.id - base];
            tr.Transform(c.clu, f.x.R, f.x.p);
            all += tr;
        }
        cell.num = all.N;
        cell.mean = all.N > 0 ? all.Mean() : Vec3::Zero();
    }
    for (int layer = 0; layer <= L; ++layer) {
        const int num_nodes = 1 << (3 * layer);
        std::fill(touched.begin(), touched.begin() + num_nodes, 0);
        bool any = false;
        for (Cell& cell : cells) {
            if (layer > 0 && !split[(layer - 1) * num_cells + NodeOf(cell.idx, layer - 1)]) continue;
            const int n = NodeOf(cell.idx, layer);
            cell.leaf = layer * num_cells + n;
            if (!touched[n]) {
                touched[n] = 1;
                any = true;
                node_fix[n] = PointCluster();
                std::fill(node_win.begin() + n * W, node_win.begin() + (n + 1) * W, PointCluster());
            }
            node_fix[n] += cell.fix;
            for (const Cluster& c : cell.win) node_win[n * W + c.id - base] += c.clu;
        }
        if (!any) break;
        for (int n = 0; n < num_nodes; ++n) {
            if (!touched[n]) continue;
            PointCluster total = node_fix[n];
            for (int i = 0; i < W; ++i) {
                const PointCluster& clu = node_win[n * W + i];
                if (clu.N == 0) continue;
                tr.Transform(clu, frames_[i].x.R, frames_[i].x.p);
                total += tr;
            }
            if (total.N < param_.min_points) continue;
            const Eigen::SelfAdjointEigenSolver<Mat3> saes(total.Cov());
            const Vec3 eig = saes.eigenvalues();
            const int leaf = layer * num_cells + n;
            if (!Planar(eig)) {
                if (layer < L) split[leaf] = 1;
                continue;
            }
            Mat9 cov = Mat9::Zero();
            for (size_t k = 0; k < cells.size(); ++k) {
                if (cells[k].leaf != leaf) continue;
                cov += root.cell_cov[k];
                cells[k].in_plane = true;
            }
            Plane plane;
            plane.layer = layer;
            plane.node = n;
            plane.center = total.Mean();
            plane.normal = saes.eigenvectors().col(0);
            plane.var = PlaneCovariance(plane.center, saes.eigenvectors(), eig, total.N, cov);
            root.planes.push_back(plane);
            if (total.N > node_fix[n].N) {
                Factor factor;
                factor.layer = layer;
                factor.fix = node_fix[n];
                factor.clus.assign(node_win.begin() + n * W, node_win.begin() + (n + 1) * W);
                root.factors.push_back(std::move(factor));
            }
        }
    }
    if (!root.active) {
        std::vector<Factor>().swap(root.factors);
        root.planes.shrink_to_fit();
    }
}

// refit the (dirty) active roots, empty their cells that hold more than clear_points points and belong to no plane,
// then drop the roots without window points from active_
void GpBA::Refit(bool dirty_only) {
    const int n = static_cast<int>(active_.size());
    int cleared = 0;
#pragma omp parallel num_threads(param_.num_threads) if (n > 64) reduction(+ : cleared)
    {
        Scratch scratch;
#pragma omp for schedule(dynamic, 16)
        for (int i = 0; i < n; ++i) {
            Root& root = *active_[i];
            if (dirty_only && !root.dirty) continue;
            RefitRoot(&root, &scratch);
            root.dirty = false;
            if (param_.clear_points <= 0) continue;
            std::vector<Cell>& cells = root.cells;
            size_t keep = 0;
            for (size_t k = 0; k < cells.size(); ++k) {
                int num = cells[k].fix.N;
                for (const Cluster& c : cells[k].win) num += c.clu.N;
                if (!cells[k].in_plane && num > param_.clear_points) {
                    ++cleared;
                    continue;
                }
                if (keep != k) {
                    cells[keep] = std::move(cells[k]);
                    root.cell_cov[keep] = root.cell_cov[k];
                }
                ++keep;
            }
            cells.resize(keep);
            root.cell_cov.resize(keep);
            std::fill(root.slot.begin(), root.slot.end(), -1);
            for (size_t k = 0; k < cells.size(); ++k) root.slot[cells[k].idx] = static_cast<int16_t>(k);
            root.active = std::any_of(cells.begin(), cells.end(), [](const Cell& c) { return !c.win.empty(); });
        }
    }
    cleared_ += cleared;
    std::vector<Root*> still;
    for (Root* root : active_)
        if (root->active) still.push_back(root);
    active_.swap(still);
}

// Voxel-SLAM margi: the cluster of the leaving frame becomes fixed points while the cell is under its share of
// max_fix_points; a dropped cluster leaves the cell covariance
void GpBA::Marginalize(const Frame& frame) {
    const int n = static_cast<int>(active_.size());
    const int L = param_.max_layer;
    const int num_cells = 1 << (3 * L);
#pragma omp parallel for num_threads(param_.num_threads) schedule(dynamic, 16) if (n > 64)
    for (int r = 0; r < n; ++r) {
        std::vector<Cell>& cells = active_[r]->cells;
        PointCluster world;
        for (size_t k = 0; k < cells.size(); ++k) {
            Cell& cell = cells[k];
            if (cell.win.empty() || cell.win.front().id != frame.id) continue;
            // max_fix_points per plane, spread evenly over the cells of its node
            const int cells_in_node = 1 << (3 * (L - cell.leaf / num_cells));
            if (cell.fix.N * cells_in_node < param_.max_fix_points) {
                world.Transform(cell.win.front().clu, frame.x.R, frame.x.p);
                cell.fix += world;
            } else {
                active_[r]->cell_cov[k] -= cell.win_cov.front();
            }
            cell.win.erase(cell.win.begin());
            cell.win_cov.erase(cell.win_cov.begin());
            if (cell.win.empty()) {
                std::vector<Cluster>().swap(cell.win);
                decltype(cell.win_cov)().swap(cell.win_cov);
            }
        }
    }
}

void GpBA::InitMap(const std::vector<Vec3>& points, double var) {
    for (const Vec3& p : points) {
        Root* root;
        int k;
        Cell& cell = CellAt(p, &root, &k);
        cell.fix.Push(p);
        AddPointCov(p, var * Mat3::Identity(), &root->cell_cov[k]);
    }
    Refit(false);
    LOG(INFO) << "GpBA: map seeded with " << points.size() << " points, " << map_.size() << " voxels";
}

void GpBA::AddFrame(int64_t time_ns, const BaPose& pose, std::vector<BaPoint> points, bool optimize) {
    InsertFrame(time_ns, pose, std::move(points), optimize);
    Solve();
    FinishFrame();
}

void GpBA::InsertFrame(int64_t time_ns, const BaPose& pose, std::vector<BaPoint> points, bool optimize) {
    Frame frame;
    frame.id = frames_.empty() ? 0 : frames_.back().id + 1;
    frame.time_ns = time_ns;
    frame.x = pose;
    frame.points = std::move(points);
    frames_.push_back(std::move(frame));
    const Frame& cur = frames_.back();
    Timer t_part;
    // cut_voxel: the frame into its cells right away
    std::vector<std::pair<Root*, int>> fresh;  // the cells this frame opened a cluster in
    for (const BaPoint& pt : cur.points) {
        const Vec3 pw = cur.x.R * pt.p + cur.x.p;
        Root* root;
        int k;
        Cell& cell = CellAt(pw, &root, &k);
        if (cell.win.empty() || cell.win.back().id != cur.id) {
            cell.win.emplace_back();
            cell.win.back().id = cur.id;
            cell.win_cov.emplace_back(Mat9::Zero());
            fresh.emplace_back(root, k);
        }
        cell.win.back().clu.Push(pt.p);
        AddPointCov(pw, cur.x.R * pt.var * cur.x.R.transpose() + param_.pose_var * Mat3::Identity(),
                    &cell.win_cov.back());
    }
    for (const auto& rc : fresh) rc.first->cell_cov[rc.second] += rc.first->cells[rc.second].win_cov.back();
    TimeProfiler& prof = TimeProfiler::Instance();
    prof.Add("ba/1_insert", t_part.ElapsedMiniSeconds(true));
    // refit of the touched voxels, then the BA over the planes of every voxel the window sees
    Refit(true);
    prof.Add("ba/2_refit_touched", t_part.ElapsedMiniSeconds(true));
    solve_ = optimize && frames_.size() >= 2;
    if (solve_) {
        BuildFactors();
        prof.Add("ba/3_factors", t_part.ElapsedMiniSeconds(true));
    }
}

void GpBA::Solve() {
    if (!solve_) return;
    Timer t_part;
    if (!factors_.empty()) Optimize();
    TimeProfiler::Instance().Add("ba/4_optimize", t_part.ElapsedMiniSeconds(true));
}

void GpBA::FinishFrame() {
    TimeProfiler& prof = TimeProfiler::Instance();
    Timer t_part;
    if (static_cast<int>(frames_.size()) >= param_.win_size) {
        Marginalize(frames_.front());
        frames_.pop_front();
        prof.Add("ba/5_marginalize", t_part.ElapsedMiniSeconds(true));
    }
    // plane_update at the optimized poses, for the next frame's matches
    Refit(false);
    prof.Add("ba/2_refit_all", t_part.ElapsedMiniSeconds(true));
}

bool GpBA::MatchRoot(const VOXEL_LOCATION& loc, const Vec3& p, BaHit* hit) const {
    const auto it = map_.find(loc);
    if (it == map_.end() || it->second.planes.empty()) {
        hit->miss = it == map_.end() ? 1 : 2;
        return false;
    }
    // only the planes whose node holds the point (in a neighbour root: the cell nearest to it)
    const int idx = CellIndex(p, loc);
    const Plane* best = nullptr;
    double best_dist = 0.0;
    for (const Plane& pl : it->second.planes) {
        if (NodeOf(idx, pl.layer) != pl.node) continue;
        const double s = pl.normal.dot(p - pl.center);
        if (!best || std::abs(s) < std::abs(best_dist)) {
            best = &pl;
            best_dist = s;
        }
    }
    if (!best) {
        hit->miss = 2;
        return false;
    }
    if (std::abs(best_dist) >= param_.max_dist) {
        hit->miss = 3;
        return false;
    }
    hit->miss = 0;
    hit->normal = best->normal;
    hit->d = -best->normal.dot(best->center);
    Eigen::Matrix<double, 1, 6> J;
    J << (p - best->center).transpose(), -best->normal.transpose();
    hit->plane_sigma = std::max(static_cast<double>(J * best->var * J.transpose()), 0.0);
    return true;
}

// The near_cells cell means nearest to p (its own cell and the 26 around it, within near_radius), a plane through
// them by least squares; kept when every mean is within near_fit_dist of it and they are not on a line
bool GpBA::MatchNear(const Vec3& p, BaHit* hit) const {
    constexpr int kMaxNear = 16;
    constexpr double kMinSpread = 0.05 * 0.05;  // [m^2] second eigenvalue of the means: not on a line
    const int K = std::min(param_.near_cells, kMaxNear);
    const double cell_size = param_.voxel_size / (1 << param_.max_layer);
    const double r2 = param_.near_radius * param_.near_radius;
    const Vec3 g = (p / cell_size).array().floor();
    std::array<std::pair<double, const Vec3*>, kMaxNear> best;
    int num = 0;
    for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dz = -1; dz <= 1; ++dz) {
                const Vec3 center = (g + Vec3(dx + 0.5, dy + 0.5, dz + 0.5)) * cell_size;
                const VOXEL_LOCATION loc(center, param_.voxel_size);
                const auto it = map_.find(loc);
                if (it == map_.end() || it->second.slot.empty()) continue;
                const int k = it->second.slot[CellIndex(center, loc)];
                if (k < 0) continue;
                const Cell& cell = it->second.cells[k];
                if (cell.num == 0) continue;
                const double d2 = (cell.mean - p).squaredNorm();
                if (d2 > r2) continue;
                if (num == K && d2 >= best[K - 1].first) continue;
                int i = num < K ? num++ : K - 1;
                for (; i > 0 && best[i - 1].first > d2; --i) best[i] = best[i - 1];
                best[i] = {d2, &cell.mean};
            }
    if (num < K) return false;
    Vec3 c = Vec3::Zero();
    for (int i = 0; i < K; ++i) c += *best[i].second;
    c /= K;
    Mat3 C = Mat3::Zero();
    for (int i = 0; i < K; ++i) C += (*best[i].second - c) * (*best[i].second - c).transpose();
    C /= K;
    const Eigen::SelfAdjointEigenSolver<Mat3> saes(C);
    if (saes.eigenvalues()[1] < kMinSpread) return false;
    const Vec3 n = saes.eigenvectors().col(0);
    for (int i = 0; i < K; ++i)
        if (std::abs(n.dot(*best[i].second - c)) >= param_.near_fit_dist) return false;
    if (std::abs(n.dot(p - c)) >= param_.max_dist) return false;
    hit->miss = 0;
    hit->normal = n;
    hit->d = -n.dot(c);
    hit->plane_sigma = 0.0;
    hit->near = true;
    return true;
}

bool GpBA::Query(const Vec3& p, BaHit* hit) const {
    const VOXEL_LOCATION loc(p, param_.voxel_size);
    if (MatchRoot(loc, p, hit)) return true;
    const int miss = hit->miss;
    const Vec3 rel = p / param_.voxel_size - Vec3(loc.x, loc.y, loc.z);
    VOXEL_LOCATION near = loc;
    if (rel[0] > 0.75) near.x++; else if (rel[0] < 0.25) near.x--;
    if (rel[1] > 0.75) near.y++; else if (rel[1] < 0.25) near.y--;
    if (rel[2] > 0.75) near.z++; else if (rel[2] < 0.25) near.z--;
    if (!(near == loc)) {
        if (MatchRoot(near, p, hit)) return true;
        hit->miss = std::max(miss, hit->miss);
    } else {
        hit->miss = miss;
    }
    return MatchNear(p, hit);
}

// ---------------------------------------------------------------------------------------------------------------
// BA

void GpBA::BuildFactors() {
    const int W = static_cast<int>(frames_.size());
    factors_.clear();
    for (Root* root : active_) {
        for (Factor& f : root->factors) {
            f.clus.resize(W);
            factors_.push_back(&f);
        }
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
        const Factor& factor = *factors_[k];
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
                    if (factors_[k]->clus[i].N == 0) continue;
                    g += jjts[k * W + i];
                    H += Hdiags[k * W + i];
                }
                jact->segment<6>(kPose * i) += g;
            } else {
                for (int k = 0; k < F; ++k) {
                    const Factor& f = *factors_[k];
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
    // degenerate directions of the free poses (Hessian eigenvalue below degen_eig) get no update (Zhang et al.,
    // "On degeneracy of optimization-based state estimation problems", ICRA 2016: solution remapping)
    const int m = n - kPose;
    Eigen::MatrixXd keep;  // projector onto the well-constrained directions, when any is degenerate
    int degen = 0;
    Eigen::MatrixXd Hess(n, n), D = Eigen::MatrixXd::Zero(n, n);
    Eigen::VectorXd JacT(n), dxi(n);
    double residual0 = 0.0, residual1 = 0.0, residual2 = 0.0;
    bool calc_hess = true;
    int lm_iters = 0;
    for (int iter = 0; iter < param_.max_iter; ++iter) {
        ++lm_iters;
        if (calc_hess) {
            Hess.setZero();
            JacT.setZero();
            residual1 = EvaluateLidar(xs, &Hess, &JacT);
            if (iter == 0) residual0 = residual1;
            Hess.topRows(kPose).setZero();
            Hess.leftCols(kPose).setZero();
            Hess.block<kPose, kPose>(0, 0).setIdentity();
            JacT.head(kPose).setZero();
            if (param_.degen_eig > 0.0) {
                const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Hess.bottomRightCorner(m, m));
                int k = 0;
                while (k < m && es.eigenvalues()(k) < param_.degen_eig) ++k;
                if (k > 0) {
                    const Eigen::MatrixXd good = es.eigenvectors().rightCols(m - k);
                    keep = good * good.transpose();
                }
                if (iter == 0) degen = k;
                if (k == 0) keep.resize(0, 0);
            }
        }
        D.diagonal() = Hess.diagonal();
        dxi = (Hess + u * D).ldlt().solve(-JacT);
        if (keep.size() > 0) dxi.tail(m) = keep * dxi.tail(m);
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
    TimeProfiler::Instance().Add("ba/4_lm_iterations", lm_iters);  // a count, not ms
    const double moved = (xs.back().p - frames_.back().x.p).norm();
    for (int i = 0; i < W; ++i) frames_[i].x = xs[i];
    int by_layer[3] = {0, 0, 0};
    for (const Factor* f : factors_) ++by_layer[std::min(f->layer, 2)];
    LOG(INFO) << "GpBA: frame " << frames_.back().id << " planes " << factors_.size() << " (" << by_layer[0] << "/" << by_layer[1] << "/" << by_layer[2] << ") cost " << residual0 << " -> " << std::min(residual1, residual2) << " moved " << moved
              << " voxels " << map_.size() << " cleared " << cleared_ << " degenerate " << degen;
}

}  // namespace kuma_lio
