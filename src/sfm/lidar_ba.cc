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

#include "sfm/lidar_ba.h"

#include <glog/logging.h>
#include <omp.h>

#include <algorithm>
#include <sstream>

#include "cameras/cameras.h"
#include "sfm/cost_functions.h"

namespace kuma_lio {
namespace sfm {

namespace {

struct PlaneMatch {
    Point3DId id = kNoPoint3D;
    Vec3 point, normal;
};

std::vector<PlaneMatch> MatchPlanes(const Reconstruction& rec, const LidarMap& map, double max_dist) {
    const std::vector<Point3DId> ids = rec.Point3DIds();
    std::vector<PlaneMatch> matches(ids.size());
#pragma omp parallel for schedule(dynamic, 256)
    for (size_t i = 0; i < ids.size(); ++i)
        if (map.FindPlane(rec.GetPoint3D(ids[i]).xyz, max_dist, &matches[i].point, &matches[i].normal))
            matches[i].id = ids[i];
    matches.erase(std::remove_if(matches.begin(), matches.end(),
                                 [](const PlaneMatch& m) { return m.id == kNoPoint3D; }),
                  matches.end());
    return matches;
}

}  // namespace

CameraParamGroups GetParamGroups(const CamModel& camera) {
    CameraParamGroups groups;
    std::istringstream names(camera.params_info());  // "fx, fy, cx, cy, k1, ..."
    std::string name;
    for (int i = 0; std::getline(names >> std::ws, name, ','); ++i) {
        if (name == "f" || name == "fx" || name == "fy")
            groups.focal.push_back(i);
        else if (name == "cx" || name == "cy")
            groups.principal_point.push_back(i);
        else if (name == "w" || name == "h")
            groups.size.push_back(i);
        else
            groups.extra.push_back(i);
    }
    CHECK_EQ(groups.focal.size() + groups.principal_point.size() + groups.size.size() + groups.extra.size(),
             camera.params().size());
    return groups;
}

void LidarBundleAdjust(const LidarBaOptions& options, const LidarMap& map, Reconstruction* reconstruction) {
    Reconstruction& recon = *reconstruction;
    recon.FilterNegativeDepth();

    const std::vector<PlaneMatch> planes = MatchPlanes(recon, map, options.max_correspondence_distance);
    LOG(INFO) << planes.size() << " / " << recon.NumPoints3D() << " points have a plane of the map";

    // The parameters are copies, written back after the optimization.
    struct PoseParam {
        Eigen::Quaterniond q;
        Vec3 t;
    };
    std::vector<PoseParam> poses(recon.images().size());
    const std::vector<Point3DId> point_ids = recon.Point3DIds();
    std::unordered_map<Point3DId, size_t> point_index;
    std::vector<Vec3> points(point_ids.size());
    for (size_t i = 0; i < point_ids.size(); ++i) {
        point_index.emplace(point_ids[i], i);
        points[i] = recon.GetPoint3D(point_ids[i]).xyz;
    }
    std::vector<double> camera = recon.camera().params();

    ceres::CauchyLoss reproj_loss(options.reproj_loss_scale);
    ceres::HuberLoss plane_loss(options.plane_loss_scale);
    ceres::Problem::Options problem_options;
    problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem problem(problem_options);

    std::vector<size_t> used;  // images with an observation
    for (size_t i = 0; i < poses.size(); ++i) {
        const Image& image = recon.images()[i];
        poses[i] = {image.rotation(), image.translation()};
        if (image.num_points3D == 0) continue;
        used.push_back(i);
        for (const Point2D& p : image.points2D) {
            if (!p.HasPoint3D()) continue;
            ceres::CostFunction* cost = CreateReprojectionError(recon.camera().model_id(), p.xy);
            CHECK(cost != nullptr) << "camera model not supported by the bundle adjustment: "
                                   << recon.camera().model_name();
            problem.AddResidualBlock(cost, &reproj_loss, poses[i].q.coeffs().data(), poses[i].t.data(),
                                     points[point_index.at(p.point3D_id)].data(), camera.data());
        }
        problem.SetParameterization(poses[i].q.coeffs().data(), new ceres::EigenQuaternionParameterization);
    }
    if (used.empty()) {
        LOG(WARNING) << "no observation, the bundle adjustment is skipped";
        return;
    }
    for (const PlaneMatch& m : planes)
        problem.AddResidualBlock(PointToPlaneError::Create(m.point, m.normal, options.plane_sigma), &plane_loss,
                                 points[point_index.at(m.id)].data());

    const CameraParamGroups groups = GetParamGroups(recon.camera());
    std::vector<int> constant = groups.size;
    if (!options.refine_focal_length) constant.insert(constant.end(), groups.focal.begin(), groups.focal.end());
    if (!options.refine_principal_point)
        constant.insert(constant.end(), groups.principal_point.begin(), groups.principal_point.end());
    if (!options.refine_extra_params) constant.insert(constant.end(), groups.extra.begin(), groups.extra.end());
    if (constant.size() == camera.size())
        problem.SetParameterBlockConstant(camera.data());
    else if (!constant.empty())
        problem.SetParameterization(camera.data(),
                                    new ceres::SubsetParameterization(static_cast<int>(camera.size()), constant));

    if (planes.size() < static_cast<size_t>(options.min_num_planes)) {
        // The first camera, and the largest component of the second one's translation relative to it.
        LOG(WARNING) << "only " << planes.size() << " points have a plane of the map: two cameras fix the gauge";
        PoseParam& first = poses[used[0]];
        problem.SetParameterBlockConstant(first.q.coeffs().data());
        problem.SetParameterBlockConstant(first.t.data());
        for (size_t k = 1; k < used.size(); ++k) {
            PoseParam& second = poses[used[k]];
            const Vec3 baseline = first.t - first.q * (second.q.conjugate() * second.t);
            int axis = 0;
            if (baseline.cwiseAbs().maxCoeff(&axis) < 1e-9) continue;
            problem.SetParameterization(second.t.data(), new ceres::SubsetParameterization(3, {axis}));
            break;
        }
    }

    ceres::Solver::Options solver;
    solver.max_num_iterations = options.max_num_iterations;
    solver.function_tolerance = 0.0;
    solver.gradient_tolerance = 1e-4;
    solver.parameter_tolerance = 0.0;
    solver.max_linear_solver_iterations = 200;
    solver.max_num_consecutive_invalid_steps = 10;
    solver.logging_type = ceres::SILENT;
    // COLMAP's thresholds on the number of images: dense, sparse direct, then iterative
    if (used.size() <= 50) {
        solver.linear_solver_type = ceres::DENSE_SCHUR;
    } else if (used.size() <= 1000 && solver.sparse_linear_algebra_library_type != ceres::NO_SPARSE) {
        solver.linear_solver_type = ceres::SPARSE_SCHUR;
    } else {
        solver.linear_solver_type = ceres::ITERATIVE_SCHUR;
        solver.preconditioner_type = ceres::SCHUR_JACOBI;
    }
    solver.num_threads = omp_get_max_threads();

    ceres::Solver::Summary summary;
    ceres::Solve(solver, &problem, &summary);
    CHECK(summary.IsSolutionUsable()) << summary.FullReport();
    LOG(INFO) << "bundle adjustment: " << used.size() << " images, " << points.size() << " points, "
              << summary.num_residuals_reduced << " residuals, " << summary.iterations.size() << " iterations, cost "
              << summary.initial_cost << " -> " << summary.final_cost << ", " << summary.total_time_in_seconds << " s";

    for (const size_t i : used) recon.SetCamFromWorld(static_cast<uint32_t>(i), poses[i].q, poses[i].t);
    for (size_t i = 0; i < points.size(); ++i) recon.SetPoint3DPosition(point_ids[i], points[i]);
    recon.SetCamera(CreateCamera(recon.camera().model_name(), recon.camera().w(), recon.camera().h(), camera));
}

}  // namespace sfm
}  // namespace kuma_lio
