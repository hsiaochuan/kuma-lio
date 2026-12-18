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

#include "sfm/lidar_map.h"

#include <glog/logging.h>
#include <pcl/PCLPointCloud2.h>
#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

#include <Eigen/Eigenvalues>

#include "point_cluster.h"

namespace kuma_lio {
namespace sfm {

namespace {

// 21 bits per axis, z in the lowest ones: the voxels k, k + 1, k + 2 are a column along z.
uint64_t VoxelKey(const Vec3f& p, double voxel_size) {
    uint64_t key = 0;
    for (int a = 0; a < 3; ++a) {
        const int64_t cell = static_cast<int64_t>(std::floor(p[a] / voxel_size)) + (1 << 20);
        key = key << 21 | (static_cast<uint64_t>(cell) & 0x1FFFFF);
    }
    return key;
}

// The float32 field among these names, -1 if there is none.
int FieldOffset(const pcl::PCLPointCloud2& blob, const std::vector<std::string>& names) {
    for (const pcl::PCLPointField& field : blob.fields)
        if (std::find(names.begin(), names.end(), field.name) != names.end() &&
            field.datatype == pcl::PCLPointField::FLOAT32)
            return static_cast<int>(field.offset);
    return -1;
}

}  // namespace

void LidarMap::Load(const std::string& fname, double voxel_size, double normal_voxel) {
    points_.clear();
    normals_.clear();
    plane_offsets_.clear();
    bool has_normals = false;
    {
        // by content: run_merge writes a PLY under any name, "merged.pcd" by default
        char magic[3] = {};
        std::ifstream(fname, std::ios::binary).read(magic, 3);
        const bool is_ply = std::strncmp(magic, "ply", 3) == 0;
        pcl::PCLPointCloud2 blob;
        CHECK_GE(is_ply ? pcl::io::loadPLYFile(fname, blob) : pcl::io::loadPCDFile(fname, blob), 0)
            << "cannot read the point cloud " << fname;
        const int x = FieldOffset(blob, {"x"}), y = FieldOffset(blob, {"y"}), z = FieldOffset(blob, {"z"});
        CHECK(x >= 0 && y >= 0 && z >= 0) << "no float x, y, z in " << fname;
        const int nx = FieldOffset(blob, {"normal_x", "nx"}), ny = FieldOffset(blob, {"normal_y", "ny"}),
                  nz = FieldOffset(blob, {"normal_z", "nz"});
        has_normals = nx >= 0 && ny >= 0 && nz >= 0;

        const size_t num_points = static_cast<size_t>(blob.width) * blob.height;
        points_.reserve(num_points);
        if (has_normals) normals_.reserve(num_points);
        for (size_t i = 0; i < num_points; ++i) {
            const uint8_t* data = &blob.data[i * blob.point_step];
            auto read = [data](int ox, int oy, int oz) {
                Vec3f v;
                std::memcpy(&v.x(), data + ox, sizeof(float));
                std::memcpy(&v.y(), data + oy, sizeof(float));
                std::memcpy(&v.z(), data + oz, sizeof(float));
                return v;
            };
            const Vec3f p = read(x, y, z);
            if (!p.allFinite()) continue;
            points_.push_back(p);
            if (!has_normals) continue;
            const Vec3f n = read(nx, ny, nz);
            const float norm = n.norm();
            normals_.push_back(std::isfinite(norm) && norm > 1e-6f ? Vec3f(n / norm) : Vec3f(Vec3f::Zero()));
        }
    }
    CHECK(!points_.empty()) << "no point in " << fname;
    CHECK_LT(points_.size(), size_t(std::numeric_limits<int>::max()));
    LOG(INFO) << "read " << points_.size() << " points from " << fname;

    // the fit uses all the points, so it goes before the downsampling
    if (!has_normals) EstimateNormals(normal_voxel);
    if (voxel_size > 0) Downsample(voxel_size);
    const size_t num_planar = std::count_if(normals_.begin(), normals_.end(),
                                            [](const Vec3f& n) { return n.squaredNorm() > 0.5f; });
    CHECK_GT(num_planar, 0u) << "no point of " << fname << " has a normal";
    LOG(INFO) << num_planar << " / " << points_.size() << " map points have a normal ("
              << (has_normals ? "from the file" : "estimated") << ")";
}

void LidarMap::EstimateNormals(double voxel_size) {
    CHECK_GT(voxel_size, 0.0) << "the map has no normals: the voxel size of their estimation must be positive";
    constexpr int kMinNumPoints = 10;
    constexpr double kPlaneEigenRatio = 0.1;  // lambda_0 / lambda_1 of a plane is below it, as in config/ba.yaml

    const size_t num_points = points_.size();
    std::vector<std::pair<uint64_t, uint32_t>> order(num_points);
#pragma omp parallel for
    for (size_t i = 0; i < num_points; ++i) order[i] = {VoxelKey(points_[i], voxel_size), static_cast<uint32_t>(i)};
    std::sort(order.begin(), order.end());

    std::vector<uint64_t> keys;     // of the voxels, sorted
    std::vector<size_t> begins;     // of their points in `order`
    for (size_t s = 0; s < num_points; ++s)
        if (s == 0 || order[s].first != order[s - 1].first) {
            keys.push_back(order[s].first);
            begins.push_back(s);
        }
    begins.push_back(num_points);

    const Vec3 origin = points_[0].cast<double>();  // keeps the second moments small
    std::vector<PointCluster> clusters(keys.size());
#pragma omp parallel for schedule(dynamic, 1024)
    for (size_t v = 0; v < keys.size(); ++v)
        for (size_t s = begins[v]; s < begins[v + 1]; ++s)
            clusters[v].Push(points_[order[s].second].cast<double>() - origin);

    normals_.assign(num_points, Vec3f::Zero());
    plane_offsets_.assign(num_points, 0.f);
#pragma omp parallel for schedule(dynamic, 1024)
    for (size_t v = 0; v < keys.size(); ++v) {
        PointCluster sum;
        for (int64_t dx = -1; dx <= 1; ++dx)
            for (int64_t dy = -1; dy <= 1; ++dy) {
                const uint64_t center = keys[v] + (dx * (int64_t(1) << 42)) + (dy * (int64_t(1) << 21));
                for (size_t k = std::lower_bound(keys.begin(), keys.end(), center - 1) - keys.begin();
                     k < keys.size() && keys[k] <= center + 1; ++k)
                    sum += clusters[k];
            }
        if (sum.N < kMinNumPoints) continue;
        const Eigen::SelfAdjointEigenSolver<Mat3> solver(sum.Cov());
        if (!(solver.eigenvalues()[0] < kPlaneEigenRatio * solver.eigenvalues()[1])) continue;
        const Vec3 normal = solver.eigenvectors().col(0);
        const double d = normal.dot(sum.Mean() + origin);
        for (size_t s = begins[v]; s < begins[v + 1]; ++s) {
            const uint32_t i = order[s].second;
            normals_[i] = normal.cast<float>();
            plane_offsets_[i] = static_cast<float>(d - normal.dot(points_[i].cast<double>()));
        }
    }
}

void LidarMap::Downsample(double voxel_size) {
    const size_t num_points = points_.size();
    std::vector<std::pair<uint64_t, uint32_t>> order(num_points);
#pragma omp parallel for
    for (size_t i = 0; i < num_points; ++i) order[i] = {VoxelKey(points_[i], voxel_size), static_cast<uint32_t>(i)};
    std::sort(order.begin(), order.end());

    auto dist2_to_center = [&](uint32_t i) {
        const Eigen::Array3d q = points_[i].cast<double>().array() / voxel_size;
        return (q - q.floor() - 0.5).matrix().squaredNorm();
    };
    std::vector<uint32_t> kept;
    double best = 0.0;
    for (size_t s = 0; s < num_points; ++s) {
        const double dist2 = dist2_to_center(order[s].second);
        if (s == 0 || order[s].first != order[s - 1].first) {
            kept.push_back(order[s].second);
            best = dist2;
        } else if (dist2 < best) {
            kept.back() = order[s].second;
            best = dist2;
        }
    }
    std::vector<std::pair<uint64_t, uint32_t>>().swap(order);
    std::sort(kept.begin(), kept.end());
    for (size_t k = 0; k < kept.size(); ++k) {  // kept[k] >= k: in place
        points_[k] = points_[kept[k]];
        normals_[k] = normals_[kept[k]];
        if (!plane_offsets_.empty()) plane_offsets_[k] = plane_offsets_[kept[k]];
    }
    points_.resize(kept.size());
    normals_.resize(kept.size());
    if (!plane_offsets_.empty()) plane_offsets_.resize(kept.size());
    LOG(INFO) << "downsampled the map with voxel " << voxel_size << " m: " << num_points << " -> " << kept.size()
              << " points";
}

void LidarMap::BuildPlaneIndex() {
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    plane_ids_.clear();
    for (size_t i = 0; i < points_.size(); ++i) {
        if (normals_[i].squaredNorm() < 0.5f) continue;
        cloud->push_back(pcl::PointXYZ(points_[i].x(), points_[i].y(), points_[i].z()));
        plane_ids_.push_back(static_cast<uint32_t>(i));
    }
    plane_index_.setInputCloud(cloud);
}

bool LidarMap::FindPlane(const Vec3& point, double max_dist, Vec3* plane_point, Vec3* plane_normal) const {
    std::vector<int> index(1);
    std::vector<float> dist2(1);
    const pcl::PointXYZ query(static_cast<float>(point.x()), static_cast<float>(point.y()),
                              static_cast<float>(point.z()));
    if (!point.allFinite() || plane_index_.nearestKSearch(query, 1, index, dist2) < 1) return false;
    if (dist2[0] > max_dist * max_dist) return false;
    const uint32_t i = plane_ids_[index[0]];
    *plane_normal = normals_[i].cast<double>();
    *plane_point = points_[i].cast<double>();
    if (!plane_offsets_.empty()) *plane_point += plane_offsets_[i] * *plane_normal;
    return true;
}

bool WriteColoredPly(const std::string& fname, const std::vector<ColoredPoint>& points) {
    std::ofstream ofs(fname, std::ios::binary);
    ofs << "ply\nformat binary_little_endian 1.0\nelement vertex " << points.size() << "\n";
    for (const char* name : {"x", "y", "z", "normal_x", "normal_y", "normal_z"})
        ofs << "property float " << name << "\n";
    for (const char* name : {"red", "green", "blue"}) ofs << "property uchar " << name << "\n";
    ofs << "end_header\n";
    constexpr size_t kPointBytes = 6 * sizeof(float) + 3;
    constexpr size_t kBlock = 1 << 16;
    std::vector<char> buffer;
    for (size_t begin = 0; begin < points.size(); begin += kBlock) {
        const size_t end = std::min(points.size(), begin + kBlock);
        buffer.resize((end - begin) * kPointBytes);
        char* out = buffer.data();
        for (size_t i = begin; i < end; ++i, out += kPointBytes) {
            const ColoredPoint& p = points[i];
            std::memcpy(out, p.xyz.data(), 3 * sizeof(float));
            std::memcpy(out + 3 * sizeof(float), p.normal.data(), 3 * sizeof(float));
            const uint8_t rgb[3] = {p.r, p.g, p.b};
            std::memcpy(out + 6 * sizeof(float), rgb, 3);
        }
        ofs.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    }
    ofs.close();
    return ofs.good();
}

}  // namespace sfm
}  // namespace kuma_lio
