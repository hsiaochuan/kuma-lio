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

#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_types.h>

#include <cstdint>
#include <string>
#include <vector>

#include "eigen_type.h"

namespace kuma_lio {
namespace sfm {

/**
 * @brief The merged LiDAR map in the world frame: points, unit normals and the planes the bundle adjustment pulls its
 * points to.
 */
class LidarMap {
   public:
    /**
     * Reads a PLY (run_merge, run_mls) or PCD file, whatever its extension.
     * @param voxel_size   [m] keep one point per voxel, the one nearest to its center (0: all the points)
     * @param normal_voxel [m] a file without normals (run_merge's) gets them from a plane fit over the 3x3x3 voxels of
     *                     this size around every point; a point whose neighborhood is not planar has none.  Ignored
     *                     when the file has normals (run_mls's).
     * Fatal if the file cannot be read or no point has a normal.
     */
    void Load(const std::string& fname, double voxel_size, double normal_voxel);

    const std::vector<Vec3f>& points() const { return points_; }
    const std::vector<Vec3f>& normals() const { return normals_; }  // zero: no normal

    // Index the points with a normal for FindPlane.
    void BuildPlaneIndex();
    // The plane of the nearest point with a normal, at most max_dist [m] away; false if there is none.
    bool FindPlane(const Vec3& point, double max_dist, Vec3* plane_point, Vec3* plane_normal) const;

   private:
    void Downsample(double voxel_size);
    void EstimateNormals(double voxel_size);

    std::vector<Vec3f> points_;
    std::vector<Vec3f> normals_;
    // [m] signed distance along the normal from a point to its fitted plane: the noise of that single point.
    // Empty when the normals come from the file.
    std::vector<float> plane_offsets_;
    pcl::KdTreeFLANN<pcl::PointXYZ> plane_index_;
    std::vector<uint32_t> plane_ids_;  // the point of each point of plane_index_
};

// Binary PLY: x y z normal_x normal_y normal_z red green blue.
struct ColoredPoint {
    Vec3f xyz;
    Vec3f normal;
    uint8_t r, g, b;
};
bool WriteColoredPly(const std::string& fname, const std::vector<ColoredPoint>& points);

}  // namespace sfm
}  // namespace kuma_lio
