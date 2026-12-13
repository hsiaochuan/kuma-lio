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

#include <Eigen/Geometry>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "common_lib.h"

namespace kuma_lio {
namespace ba {

using IndexT = uint32_t;
constexpr IndexT kUndefinedIndex = static_cast<IndexT>(-1);

// T_world_body, indexed by Scan::id_pose
using Poses = std::map<IndexT, Eigen::Isometry3d, std::less<IndexT>,
                       Eigen::aligned_allocator<std::pair<const IndexT, Eigen::Isometry3d>>>;

// One laser frame
struct Scan {
    std::string path;  // its point cloud file
    IndexT id_pose = kUndefinedIndex;
};

// All the laser frames, indexed by scan id
using Scans = std::map<IndexT, std::shared_ptr<Scan>>;

struct BaData {
    Poses poses;
    Scans scans;

    bool SaveTumPoses(const std::string& tum_fname) const {
        std::ofstream ofs(tum_fname);
        if (!ofs) return false;
        ofs << std::setprecision(9);
        for (const auto& scan_it : scans) {
            const Scan& scan = *scan_it.second;
            const Eigen::Isometry3d& pose = poses.at(scan.id_pose);
            const Eigen::Vector3d t = pose.translation();
            const Eigen::Quaterniond q(pose.rotation());
            ofs << std::filesystem::path(scan.path).stem().string() << ' ' << t.x() << ' ' << t.y() << ' ' << t.z()
                << ' ' << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
        }
        return ofs.good();
    }
};

}  // namespace ba
}  // namespace kuma_lio
