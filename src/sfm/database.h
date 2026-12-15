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

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "eigen_type.h"

struct sqlite3;

namespace kuma_lio {
namespace sfm {

struct DatabaseImage {
    uint32_t id = 0;
    std::string name;  // relative to the image folder the features were extracted from
    uint32_t width = 0;
    uint32_t height = 0;
    int camera_model = -1;  // CameraModelId that the matches were verified with
};

// The geometrically verified matches of an image pair (by database image id), as keypoint indices.
struct DatabaseMatches {
    uint32_t image_id1 = 0;
    uint32_t image_id2 = 0;
    std::vector<std::pair<uint32_t, uint32_t>> matches;
};

/**
 * @brief Read-only view of a COLMAP database.db (feature_extractor + any matcher), straight from its SQLite tables.
 * Fatal if the file is not such a database.
 */
class Database {
   public:
    explicit Database(const std::string& path);
    ~Database();
    Database(const Database&) = delete;
    Database& operator=(const Database&) = delete;

    std::vector<DatabaseImage> ReadImages() const;  // by id
    // Pixel positions of the keypoints, the upper left pixel center is (0.5, 0.5).
    std::vector<Vec2> ReadKeypoints(uint32_t image_id) const;
    // two_view_geometries (not the raw `matches`) with at least min_num_matches inliers, by pair id.
    std::vector<DatabaseMatches> ReadInlierMatches(int min_num_matches) const;

   private:
    sqlite3* db_ = nullptr;
};

}  // namespace sfm
}  // namespace kuma_lio
