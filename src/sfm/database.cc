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

#include "sfm/database.h"

#include <glog/logging.h>
#include <sqlite3.h>

#include <algorithm>
#include <cstring>

namespace kuma_lio {
namespace sfm {

namespace {

// pair_id = kMaxNumImages * min(id1, id2) + max(id1, id2), COLMAP's util/types.h
constexpr uint64_t kMaxNumImages = 2147483647;

class Statement {
   public:
    Statement(sqlite3* db, const char* sql) : db_(db) {
        CHECK_EQ(sqlite3_prepare_v2(db, sql, -1, &stmt_, nullptr), SQLITE_OK)
            << "not a COLMAP database? " << sqlite3_errmsg(db) << " in: " << sql;
    }
    ~Statement() { sqlite3_finalize(stmt_); }
    Statement(const Statement&) = delete;
    Statement& operator=(const Statement&) = delete;

    void Bind(int index, int64_t value) { CHECK_EQ(sqlite3_bind_int64(stmt_, index, value), SQLITE_OK); }
    bool Step() {
        const int rc = sqlite3_step(stmt_);
        CHECK(rc == SQLITE_ROW || rc == SQLITE_DONE) << sqlite3_errmsg(db_);
        return rc == SQLITE_ROW;
    }
    int64_t Int(int col) const { return sqlite3_column_int64(stmt_, col); }
    std::string Text(int col) const {
        const unsigned char* text = sqlite3_column_text(stmt_, col);
        return text ? reinterpret_cast<const char*>(text) : "";
    }
    // A (rows, cols, data) triple of columns from `col` on: a row-major matrix of T.
    template <typename T>
    std::vector<T> Matrix(int col, size_t* rows, size_t* cols) const {
        *rows = static_cast<size_t>(Int(col));
        *cols = static_cast<size_t>(Int(col + 1));
        const void* data = sqlite3_column_blob(stmt_, col + 2);  // before sqlite3_column_bytes, as its doc asks
        const size_t num_bytes = static_cast<size_t>(sqlite3_column_bytes(stmt_, col + 2));
        CHECK_EQ(num_bytes, *rows * *cols * sizeof(T)) << "corrupt blob in the database";
        std::vector<T> values(*rows * *cols);
        if (num_bytes > 0) std::memcpy(values.data(), data, num_bytes);
        return values;
    }

   private:
    sqlite3* db_;
    sqlite3_stmt* stmt_ = nullptr;
};

}  // namespace

Database::Database(const std::string& path) {
    const int rc = sqlite3_open_v2(path.c_str(), &db_, SQLITE_OPEN_READONLY, nullptr);
    CHECK_EQ(rc, SQLITE_OK) << "cannot open " << path << ": " << sqlite3_errmsg(db_);
}

Database::~Database() { sqlite3_close(db_); }

std::vector<DatabaseImage> Database::ReadImages() const {
    std::vector<DatabaseImage> images;
    Statement stmt(db_,
                   "SELECT images.image_id, images.name, cameras.width, cameras.height, cameras.model FROM images "
                   "JOIN cameras ON images.camera_id = cameras.camera_id ORDER BY images.image_id;");
    while (stmt.Step()) {
        DatabaseImage image;
        image.id = static_cast<uint32_t>(stmt.Int(0));
        image.name = stmt.Text(1);
        image.width = static_cast<uint32_t>(stmt.Int(2));
        image.height = static_cast<uint32_t>(stmt.Int(3));
        image.camera_model = static_cast<int>(stmt.Int(4));
        images.push_back(std::move(image));
    }
    return images;
}

std::vector<Vec2> Database::ReadKeypoints(uint32_t image_id) const {
    Statement stmt(db_, "SELECT rows, cols, data FROM keypoints WHERE image_id = ?;");
    stmt.Bind(1, image_id);
    if (!stmt.Step()) return {};
    size_t rows = 0, cols = 0;
    // x, y, then nothing, (scale, orientation) or the affine shape
    const std::vector<float> values = stmt.Matrix<float>(0, &rows, &cols);
    CHECK(rows == 0 || cols >= 2) << "keypoints with " << cols << " columns";
    std::vector<Vec2> keypoints(rows);
    for (size_t i = 0; i < rows; ++i) keypoints[i] = Vec2(values[i * cols], values[i * cols + 1]);
    return keypoints;
}

std::vector<DatabaseMatches> Database::ReadInlierMatches(int min_num_matches) const {
    std::vector<DatabaseMatches> pairs;
    Statement stmt(db_, "SELECT pair_id, rows, cols, data FROM two_view_geometries WHERE rows >= ? ORDER BY pair_id;");
    stmt.Bind(1, std::max(min_num_matches, 1));
    while (stmt.Step()) {
        const uint64_t pair_id = static_cast<uint64_t>(stmt.Int(0));
        size_t rows = 0, cols = 0;
        const std::vector<uint32_t> values = stmt.Matrix<uint32_t>(1, &rows, &cols);
        CHECK_EQ(cols, 2u) << "matches with " << cols << " columns";
        DatabaseMatches pair;
        pair.image_id2 = static_cast<uint32_t>(pair_id % kMaxNumImages);
        pair.image_id1 = static_cast<uint32_t>((pair_id - pair.image_id2) / kMaxNumImages);
        pair.matches.resize(rows);
        for (size_t i = 0; i < rows; ++i) pair.matches[i] = {values[2 * i], values[2 * i + 1]};
        pairs.push_back(std::move(pair));
    }
    return pairs;
}

}  // namespace sfm
}  // namespace kuma_lio
