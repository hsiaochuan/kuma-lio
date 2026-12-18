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

#include "sfm/image_io.h"

#include <cmath>
#include <fstream>
#include <iterator>
#include <vector>

namespace kuma_lio {
namespace sfm {

bool ReadImage(const std::string& fname, RgbImage* image) {
    std::ifstream ifs(fname, std::ios::binary);
    if (!ifs) return false;
    const std::vector<char> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return !bytes.empty() && image->Decode(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
}

bool InterpolateBilinear(const RgbImage& image, double x, double y, Vec3f* rgb) {
    const double fx = std::floor(x), fy = std::floor(y);
    if (!(fx >= 0 && fy >= 0 && fx + 1 < image.width && fy + 1 < image.height)) return false;
    const float dx = static_cast<float>(x - fx), dy = static_cast<float>(y - fy);
    const size_t stride = static_cast<size_t>(image.width) * 3;
    const std::uint8_t* p = image.data.data() + static_cast<size_t>(fy) * stride + static_cast<size_t>(fx) * 3;
    for (int c = 0; c < 3; ++c)
        (*rgb)[c] = (1 - dy) * ((1 - dx) * p[c] + dx * p[c + 3]) +
                    dy * ((1 - dx) * p[stride + c] + dx * p[stride + c + 3]);
    return true;
}

}  // namespace sfm
}  // namespace kuma_lio
