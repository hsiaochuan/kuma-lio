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

// Process-wide timing of named modules: each call adds one sample (wall time, ms) to its module, and the report
// gives every module's distribution (count, total, mean, std, min, p50, p90, p99, max).
//
//   Timer timer;
//   ...
//   TimeProfiler::Instance().Add("gp/update", timer.ElapsedMiniSeconds());
//   TimeProfiler::Instance().Save(output_dir + "/timing.txt");

#pragma once

#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace kuma_lio {

class TimeProfiler {
   public:
    static TimeProfiler& Instance();
    TimeProfiler(const TimeProfiler&) = delete;
    TimeProfiler& operator=(const TimeProfiler&) = delete;

    void Add(const std::string& name, double ms);  // thread-safe
    std::string Report() const;                    // one line per module
    bool Save(const std::string& fname) const;
    bool SaveSamples(const std::string& fname) const;  // every sample, "module,ms" per line, in the order added

   private:
    TimeProfiler() = default;
    mutable std::mutex mtx_;
    std::map<std::string, std::vector<double>> samples_;
};

}  // namespace kuma_lio
