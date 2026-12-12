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

#include "time_profiler.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>

namespace kuma_lio {

TimeProfiler& TimeProfiler::Instance() {
    static TimeProfiler instance;
    return instance;
}

void TimeProfiler::Add(const std::string& name, double ms) {
    std::lock_guard<std::mutex> lock(mtx_);
    samples_[name].push_back(ms);
}

std::string TimeProfiler::Report() const {
    std::map<std::string, std::vector<double>> all;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        all = samples_;
    }
    char line[256];
    std::snprintf(line, sizeof(line), "%-12s %8s %10s %9s %9s %9s %9s %9s %9s %9s\n", "module", "count", "total[s]",
                  "mean[ms]", "std", "min", "p50", "p90", "p99", "max");
    std::string out = line;
    for (auto& kv : all) {
        std::vector<double>& s = kv.second;
        std::sort(s.begin(), s.end());
        const double n = static_cast<double>(s.size());
        double sum = 0.0, sum2 = 0.0;
        for (const double v : s) {
            sum += v;
            sum2 += v * v;
        }
        const double mean = sum / n;
        const double std = std::sqrt(std::max(sum2 / n - mean * mean, 0.0));
        // nearest-rank percentile
        const auto pct = [&s](double p) { return s[std::max<size_t>(std::ceil(p * s.size()), 1) - 1]; };
        std::snprintf(line, sizeof(line), "%-12s %8zu %10.3f %9.3f %9.3f %9.3f %9.3f %9.3f %9.3f %9.3f\n",
                      kv.first.c_str(), s.size(), sum * 1e-3, mean, std, s.front(), pct(0.5), pct(0.9), pct(0.99),
                      s.back());
        out += line;
    }
    return out;
}

bool TimeProfiler::Save(const std::string& fname) const {
    std::ofstream f(fname);
    f << Report();
    return static_cast<bool>(f);
}

bool TimeProfiler::SaveSamples(const std::string& fname) const {
    std::lock_guard<std::mutex> lock(mtx_);
    std::ofstream f(fname);
    f << "module,ms\n";
    char buf[32];
    for (const auto& kv : samples_) {
        for (const double v : kv.second) {
            std::snprintf(buf, sizeof(buf), "%.4f", v);
            f << kv.first << ',' << buf << '\n';
        }
    }
    return static_cast<bool>(f);
}

}  // namespace kuma_lio
