// Native kernel benchmark for the NCHW -> NHWC conversion.
//
// Build (via tools/build_native.py --bench or manually) and run:
//   python3 tools/build_native.py --bench
//   ./build/bench_cpp
//   ./build/bench_cpp
//
// Timings cover the C ABI call and kernel only (buffers pre-allocated and
// reused), which isolates the conversion cost from Python allocation.

#include "layoutconv/c_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

struct Stats {
    double best = 0, median = 0, p95 = 0, worst = 0, mean = 0, cv_pct = 0;
};

Stats measure(const int64_t n, const int64_t c, const int64_t h,
              const int64_t w, int threads, int warmup, int repeats) {
    const int64_t elements = n * c * h * w;
    std::vector<float> src(elements);
    std::vector<float> dst(elements);
    for (int64_t i = 0; i < elements; ++i)
        src[i] = static_cast<float>((i * 2654435761u) & 0xffff) / 257.0f;

    char err[256] = {0};
    auto call = [&]() {
        int rc = layoutconv_nchw_to_nhwc(src.data(), dst.data(), n, c, h, w,
                                          sizeof(float), nullptr, threads, err,
                                          sizeof(err));
        if (rc != LAYOUTCONV_OK) {
            std::printf("native error: %s\n", err);
            std::exit(2);
        }
    };
    for (int i = 0; i < warmup; ++i) call();

    std::vector<double> samples;
    samples.reserve(repeats);
    for (int i = 0; i < repeats; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        call();
        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(
            std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    double sum = 0;
    for (double v : samples) sum += v;
    const double mean = sum / static_cast<double>(samples.size());
    double var = 0;
    for (double v : samples) var += (v - mean) * (v - mean);
    const double sd = std::sqrt(var / static_cast<double>(samples.size()));
    Stats s;
    s.best = samples.front();
    s.median = samples[samples.size() / 2];
    s.p95 = samples[static_cast<size_t>(samples.size() * 0.95)];
    s.worst = samples.back();
    s.mean = mean;
    s.cv_pct = 100.0 * sd / mean;
    return s;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("layoutconv native bench (version %s, default threads %d)\n",
                layoutconv_version(), layoutconv_default_threads());
    struct Shape { int64_t n, c, h, w; const char *label; };
    const Shape shapes[] = {
        {1, 3, 224, 224, "1x3x224x224"},
        {4, 3, 224, 224, "4x3x224x224"},
        {8, 32, 112, 112, "8x32x112x112"},
        {32, 64, 56, 56, "32x64x56x56"},
        {16, 128, 128, 128, "16x128x128x128"},
        {64, 256, 56, 56, "64x256x56x56"},
    };
    const int thread_counts[] = {1, 2, 4, 8, 16, 20};
    std::printf("%-20s %8s %6s | %8s %8s %8s %8s %8s %7s\n", "shape",
                "MB-in", "thr", "best", "med", "p95", "worst", "mean",
                "CV%");
    for (const Shape &sh : shapes) {
        const double mb = static_cast<double>(sh.n * sh.c * sh.h * sh.w) *
                          sizeof(float) / (1024.0 * 1024.0);
        for (int th : thread_counts) {
            Stats s = measure(sh.n, sh.c, sh.h, sh.w, th, 8, 41);
            std::printf("%-20s %8.1f %6d | %8.3f %8.3f %8.3f %8.3f %8.3f "
                        "%7.2f\n",
                        sh.label, mb, th, s.best, s.median, s.p95, s.worst,
                        s.mean, s.cv_pct);
        }
        std::printf("\n");
    }
    return 0;
}
