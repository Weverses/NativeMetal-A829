// SPDX-License-Identifier: MIT
// Compare both the payload and the range reduction against the original
// single-thread band transpose. Measurements exclude allocation and Metal.
#include "../Convert.hpp"
#include <cstdlib>
#include <cstdio>
#include <random>
#include <vector>

using namespace nm_npu;

template<bool toDSP>
static uint32_t original(float *f, uint16_t *h, size_t pixels, size_t channels) {
    if (pixels == 1 || channels == 1) {
        if constexpr (toDSP) return narrow(f,h,pixels*channels);
        else return widen(h,f,pixels*channels);
    }
    return convertBands<toDSP>(f,h,pixels,channels,pixels);
}

static bool equal(size_t pixels, size_t channels, std::mt19937 &rng) {
    size_t n = pixels*channels;
    // A misaligned start and different sentinels make short tails and
    // writes across a worker boundary visible.
    std::vector<float> a(n+2,1), b(n+2,1);
    std::vector<uint16_t> h(n+2,7), k(n+2,7);
    for (size_t i = 1; i <= n; ++i) {
        a[i] = std::bit_cast<float>(uint32_t(rng()));
        k[i] = 0;
    }
    uint32_t old = original<true>(&a[1],&h[1],pixels,channels);
    uint32_t got = convert<true>(&a[1],&k[1],pixels,channels);
    if (old != got || h != k) return false;
    for (size_t i = 1; i <= n; ++i) h[i] = uint16_t(rng());
    old = original<false>(&a[1],&h[1],pixels,channels);
    got = convert<false>(&b[1],&h[1],pixels,channels);
    if (old != got || memcmp(a.data(),b.data(),a.size()*sizeof(float))) return false;

    if (n >= 768*1024) {
        // Only the last worker can see the excessive or non-finite lane.
        std::fill_n(&a[1],n,1.f);
        a[n] = -70000;
        if (convert<true>(&a[1],&h[1],pixels,channels) != std::bit_cast<uint32_t>(70000.f)) return false;
        std::fill_n(&h[1],n,0x3c00);
        h[n] = 0xfe01;
        if (convert<false>(&a[1],&h[1],pixels,channels) != 0x7e01) return false;
    }
    return true;
}

using Conversion = uint32_t (*)(float *,uint16_t *,size_t,size_t);

// The plug-in learns the shape at runtime. Keep the compiler from folding
// a known channel count into either side of the timing comparison.
static __attribute__((noinline)) void measure(const char *label, size_t pixels, size_t channels,
                                              Conversion old, Conversion current, uint32_t expected) {
    size_t n = pixels*channels;
    std::vector<float> f(n);
    std::vector<uint16_t> h(n);
    for (size_t i = 0; i < n; ++i) f[i] = (int(i%2049)-1024)/1024.f;
    narrow(f.data(),h.data(),n);
    std::vector<double> times[2];
    for (int trial = 0; trial < 24; ++trial) for (int j = 0; j < 2; ++j) {
        int fast = (trial+j)%2;
        uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        uint32_t peak = (fast ? current : old)(f.data(),h.data(),pixels,channels);
        double us = (clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start)/1000.;
        if (peak != expected) std::abort();
        if (trial >= 3) times[fast].push_back(us);
    }
    for (auto &t : times) std::sort(t.begin(),t.end());
    printf("CONVERT %s %zux%zu workers=%zu band_us=%.1f current_us=%.1f\n",
           label,pixels,channels,conversionWorkers(pixels,channels),times[0][10],times[1][10]);
}

int main() {
    std::mt19937 rng(1731);
    unsigned cases = 0;
    auto test = [&](size_t n, size_t c) {
        if (!equal(n,c,rng)) {
            printf("FAIL conversion %zu pixels x %zu channels\n",n,c);
            std::exit(1);
        }
        ++cases;
    };
    for (size_t c : {1,2,3,4,5,8,31,32,33,64}) {
        for (size_t n = 1; n < 100; ++n) test(n,c);
        test(768*1024/c+13,c);
    }
    test(512*512,3);
    test(1024*1024,3);
    test(512*512,8);
    printf("PASS %u bit-exact pack/unpack and peak comparisons\n",cases);
    measure("sr512/seg512-in",512*512,3,original<true>,convert<true>,0x3f800000U);
    measure("sr512-out",1024*1024,3,original<false>,convert<false>,0x3c00U);
    measure("seg512-out",512*512,8,original<false>,convert<false>,0x3c00U);
}
