// SPDX-License-Identifier: MIT
#pragma once
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace nm_npu {
// Absolute IEEE encodings sort in magnitude order, with infinities and
// NaNs above every finite value. Integer reductions cannot drop a NaN lane.
inline uint32_t narrow(const float *src, uint16_t *dst, size_t n) {
    auto peak = vdupq_n_u32(0);
    while (n >= 8) {
        auto lo = vld1q_f32(src), hi = vld1q_f32(src+4);
        auto a = vreinterpretq_u32_f32(vabsq_f32(lo)), b = vreinterpretq_u32_f32(vabsq_f32(hi));
        peak = vmaxq_u32(peak,vmaxq_u32(a,b));
        float16x8_t h = vcvt_high_f16_f32(vcvt_f16_f32(lo),hi);
        vst1q_u16(dst,vreinterpretq_u16_f16(h));
        src += 8; dst += 8; n -= 8;
    }
    uint32_t maximum = vmaxvq_u32(peak);
    while (n--) {
        maximum = std::max(maximum,std::bit_cast<uint32_t>(*src) & 0x7fffffffU);
        __fp16 h = *src++;
        memcpy(dst++,&h,2);
    }
    return maximum;
}

template<class Output>
inline uint32_t unpack(const uint16_t *src, Output *dst, size_t n) {
    auto peak = vdupq_n_u16(0);
    while (n >= 8) {
        auto bits = vld1q_u16(src);
        peak = vmaxq_u16(peak,vandq_u16(bits,vdupq_n_u16(0x7fff)));
        if constexpr (sizeof(Output) == 2) {
            vst1q_u16(dst,bits);
        } else {
            auto h = vreinterpretq_f16_u16(bits);
            vst1q_f32(dst,vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(dst+4,vcvt_high_f32_f16(h));
        }
        src += 8; dst += 8; n -= 8;
    }
    uint32_t maximum = vmaxvq_u16(peak);
    while (n--) {
        uint16_t bits = *src++;
        maximum = std::max(maximum,bits & 0x7fffU);
        if constexpr (sizeof(Output) == 2) *dst++ = bits;
        else *dst++ = std::bit_cast<__fp16>(bits);
    }
    return maximum;
}
inline uint32_t widen(const uint16_t *src, float *dst, size_t n) {
    return unpack(src,dst,n);
}
inline uint32_t copyIndices(const int32_t *src, int32_t *dst, size_t n) {
    auto peak = vdupq_n_u32(0);
    while (n >= 4) {
        auto x = vld1q_s32(src);
        peak = vmaxq_u32(peak,vreinterpretq_u32_s32(vabsq_s32(x)));
        vst1q_s32(dst,x);
        src += 4; dst += 4; n -= 4;
    }
    uint32_t maximum = vmaxvq_u32(peak);
    while (n--) {
        int32_t x = *src++;
        maximum = std::max(maximum,uint32_t(std::abs(int64_t(x))));
        *dst++ = x;
    }
    return maximum;
}

// Keep the full plane stride when different workers own different pixels.
template<bool toDSP>
inline uint32_t convertBands(float *metal, uint16_t *dsp, size_t pixels, size_t channels, size_t stride) {
    uint32_t peak = 0;
    alignas(64) float band[32][32];
    for (size_t x = 0; x < pixels; x += 32) {
        size_t w = std::min<size_t>(32, pixels-x);
        for (size_t y = 0; y < channels; y += 32) {
            size_t h = std::min<size_t>(32, channels-y);
            if constexpr (!toDSP) for (size_t i = 0; i < h; ++i)
                peak = std::max(peak,widen(dsp+(y+i)*stride+x,band[i],w));
            for (size_t j = 0; j < w; ++j) {
                float *row = metal+(x+j)*channels+y;
                for (size_t i = 0; i < h; ++i) {
                    if (toDSP) band[i][j] = row[i];
                    else row[i] = band[i][j];
                }
            }
            if constexpr (toDSP) for (size_t i = 0; i < h; ++i)
                peak = std::max(peak,narrow(band[i],dsp+(y+i)*stride+x,w));
        }
    }
    return peak;
}

// Four pixels per register. Eight-class segmentation interleaves two
// groups of four channels: unzip/zip the two halves of each pixel.
template<unsigned C>
inline auto loadPixels(const float *p) {
    if constexpr (C == 2) return vld2q_f32(p);
    if constexpr (C == 3) return vld3q_f32(p);
    if constexpr (C == 4) return vld4q_f32(p);
    if constexpr (C == 8) {
        struct { float32x4_t val[8]; } v;
        auto a = vld4q_f32(p), b = vld4q_f32(p+16);
        for (unsigned i = 0; i < 4; ++i) {
            v.val[i] = vuzp1q_f32(a.val[i],b.val[i]);
            v.val[i+4] = vuzp2q_f32(a.val[i],b.val[i]);
        }
        return v;
    }
}

template<unsigned C, class V>
inline void storePixels(float *p, const V &v) {
    if constexpr (C == 2) vst2q_f32(p,v);
    if constexpr (C == 3) vst3q_f32(p,v);
    if constexpr (C == 4) vst4q_f32(p,v);
    if constexpr (C == 8) {
        float32x4x4_t a, b;
        for (unsigned i = 0; i < 4; ++i) {
            a.val[i] = vzip1q_f32(v.val[i],v.val[i+4]);
            b.val[i] = vzip2q_f32(v.val[i],v.val[i+4]);
        }
        vst4q_f32(p,a);
        vst4q_f32(p+16,b);
    }
}

template<bool toDSP, unsigned C>
inline uint32_t convertPixels(float *metal, uint16_t *dsp, size_t pixels, size_t stride) {
    auto max32 = vdupq_n_u32(0);
    auto max16 = vdupq_n_u16(0);
    size_t x = 0;
    for (; x+8 <= pixels; x += 8) {
        float *p = metal+C*x;
        if constexpr (toDSP) {
            auto lo = loadPixels<C>(p), hi = loadPixels<C>(p+4*C);
            for (unsigned c = 0; c < C; ++c) {
                auto a = vreinterpretq_u32_f32(vabsq_f32(lo.val[c]));
                auto b = vreinterpretq_u32_f32(vabsq_f32(hi.val[c]));
                max32 = vmaxq_u32(max32,vmaxq_u32(a,b));
                auto h = vcvt_high_f16_f32(vcvt_f16_f32(lo.val[c]),hi.val[c]);
                vst1q_u16(dsp+c*stride+x,vreinterpretq_u16_f16(h));
            }
        } else {
            decltype(loadPixels<C>(p)) lo, hi;
            for (unsigned c = 0; c < C; ++c) {
                auto bits = vld1q_u16(dsp+c*stride+x);
                max16 = vmaxq_u16(max16,vandq_u16(bits,vdupq_n_u16(0x7fff)));
                auto h = vreinterpretq_f16_u16(bits);
                lo.val[c] = vcvt_f32_f16(vget_low_f16(h));
                hi.val[c] = vcvt_high_f32_f16(h);
            }
            storePixels<C>(p,lo);
            storePixels<C>(p+4*C,hi);
        }
    }
    uint32_t peak = toDSP ? vmaxvq_u32(max32) : vmaxvq_u16(max16);
    if (x < pixels)
        peak = std::max(peak,convertBands<toDSP>(metal+C*x,dsp+x,pixels-x,C,stride));
    return peak;
}

template<bool toDSP>
inline uint32_t convertRange(float *metal, uint16_t *dsp, size_t pixels, size_t channels, size_t stride) {
    switch (channels) {
        case 1:
            if constexpr (toDSP) return narrow(metal,dsp,pixels);
            else return widen(dsp,metal,pixels);
        case 2: return convertPixels<toDSP,2>(metal,dsp,pixels,stride);
        case 3: return convertPixels<toDSP,3>(metal,dsp,pixels,stride);
        case 4: return convertPixels<toDSP,4>(metal,dsp,pixels,stride);
        case 8: return convertPixels<toDSP,8>(metal,dsp,pixels,stride);
        default: return convertBands<toDSP>(metal,dsp,pixels,channels,stride);
    }
}

constexpr size_t maxWorkers = 4;
inline size_t conversionWorkers(size_t pixels, size_t channels) {
    // Dispatch cost outweighed the gain through 512 Ki elements on the
    // host. A 512² RGB frame is the first parallel image in the suite.
    if (pixels*channels < 768 * 1024 || pixels < 64) return 1;
    // On the 4 KiB target, sequential NEON was faster for long contiguous
    // transfers. Retain parallelism for the planar transposes and on Mac.
    if (channels == 1 && getpagesize() == 4096) return 1;
    static const size_t limit = [] {
        int cores = 0;
        size_t bytes = sizeof cores;
        if (sysctlbyname("hw.perflevel0.physicalcpu",&cores,&bytes,nullptr,0) || cores < 1) return size_t(1);
        return std::min(maxWorkers,size_t(cores));
    }();
    return std::min(limit,pixels/32);
}

template<bool toDSP>
inline uint32_t convert(float *metal, uint16_t *dsp, size_t pixels, size_t channels) {
    if (pixels == 1) { pixels = channels; channels = 1; }
    size_t workers = conversionWorkers(pixels,channels);
    if (workers == 1) return convertRange<toDSP>(metal,dsp,pixels,channels,pixels);

    // Align boundaries to both a cache line of halves and a full band.
    // dispatch_apply joins all writes before the caller checks any peak.
    size_t step = (pixels/workers) & ~size_t(31);
    uint32_t peaks[maxWorkers];
    auto *result = peaks;
    dispatch_apply(workers,DISPATCH_APPLY_AUTO,^(size_t i) {
        size_t x = i*step;
        size_t n = i+1 == workers ? pixels-x : step;
        result[i] = convertRange<toDSP>(metal+x*channels,dsp+x,n,channels,pixels);
    });
    return *std::max_element(peaks,peaks+workers);
}
struct Quality {
    double cosine = 1, l2 = 0;
    bool exact = true;
    bool acceptable() const { return exact && cosine >= 0.9995 && l2 <= 0.01; }
    void compare(const float *a, const float *b, size_t n) {
        double dot = 0, aa = 0, bb = 0, diff = 0;
        for (size_t i = 0; i < n; ++i) {
            double x = a[i], y = b[i];
            if (!std::isfinite(x) || !std::isfinite(y)) {
                exact = false;
                continue;
            }
            dot += x*y; aa += x*x; bb += y*y; diff += (x-y)*(x-y);
        }
        cosine = std::min(cosine, aa && bb ? dot / std::sqrt(aa*bb) : (aa == bb ? 1.0 : 0.0));
        l2 = std::max(l2, aa ? std::sqrt(diff / aa) : (bb ? INFINITY : 0.0));
    }
};
} // namespace nm_npu
