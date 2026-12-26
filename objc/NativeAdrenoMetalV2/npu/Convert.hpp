// SPDX-License-Identifier: MIT
#pragma once
#include <arm_neon.h>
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

// Transpose in bounded strips so both sides of the FP32/FP16 conversion
// see contiguous vectors even for channel counts that are not powers of two.
template<bool toDSP>
inline uint32_t convert(float *metal, uint16_t *dsp, size_t pixels, size_t channels) {
    if (pixels == 1 || channels == 1) {
        if constexpr (toDSP) return narrow(metal,dsp,pixels*channels);
        else return widen(dsp,metal,pixels*channels);
    }
    uint32_t peak = 0;
    size_t x = 0;
    // RGB is the input and final output of super-resolution. Deinterleave
    // directly into registers instead of shuffling millions of scalar lanes
    // through the strip buffer. The generic loop handles the partial tail.
    if (channels == 3 && pixels >= 8) {
        auto max32 = vdupq_n_u32(0);
        auto max16 = vdupq_n_u16(0);
        for (; x+8 <= pixels; x += 8) {
            if constexpr (toDSP) {
                auto lo = vld3q_f32(metal+3*x), hi = vld3q_f32(metal+3*x+12);
                for (unsigned c = 0; c < 3; ++c) {
                    auto a = vreinterpretq_u32_f32(vabsq_f32(lo.val[c]));
                    auto b = vreinterpretq_u32_f32(vabsq_f32(hi.val[c]));
                    max32 = vmaxq_u32(max32,vmaxq_u32(a,b));
                    auto h = vcvt_high_f16_f32(vcvt_f16_f32(lo.val[c]),hi.val[c]);
                    vst1q_u16(dsp+c*pixels+x,vreinterpretq_u16_f16(h));
                }
            } else {
                float32x4x3_t lo, hi;
                for (unsigned c = 0; c < 3; ++c) {
                    auto bits = vld1q_u16(dsp+c*pixels+x);
                    max16 = vmaxq_u16(max16,vandq_u16(bits,vdupq_n_u16(0x7fff)));
                    auto h = vreinterpretq_f16_u16(bits);
                    lo.val[c] = vcvt_f32_f16(vget_low_f16(h));
                    hi.val[c] = vcvt_high_f32_f16(h);
                }
                vst3q_f32(metal+3*x,lo);
                vst3q_f32(metal+3*x+12,hi);
            }
        }
        peak = toDSP ? vmaxvq_u32(max32) : vmaxvq_u16(max16);
    }
    alignas(64) float band[32][32];
    for (; x < pixels; x += 32) {
        size_t w = std::min<size_t>(32, pixels-x);
        for (size_t y = 0; y < channels; y += 32) {
            size_t h = std::min<size_t>(32, channels-y);
            if constexpr (!toDSP) for (size_t i = 0; i < h; ++i)
                peak = std::max(peak,widen(dsp+(y+i)*pixels+x,band[i],w));
            for (size_t j = 0; j < w; ++j) {
                float *row = metal+(x+j)*channels+y;
                for (size_t i = 0; i < h; ++i) {
                    if (toDSP) band[i][j] = row[i];
                    else row[i] = band[i][j];
                }
            }
            if constexpr (toDSP) for (size_t i = 0; i < h; ++i)
                peak = std::max(peak,narrow(band[i],dsp+(y+i)*pixels+x,w));
        }
    }
    return peak;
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
