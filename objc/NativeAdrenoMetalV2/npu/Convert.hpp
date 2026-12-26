// SPDX-License-Identifier: MIT
#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace nm_npu {
inline void narrow(const float *src, uint16_t *dst, size_t n) {
    while (n >= 8) {
        float16x8_t h = vcvt_high_f16_f32(vcvt_f16_f32(vld1q_f32(src)), vld1q_f32(src+4));
        vst1q_u16(dst, vreinterpretq_u16_f16(h));
        src += 8; dst += 8; n -= 8;
    }
    while (n--) { __fp16 h = *src++; memcpy(dst++, &h, 2); }
}
inline void widen(const uint16_t *src, float *dst, size_t n) {
    while (n >= 8) {
        auto h = vreinterpretq_f16_u16(vld1q_u16(src));
        vst1q_f32(dst, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst+4, vcvt_high_f32_f16(h));
        src += 8; dst += 8; n -= 8;
    }
    while (n--) { __fp16 h; memcpy(&h, src++, 2); *dst++ = h; }
}

// Transpose in bounded strips so both sides of the FP32/FP16 conversion
// see contiguous vectors even for channel counts that are not powers of two.
template<bool toDSP>
inline void convert(float *metal, uint16_t *dsp, size_t pixels, size_t channels) {
    if (pixels == 1 || channels == 1) {
        if (toDSP) narrow(metal, dsp, pixels*channels);
        else widen(dsp, metal, pixels*channels);
        return;
    }
    alignas(64) float band[32][32];
    for (size_t x = 0; x < pixels; x += 32) {
        size_t w = std::min<size_t>(32, pixels-x);
        for (size_t y = 0; y < channels; y += 32) {
            size_t h = std::min<size_t>(32, channels-y);
            if (!toDSP) for (size_t i = 0; i < h; ++i) widen(dsp+(y+i)*pixels+x, band[i], w);
            for (size_t j = 0; j < w; ++j) {
                float *row = metal+(x+j)*channels+y;
                for (size_t i = 0; i < h; ++i) {
                    if (toDSP) band[i][j] = row[i];
                    else row[i] = band[i][j];
                }
            }
            if (toDSP) for (size_t i = 0; i < h; ++i) narrow(band[i], dsp+(y+i)*pixels+x, w);
        }
    }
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
