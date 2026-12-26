// SPDX-License-Identifier: MIT
#pragma once

static bool expectsFP32() {
    if (const char *env = getenv("NM_NPU_FP32")) return !strcmp(env,"1");
    NSDictionary *prefs = [NSDictionary dictionaryWithContentsOfURL:
        [NSURL fileURLWithPath:@"/Library/Preferences/org.opd2515.npu.plist"] error:nil];
    id list = prefs[@"ReducedPrecisionProcesses"];
    return [list isKindOfClass:NSArray.class] && [list containsObject:@(getprogname())];
}

// Exercise all six distributions again *after* the initial comparison and
// three warm timings. A retried sample gets the same seed and input bytes.
constexpr int samplesPerCase = 12;
static void randomInput(void *dst, size_t n, MPSDataType type, unsigned sample, unsigned feed) {
    std::mt19937 rng(0x51a7U + sample*31 + feed*701);
    std::normal_distribution<float> normal(0,.3f);
    auto unit = [&] { return float(rng() >> 8) * 0x1p-24f; };
    float constant = .125f + unit()*.625f;
    size_t outlier = rng()%n;
    for (size_t i = 0; i < n; ++i) {
        float x;
        switch (sample%6) {
            case 0: x = normal(rng); break;
            case 1: x = unit(); break;
            case 2: x = rng()%8 ? 0.f : unit()*2-1; break;
            case 3: x = (unit()*2-1)/512; break;
            case 4: x = i == outlier ? 6.f : unit()*.25f; break;
            default: x = constant; break;
        }
        if (type == f32) ((float *)dst)[i] = x;
        else ((__fp16 *)dst)[i] = x;
    }
}

static Results freshFeeds(Results inputs, unsigned sample) {
    auto feeds = [NSMutableDictionary dictionary];
    unsigned i = 0;
    for (Tensor key in inputs) {
        auto td = inputs[key];
        auto n = count(td.shape);
        auto b = [device newBufferWithLength:n*((td.dataType & 255)/8) options:MTLResourceStorageModeShared];
        randomInput(b.contents,n,td.dataType,sample,i++);
        feeds[key] = [[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:td.shape dataType:td.dataType];
    }
    return feeds;
}

struct Oracle {
    nm_npu::Quality worst;
    unsigned checked = 0;
    bool compare(const void *ref, const void *actual, MPSDataType type, size_t n, bool served) {
        // The reference is a distinct GPU invocation, never a cached answer.
        if (type == MPSDataTypeInt32) {
            bool exact = !memcmp(ref,actual,n*4);
            if (served) worst.exact &= exact;
            return exact;
        }
        nm_npu::Quality q;
        if (type == MPSDataTypeFloat16) {
            std::vector<float> a(n), b(n);
            nm_npu::widen((const uint16_t *)ref,a.data(),n);
            nm_npu::widen((const uint16_t *)actual,b.data(),n);
            q.compare(a.data(),b.data(),n);
        } else q.compare((const float *)ref,(const float *)actual,n);
        if (served) {
            worst.l2 = std::max(worst.l2,q.l2);
            worst.cosine = std::min(worst.cosine,q.cosine);
            worst.exact &= q.exact;
        }
        return q.acceptable();
    }
    bool answers(Results ref, Results actual, NSArray *targets, bool served) {
        bool ok = true;
        for (Tensor t in targets) {
            Data a = ref[t], b = actual[t];
            if (!a || !b || a.dataType != t.dataType || b.dataType != t.dataType ||
                ![a.shape isEqualToArray:b.shape]) return false;
            auto x = read(a), y = read(b);
            if (noDaemon) ok &= !memcmp(x.data(),y.data(),x.size()*((a.dataType & 255)/8));
            ok &= compare(x.data(),y.data(),t.dataType,x.size(),served);
        }
        checked += served;
        return ok;
    }
};
