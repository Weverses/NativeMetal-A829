// SPDX-License-Identifier: MIT
// Shaders that once stopped the compiler or made it hand malformed code to Mesa. Every one of them has to compile:
// tools/test-a829 turns this file into a library and gives it to test_air_a8xx_gen2 as --own. x and x_same calculate the
// same in two ways and have to become the same machine code.
#include <metal_stdlib>
using namespace metal;

// Arithmetic on the elements of a SIMD-group matrix. In LLVM the matrix has 64 places, and each thread holds the first two.
kernel void matrix_times_scalar(const device float *a [[buffer(0)]], device float *o [[buffer(1)]], constant float &s [[buffer(2)]],
                                uint g [[threadgroup_position_in_grid]]) {
    simdgroup_float8x8 m; simdgroup_load(m, a + 64 * g);
    m.thread_elements() = m.thread_elements() * s;
    simdgroup_store(m, o + 64 * g);
}
kernel void matrix_times_constant(const device half *a [[buffer(0)]], device half *o [[buffer(1)]], uint g [[threadgroup_position_in_grid]]) {
    simdgroup_half8x8 m; simdgroup_load(m, a + 64 * g);
    m.thread_elements() = m.thread_elements() * 0.5h + 3.0h;
    simdgroup_store(m, o + 64 * g);
}
kernel void matrix_times_constant_same(const device half *a [[buffer(0)]], device half *o [[buffer(1)]],
                                       uint g [[threadgroup_position_in_grid]]) {
    simdgroup_half8x8 m; simdgroup_load(m, a + 64 * g);
    m.thread_elements()[0] = m.thread_elements()[0] * 0.5h + 3.0h;
    m.thread_elements()[1] = m.thread_elements()[1] * 0.5h + 3.0h;
    simdgroup_store(m, o + 64 * g);
}
kernel void matrix_terms(const device float *a [[buffer(0)]], device float *o [[buffer(1)]], constant float2 &s [[buffer(2)]],
                         uint g [[threadgroup_position_in_grid]]) {
    simdgroup_float8x8 m, n; simdgroup_load(m, a + 64 * g); simdgroup_load(n, a + 64 * g + 64);
    m.thread_elements() = m.thread_elements() * (s.x + s.y) - n.thread_elements() * s.y + s.y;
    simdgroup_store(m, o + 64 * g);
}
kernel void matrix_in_a_loop(const device float *a [[buffer(0)]], device float *o [[buffer(1)]], constant float2 &s [[buffer(2)]],
                             constant uint &k [[buffer(3)]], uint g [[threadgroup_position_in_grid]]) {
    simdgroup_float8x8 m; simdgroup_load(m, a + 64 * g);
    for (uint i = 0; i < k; ++i) m.thread_elements() = (i & 1) ? m.thread_elements() * s.x : -m.thread_elements() / s.y;
    simdgroup_store(m, o + 64 * g);
}
// As MPS applies its activation functions: one element after the other.
kernel void matrix_elements(const device float *a [[buffer(0)]], device float *o [[buffer(1)]], constant float &s [[buffer(2)]],
                            uint g [[threadgroup_position_in_grid]]) {
    simdgroup_float8x8 m; simdgroup_load(m, a + 64 * g);
    auto e = m.thread_elements() * s;
    for (uint i = 0; i < 2; ++i) e[i] = e[i] > 0.0f ? log(1.0f + e[i]) : tanh(e[i]);
    m.thread_elements() = e;
    simdgroup_store(m, o + 64 * g);
}

// A loop whose step and stride are components of vectors: the running product is a scalar all the same.
struct Walk { int3 step, stride, offset; int count; };
kernel void walk(const device float *a [[buffer(0)]], device float *o [[buffer(1)]], constant Walk &w [[buffer(2)]],
                 uint3 g [[thread_position_in_grid]]) {
    const int3 step = w.step, stride = w.stride * 3, offset = w.offset + int3(g);
    float sum = 0.0f;
    for (int i = int(g.x); i < w.count; i += step.x) sum += a[i * stride.x + offset.y] * a[(i + offset.x) * stride.x + step.y] + float(stride.z);
    o[g.x] = sum;
}

// Resources in an argument buffer: found through what the argument buffer holds, not through slots of their own.
struct Inner { float4 scale [[id(0)]]; device float4 *out [[id(1)]]; };
struct Table {
    array<texture2d<float>, 64> t [[id(0)]];
    texture2d<float, access::write> w [[id(64)]];
    constant Inner *inner [[id(65)]];
    float4 add [[id(66)]];
    sampler s [[id(67)]];
};
kernel void argument_buffer(constant Table &a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const float4 c = a.t[i].sample(a.s, float2(0.5), level(0)) * a.inner->scale + a.add;
    a.inner->out[i] = c;
    a.w.write(c, uint2(i % 8, i / 8));
}
// The content of one texture chooses the next: both differ between the threads of a group.
kernel void argument_buffer_chain(constant Table &a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const uint k = uint(a.t[i].sample(a.s, float2(0.5), level(0)).x * 64.0f + 0.5f) - 1;
    a.inner->out[i] = a.t[63 - k].sample(a.s, float2(0.5), level(0));
}
struct Few { texture2d<float> t [[id(0)]]; device float4 *out [[id(1)]]; sampler s [[id(2)]]; };
kernel void argument_buffer_small(constant Few &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    a.out[i] = a.t.sample(a.s, float2(0.5), level(0));
}

// A divergent stack deeper than 32 cannot fit 16 waves on A829. The group size
// is unknown until dispatch; smaller groups can still reach the barrier.
kernel void deep_barrier(device uint *data [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint x = data[i];
    threadgroup_barrier(mem_flags::mem_device);
#define STEP(n) if (x & 1u) { x = data[x & 255u]; n x = x * 3u + __COUNTER__; }
#define SIX(n) STEP(STEP(STEP(STEP(STEP(STEP(n))))))
    SIX(SIX(SIX(SIX(SIX(SIX())))))
#undef SIX
#undef STEP
    data[i] = x;
}

// Two stores through a, a nonzero constant level, a high texture index,
// and a fourth table above Tier 1. e only writes level zero.
kernel void mip_stores(texture2d<float, access::write> a [[texture(3)]],
                       texture2d<float, access::write> b [[texture(0)]],
                       texture2d<float, access::write> c [[texture(65)]],
                       texture2d<float, access::write> d [[texture(7)]],
                       texture2d<float, access::write> e [[texture(1)]],
                       uint i [[thread_position_in_grid]]) {
    uint2 p(i & 7, 0);
    a.write(float4(1), p, (i >> 3) & 3);
    b.write(float4(2), p, 2);
    c.write(float4(3), p, (i >> 3) & 3);
    a.write(float4(4), p + uint2(0, 1), (i >> 3) & 3);
    d.write(float4(5), p, (i >> 3) & 3);
    e.write(float4(6), p);
}

struct MipOut { texture2d<float, access::write> t [[id(0)]]; };
kernel void mip_indirect(constant MipOut &a [[buffer(1)]],
                         texture2d_array<float, access::write> layers [[texture(6)]],
                         texture3d<float, access::write> volume [[texture(2)]],
                         uint i [[thread_position_in_grid]]) {
    uint2 p(i >> 2, 0);
    a.t.write(float4(1), p, i & 3);
    layers.write(float4(2), p, 1, i & 3);
    volume.write(float4(3), uint3(p, 1), i & 3);
}

// With 65,537 groups the first lane of group 65,536 must write a one.
// Metal does not inherit Vulkan's 65,535-workgroup limit.
kernel void grid_high_bit(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]],
                          uint g [[threadgroup_position_in_grid]]) {
    out[i] = uint(g >= 65536u);
}
kernel void grid_zero(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = 0u;
}

// Writable parameter types, but only one slot is actually written.
kernel void alias_slots(device uint *a [[buffer(0)]], device uint *b [[buffer(1)]],
                        device uint *out [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    out[i] = a[i] + b[i] + out[i];
}
kernel void alias_bytes(device uchar4 *a [[buffer(0)]], device uchar *b [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    uchar3 v = a[i].xyz;
    b[i] = (v.x + 2u*v.y + v.z) >> 2;
}
kernel void alias_fixed(device uint *a [[buffer(0)]], device uint *b [[buffer(1)]]) {
    b[0] = a[1] + 1u;
}
kernel void alias_atomic(device uint *a [[buffer(0)]], device atomic_uint *b [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(b, a[i], memory_order_relaxed);
}
struct AliasTable { device uint *p [[id(0)]]; };
kernel void alias_unknown(constant AliasTable &table [[buffer(0)]], device uint *a [[buffer(1)]],
                          device uint *b [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    b[i] = table.p[i] + a[i];
}

// The upper half of integer products, scalar and vector, all signs and widths.
kernel void mul_hi_all(device const uint4 *a [[buffer(0)]], device const uint4 *b [[buffer(1)]], device uint4 *u [[buffer(2)]],
                       device int4 *s [[buffer(3)]], device ushort4 *h [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    u[i] = mulhi(a[i], b[i]);
    s[i] = mulhi(int4(a[i]), int4(b[i]));
    h[i] = mulhi(ushort4(a[i]), ushort4(b[i])) + ushort4(mulhi(short4(a[i]), short4(b[i])));
}

// Local arrays indexed at run time: a stack, a table of vectors, one too large for registers, one with half elements.
kernel void array_stack(device const uint *a [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint stack[32], sp = 0, sum = 0;
    for (uint k = 0; k < 200; k++) {
        const uint v = a[i * 200 + k];
        if (v & 1) stack[sp++ & 31] = v; else if (sp) sum = sum * 31 + stack[--sp & 31];
    }
    out[i] = sum + stack[a[i]]; // the last index is not bounded
}
kernel void array_table(device const uint *a [[buffer(0)]], device float4 *out [[buffer(1)]], device const float4 *t [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    float4 p[8], s = 0;
    for (uint k = 0; k < 8; k++) p[k] = t[i * 8 + k];
    for (uint k = 0; k < 9; k++) s = s * 0.5f + p[a[i * 9 + k] & 7];
    out[i] = s;
}
kernel void array_large(device const uint *a [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint h[100];
    for (uint k = 0; k < 100; k++) h[k] = a[k];
    uint s = i;
    for (uint k = 0; k < 40; k++) { s = h[s % 100] + k; h[(s >> 3) % 100] ^= s; }
    out[i] = s;
}

// The grid and its exact (possibly partial) extent survive a change of local size.
kernel void regroup_grid(device uint *out [[buffer(0)]], uint3 p [[thread_position_in_grid]],
                         uint3 n [[threads_per_grid]]) {
    out[(p.z*n.y+p.y)*n.x+p.x] = p.x + n.z;
}
#define OBSERVE(name, value) \
kernel void regroup_##name(device uint *out [[buffer(0)]], uint p [[thread_position_in_grid]], uint v [[value]]) { out[p] = v; }
OBSERVE(local, thread_position_in_threadgroup)
OBSERVE(index, thread_index_in_threadgroup)
OBSERVE(group, threadgroup_position_in_grid)
OBSERVE(size, threads_per_threadgroup)
OBSERVE(count, threadgroups_per_grid)
OBSERVE(lane, thread_index_in_simdgroup)
OBSERVE(quad, thread_index_in_quadgroup)
#undef OBSERVE
kernel void regroup_simd(device uint *out [[buffer(0)]], uint p [[thread_position_in_grid]]) {
    out[p] = simd_sum(p);
}
kernel void regroup_shared(device uint *out [[buffer(0)]], threadgroup uint *t [[threadgroup(0)]],
                           uint p [[thread_position_in_grid]]) {
    t[p & 31] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[p] = t[(p + 1) & 31];
}

// Dynamic limits keep the latch in the bitcode. The short prefix and
// first-exit reductions should each coalesce four adjacent scalar loads.
kernel void counted_prefix(const device float *a [[buffer(0)]], device float *b [[buffer(1)]],
                           constant uint &n [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    float s = 0;
    uint i = 0;
    do { s += a[g+i]; } while (++i != n);
    b[g] = s;
}
kernel void counted_break(const device float *a [[buffer(0)]], device float *b [[buffer(1)]],
                          constant uint &n [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    float s = 0;
    for (uint i = 0; i < n; ++i) {
        float x = a[g+i];
        if (x > 0.98f) break;
        s += x;
    }
    b[g] = s;
}
kernel void counted_stride(const device float *a [[buffer(0)]], device float *b [[buffer(1)]],
                           constant uint &n [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    float s = 0;
    for (uint i = g & 127u; i < n; i += 128)
        if (i != g) s += a[i];
    b[g] = s;
}

// No lane may dereference an absent table member. In particular, an AND
// with a lane predicate does not turn the null test into a bounds-only test.
struct OptionalInput { device const uint *p [[id(0)]]; uint n [[id(1)]]; uint enabled [[id(2)]]; };
kernel void guarded_pointer(constant OptionalInput &t [[buffer(0)]],
                            texture2d<uint, access::write> dst [[texture(0)]], uint i [[thread_position_in_grid]]) {
    if ((i < t.n) & (t.p != nullptr)) dst.write(uint4(*t.p), uint2(i, 0));
}
kernel void guarded_nested(constant OptionalInput &t [[buffer(0)]],
                           texture2d<uint, access::write> dst [[texture(0)]], uint i [[thread_position_in_grid]]) {
    if ((i < t.n) & (t.p != nullptr)) {
        if (t.enabled) dst.write(uint4(*t.p), uint2(i, 0));
    }
}
kernel void guarded_loop(constant OptionalInput &t [[buffer(0)]],
                         texture2d<uint, access::write> dst [[texture(0)]], uint i [[thread_position_in_grid]]) {
    uint v = 0;
    for (uint k = i; k < t.n; ++k) v = (v + *t.p) ^ k;
    dst.write(uint4(v), uint2(i, 0));
}

kernel void integer_sat(device const int4 *a [[buffer(0)]], device int4 *d [[buffer(1)]]) {
    d[0] = addsat(a[0], a[1]); d[1] = subsat(a[0], a[1]); d[2] = madsat(a[0], a[1], a[2]);
    d[3] = min3(a[0], a[1], a[2]) + max3(a[0], a[1], a[2]);
    d[4] = hadd(a[0], a[1]); d[5] = rhadd(a[0], a[1]); d[6] = madhi(a[0], a[1], a[2]);
}
kernel void integer_wide(device const ulong2 *a [[buffer(0)]], device ulong2 *d [[buffer(1)]]) {
    d[0] = mulhi(a[0], a[1]); d[1] = madsat(a[0], a[1], a[2]);
    d[2] = addsat(a[0], a[1]); d[3] = subsat(a[0], a[1]);
}

kernel void bfloat_convert(device const ulong4 *a [[buffer(0)]], device const float4 *x [[buffer(1)]],
                           device bfloat4 *d [[buffer(2)]], device int4 *i [[buffer(3)]]) {
    d[0] = bfloat4(a[0]); d[1] = bfloat4(long4(a[1])); d[2] = bfloat4(x[0]);
    i[0] = int4(d[0] + d[2]);
}
kernel void bfloat_multiply_add(device const bfloat *a [[buffer(0)]], device bfloat *d [[buffer(1)]]) {
    d[0] = a[0] * a[1] + a[2];
}

kernel void thread_atomic_ops(device const int *a [[buffer(0)]], device int *d [[buffer(1)]]) {
    thread atomic_int value;
    atomic_store_explicit(&value, a[0], memory_order_relaxed);
    d[0] = atomic_fetch_add_explicit(&value, a[1], memory_order_relaxed);
    d[1] = atomic_fetch_min_explicit(&value, a[2], memory_order_relaxed);
    int expected = a[3];
    d[2] = atomic_compare_exchange_weak_explicit(&value, &expected, a[4], memory_order_relaxed, memory_order_relaxed);
    d[3] = expected;
    d[4] = atomic_load_explicit(&value, memory_order_relaxed);
}
kernel void thread_atomic_float(device const float *a [[buffer(0)]], device float *d [[buffer(1)]]) {
    thread atomic_float value;
    atomic_store_explicit(&value, a[0], memory_order_relaxed);
    d[0] = atomic_fetch_sub_explicit(&value, a[1], memory_order_relaxed);
    d[1] = atomic_exchange_explicit(&value, a[2], memory_order_relaxed);
    d[2] = atomic_load_explicit(&value, memory_order_relaxed);
}

// The first vote only feeds a discarded optimizer hint. The second
// contributes to the output and must still exclude every regrouping.
kernel void regroup_assume(device uint *out [[buffer(0)]], uint p [[thread_position_in_grid]],
                           uint g [[threadgroup_position_in_grid]]) {
    bool same = __metal_is_uniform((g & 1) != 0);
    __builtin_assume(same);
    out[p] = g;
}
kernel void regroup_vote(device uint *out [[buffer(0)]], uint p [[thread_position_in_grid]],
                         uint g [[threadgroup_position_in_grid]]) {
    out[p] = g + uint(__metal_is_uniform((p & 1) != 0));
}

// Logical 32-lane groups, including the CTAs that share a physical tile.
kernel void regroup_ids(device uint *a [[buffer(0)]], device uint *out [[buffer(1)]],
                        uint3 p [[thread_position_in_grid]], uint3 n [[threads_per_grid]],
                        uint3 l [[thread_position_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]],
                        uint3 s [[threads_per_threadgroup]], uint3 c [[threadgroups_per_grid]],
                        uint i [[thread_index_in_threadgroup]]) {
    uint k = (p.z*n.y+p.y)*n.x+p.x;
    out[k] = a[k]+i+3*l.x+5*l.y+7*l.z+11*g.x+13*g.y+17*g.z+
             19*s.x+23*s.y+29*s.z+31*c.x+37*c.y+41*c.z;
}
kernel void regroup_quad_op(device uint *out [[buffer(0)]], uint p [[thread_position_in_grid]],
                            uint g [[threadgroup_position_in_grid]]) {
    out[p] = g + quad_shuffle_down(p, 1);
}

kernel void regroup_quad_vec(device float4 *out [[buffer(0)]], uint p [[thread_position_in_grid]]) {
    out[p] = quad_shuffle_down(float4(p, p+1, p+2, p+3), 1);
}
kernel void regroup_quad_mixed(device uint *out [[buffer(0)]], uint p [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    out[p] = quad_shuffle_down(p, 1) + lane;
}
kernel void regroup_quad_dynamic(device uint *out [[buffer(0)]], uint p [[thread_position_in_grid]],
                                 constant ushort &step [[buffer(1)]]) {
    out[p] = quad_shuffle_down(p, step);
}

// The interior of a row is contiguous; the scalar tail must still clamp.
kernel void grouped_row(const device uint *x [[buffer(0)]], device uint *y [[buffer(1)]],
                        constant uint2 &shape [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    uint s = 0;
    for (uint i = 0; i < shape.x; ++i)
        s += x[clamp(int(g) + int(i) - int(shape.x / 2), 0, int(shape.y) - 1)];
    y[g] = s;
}
// A non-power-of-two latch with 43 iterations, including a three-element tail.
kernel void grouped_fixed(const device uint *x [[buffer(0)]], device uint *y [[buffer(1)]],
                          uint g [[thread_position_in_grid]]) {
    uint s = 0;
    for (uint i = 0; i < 129; i += 3) s += x[g+i] * (i ^ 17u);
    y[g] = s;
}
kernel void grouped_votes(const device uint *x [[buffer(0)]], device uint *y [[buffer(1)]],
                          constant uint &n [[buffer(2)]], device atomic_uint *bins [[buffer(3)]],
                          uint g [[thread_position_in_grid]]) {
    for (uint i = 0; i < n; ++i) {
        uint z = x[g+i];
        y[g*n+i] = z;
        atomic_fetch_add_explicit(bins + (z & 255), 1u, memory_order_relaxed);
    }
}
kernel void grouped_used(device atomic_uint *bins [[buffer(0)]], device uint *y [[buffer(1)]],
                         constant uint &n [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    uint s = 0;
    for (uint i = 0; i < n; ++i) s += atomic_fetch_add_explicit(bins+g, 1u, memory_order_relaxed);
    y[g] = s;
}

kernel void shuffle_fill(device const float3 *a [[buffer(0)]], device float3 *d [[buffer(1)]],
                         uint i [[thread_index_in_threadgroup]], uint size [[dispatch_threads_per_threadgroup]]) {
    d[i] = simd_shuffle_and_fill_up(a[i], a[i + size], 2, 8)
         + simd_shuffle_and_fill_down(a[i], a[i + size], 1)
         + quad_shuffle_and_fill_up(a[i], a[i + size], 1, 2) + quad_shuffle_rotate_down(a[i], 1);
}
kernel void quad_votes_scan(device const uint *a [[buffer(0)]], device uint *d [[buffer(1)]],
                            uint i [[thread_index_in_threadgroup]]) {
    if (a[i]) {
        uint x = quad_prefix_exclusive_sum(a[i]) + quad_prefix_inclusive_product(a[i]);
        if (quad_ballot(a[i] > 1).any() && quad_all(a[i] != 9)) d[i] = x + quad_broadcast_first(a[i]);
    }
}

kernel void packed_color(device const rg11b10f<float3> *src [[buffer(0)]],
                         device const uint *packed [[buffer(1)]], device float4 *dst [[buffer(2)]],
                         device uint *bits [[buffer(3)]]) {
    dst[0] = float4(float3(src[0]), 1.0f);
    dst[1] = unpack_snorm10a2_to_float(packed[0]);
    bits[0] = pack_half_to_snorm10a2(half4(dst[0]));
}

fragment float4 texture_lod(texture2d_array<float> a [[texture(0)]], depthcube<float> b [[texture(1)]],
                            sampler s [[sampler(0)]], float4 pos [[position]]) {
    return float4(a.calculate_clamped_lod(s, pos.xy), a.calculate_unclamped_lod(s, pos.xy),
                  b.calculate_clamped_lod(s, pos.xyz), float(is_null_texture(b)));
}

kernel void exponent_parts(device const float4 *x [[buffer(0)]], device const half2 *y [[buffer(1)]],
                           device float4 *f [[buffer(2)]], device int4 *e [[buffer(3)]],
                           device half2 *h [[buffer(4)]], device int2 *i [[buffer(5)]]) {
    int4 fe; int2 he;
    f[0] = frexp(x[0], fe); e[0] = fe; e[1] = ilogb(x[1]); f[1] = nextafter(x[0], x[1]);
    h[0] = frexp(y[0], he); i[0] = he; i[1] = ilogb(y[1]); h[1] = nextafter(y[0], y[1]);
}

kernel void bitfields_wide(device const long2 *x [[buffer(0)]], device long2 *out [[buffer(1)]],
                           constant uint2 &range [[buffer(2)]]) {
    out[0] = extract_bits(x[0], range.x, range.y);
    out[1] = insert_bits(x[0], x[1], range.x, range.y);
}
#if __METAL_VERSION__ >= 410
kernel void spread_bits(device const uint2 *x [[buffer(0)]], device ulong *d [[buffer(1)]],
                        device uint2 *flat [[buffer(2)]]) {
    d[0] = interleave(x[0]); flat[0] = deinterleave(d[1]);
}
#endif

kernel void shared_exponent_color(device const rgb9e5<float3> *src [[buffer(0)]],
                                  device float3 *dst [[buffer(1)]]) {
    dst[0] = float3(src[0]);
}

kernel void inverse_hyperbolic(device const float4 *x [[buffer(0)]], device float4 *y [[buffer(1)]],
                               device const half2 *h [[buffer(2)]], device half2 *r [[buffer(3)]]) {
    y[0] = precise::asinh(x[0]); y[1] = precise::acosh(x[1]); y[2] = precise::atanh(x[2]);
    r[0] = asinh(h[0]); r[1] = acosh(h[1]); r[2] = atanh(h[2]);
}

kernel void float_atomic_device(device atomic_float *sum [[buffer(0)]], device float *old [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
    old[i] = atomic_fetch_add_explicit(sum, float(i), memory_order_relaxed);
}
kernel void float_atomic_shared(device float *out [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup atomic_float sum;
    if (!i) atomic_store_explicit(&sum, 0.0f, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = atomic_fetch_sub_explicit(&sum, 1.0f, memory_order_relaxed);
}

kernel void vector_trip(texture2d<half> src [[texture(0)]], texture2d<half,access::write> dst [[texture(1)]],
                        constant int &radius [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    constexpr sampler s(coord::pixel, filter::nearest, address::clamp_to_edge);
    half v = src.read(p).x;
    if (radius > 0) {
        int i = int(p.x) - radius;
        do { v = min(v, src.sample(s, float2(i, p.y)).x); } while (++i < int(p.x));
    }
    dst.write(half4(v), p);
}

kernel void dispatched_group_counts(device uint2 *out [[buffer(0)]],
                                    uint simds [[dispatch_simdgroups_per_threadgroup]],
                                    ushort quads [[dispatch_quadgroups_per_threadgroup]]) {
    out[0] = uint2(simds, quads);
}

// A descriptor must be valid in both interpretations in the same dispatch:
// varying and uniform uses share one source, as do a constant header and table.
struct ViewTable { uint4 words[256]; };
kernel void loop_buffer_views(device const uint4 *x [[buffer(0)]],
                              constant ViewTable &t [[buffer(1)]],
                              device uint4 *out [[buffer(2)]],
                              constant uint &trips [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    uint4 sum = x[i & 255] ^ t.words[0];
    for (uint k = 0; k < trips; ++k) {
        sum = (sum ^ x[(k * 5) & 255]) + t.words[(k + i) & 255];
    }
    out[i] = sum;
}
