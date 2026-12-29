// SPDX-License-Identifier: BSD-2-Clause-Patent
// Runs what the front end makes of single AIR operations on the CPU (kernel_run.hpp) and compares it with values from elsewhere:
// 128-bit integers and long double of the host. With an argument only the tests whose name contains it run.
#include "kernel_run.hpp"

#include <cmath>
#include <cstdio>
#include <random>

using namespace nm::air;
using namespace nm::air::test;

namespace {

int failures = 0, checks = 0;

using u128 = unsigned __int128;
using s128 = __int128;

u128 mask_of(uint32_t w) { return w == 128 ? ~u128(0) : (u128(1) << w) - 1; }
s128 sign_of(u128 v, uint32_t w) { return static_cast<s128>(v << (128 - w)) >> (128 - w); }

std::string hex(u128 v) {
    char s[48];
    std::snprintf(s, sizeof s, "%llx:%016llx", static_cast<unsigned long long>(v >> 64), static_cast<unsigned long long>(v));
    return s;
}

// Counts the lanes that are wrong and reports the first.
struct Check {
    std::string name;
    uint32_t wrong = 0, total = 0;
    std::string first;
    explicit Check(std::string n) : name(std::move(n)) {}
    void operator()(bool ok, const std::string &what) {
        ++total;
        if (!ok && !wrong++) first = what;
    }
    ~Check() {
        ++checks;
        if (!wrong) return;
        ++failures;
        std::printf("[FAIL] %s: %u of %u wrong, first: %s\n", name.c_str(), wrong, total, first.c_str());
    }
};

template <class F> void guarded(const std::string &name, F f) {
    try {
        f();
    } catch (const std::runtime_error &e) {
        ++failures;
        std::printf("[FAIL] %s: %s\n", name.c_str(), e.what());
    }
}

// ---- Integers of every width

constexpr Type I32x2{Scalar::Int, 32, 2}, I32x3{Scalar::Int, 32, 3}, I32x4{Scalar::Int, 32, 4};
constexpr uint32_t kLanes = 512;

// Random values of w bits, many of them near the ends of the range.
std::vector<u128> values(uint32_t w, uint32_t seed) {
    std::mt19937_64 r(seed * 1000 + w);
    std::vector<u128> v(kLanes);
    for (u128 &x : v) {
        x = (u128(r()) << 64 | r()) >> (r() % 128);
        switch (r() % 8) {
            case 0: x = r() % 4; break;
            case 1: x = ~u128(r() % 4); break;
            case 2: x = (u128(1) << (w - 1)) + (r() % 3) - 1; break;
            default: break;
        }
        x &= mask_of(w);
    }
    return v;
}
std::vector<Bytes> words(const std::vector<u128> &v) { // As two inputs, low and high
    std::vector<uint64_t> lo(v.size()), hi(v.size());
    for (size_t i = 0; i < v.size(); ++i) { lo[i] = static_cast<uint64_t>(v[i]); hi[i] = static_cast<uint64_t>(v[i] >> 64); }
    return {to_bytes(lo), to_bytes(hi)};
}

struct IntFn {
    const char *name;
    std::function<uint32_t(Kernel &, Type, uint32_t, uint32_t, uint32_t)> emit; // x, y, n (n < w) -> value of the same type
    std::function<u128(u128, u128, uint32_t, uint32_t)> want;                   // x, y, n, w
    uint32_t most = 128;                                                        // Widths up to this one
    uint32_t step = 1;                                                          // Only multiples of this width
};

IntFn binary(const char *name, uint32_t opcode, std::function<u128(u128, u128, uint32_t, uint32_t)> want, uint32_t most = 128, bool shift = false) {
    return {name, [=](Kernel &k, Type t, uint32_t x, uint32_t y, uint32_t n) { return k.bin(opcode, t, x, shift ? n : y); }, std::move(want), most, 1};
}
IntFn compare(const char *name, uint32_t predicate, std::function<u128(u128, u128, uint32_t, uint32_t)> want) {
    return {name, [=](Kernel &k, Type t, uint32_t x, uint32_t y, uint32_t) {
        const uint32_t c = k.op(InstKind::Cmp, predicate, I1.of(t.n), {x, y});
        return t.bits == 1 ? c : k.cast(1, t, c);
    }, std::move(want), 128, 1};
}
std::string suffix(Type t) { return (t.n > 1 ? "v" + std::to_string(t.n) : "") + "i" + std::to_string(t.bits); }
IntFn intrinsic(const char *name, uint32_t args, std::function<u128(u128, u128, uint32_t, uint32_t)> want, bool amount = false, uint32_t step = 1) {
    const std::string base = std::string("llvm.") + name + ".";
    return {name, [=](Kernel &k, Type t, uint32_t x, uint32_t y, uint32_t n) {
        Kernel::Values v{x, amount ? n : y, n};
        v.resize(args);
        return k.call(base + suffix(t), t, v, std::vector<Type>(args, t));
    }, std::move(want), 64, step};
}
IntFn flagged(const char *name, std::function<u128(u128, u128, uint32_t, uint32_t)> want) { // The wrapped result if it did not wrap, else its complement
    const std::string base = std::string("llvm.") + name + ".with.overflow.";
    return {name, [=](Kernel &k, Type t, uint32_t x, uint32_t y, uint32_t) {
        const uint32_t r = k.call_pair(base + suffix(t), t, I1.of(t.n), {x, y}, {t, t});
        const uint32_t v = k.extract(r, 0, t), over = k.extract(r, 1, I1.of(t.n));
        return k.bin(12, t, v, t.bits == 1 ? over : k.cast(2, t, over));
    }, std::move(want), 64, 1};
}

u128 clamp_s(s128 v, uint32_t w) { // v fits in 128 bits: w <= 64
    const s128 top = static_cast<s128>(mask_of(w - 1));
    return static_cast<u128>(v > top ? top : v < -top - 1 ? -top - 1 : v);
}
u128 with_flag(s128 v, uint32_t w, bool is_signed) {
    const u128 r = static_cast<u128>(v) & mask_of(w);
    const bool over = is_signed ? sign_of(r, w) != v : v < 0 || static_cast<u128>(v) > mask_of(w);
    return over ? ~r : r;
}

std::vector<IntFn> int_functions() {
    using U = u128;
    using N = uint32_t;
    auto s = [](U v, N w) { return sign_of(v, w); };
    std::vector<IntFn> f = {
        binary("add", 0, [](U x, U y, N, N) { return x + y; }),
        binary("sub", 1, [](U x, U y, N, N) { return x - y; }),
        binary("mul", 2, [](U x, U y, N, N) { return x * y; }),
        binary("udiv", 3, [](U x, U y, N, N) { return x / y; }, 64),
        binary("sdiv", 4, [=](U x, U y, N, N w) { return U(s(x, w) / s(y, w)); }, 64),
        binary("urem", 5, [](U x, U y, N, N) { return x % y; }, 64),
        binary("srem", 6, [=](U x, U y, N, N w) { return U(s(x, w) % s(y, w)); }, 64),
        binary("shl", 7, [](U x, U, N n, N) { return x << n; }, 128, true),
        binary("lshr", 8, [](U x, U, N n, N) { return x >> n; }, 128, true),
        binary("ashr", 9, [=](U x, U, N n, N w) { return U(s(x, w) >> n); }, 128, true),
        binary("and", 10, [](U x, U y, N, N) { return x & y; }),
        binary("or", 11, [](U x, U y, N, N) { return x | y; }),
        binary("xor", 12, [](U x, U y, N, N) { return x ^ y; }),
        compare("eq", 32, [](U x, U y, N, N) { return U(x == y); }),
        compare("ne", 33, [](U x, U y, N, N) { return U(x != y); }),
        compare("ugt", 34, [](U x, U y, N, N) { return U(x > y); }),
        compare("uge", 35, [](U x, U y, N, N) { return U(x >= y); }),
        compare("ult", 36, [](U x, U y, N, N) { return U(x < y); }),
        compare("ule", 37, [](U x, U y, N, N) { return U(x <= y); }),
        compare("sgt", 38, [=](U x, U y, N, N w) { return U(s(x, w) > s(y, w)); }),
        compare("sge", 39, [=](U x, U y, N, N w) { return U(s(x, w) >= s(y, w)); }),
        compare("slt", 40, [=](U x, U y, N, N w) { return U(s(x, w) < s(y, w)); }),
        compare("sle", 41, [=](U x, U y, N, N w) { return U(s(x, w) <= s(y, w)); }),
        {"select", [](Kernel &k, Type t, uint32_t x, uint32_t y, uint32_t n) {
            return k.op(InstKind::Select, 0, t, {k.op(InstKind::Cmp, 40, I1.of(t.n), {x, n}), x, y});
        }, [=](U x, U y, N n, N w) { return s(x, w) < s(n, w) ? x : y; }, 128, 1},
        {"constants", [](Kernel &k, Type t, uint32_t x, uint32_t, uint32_t) { // (x + -2) * 3 ^ smallest
            return k.bin(12, t, k.bin(2, t, k.bin(0, t, x, k.constant(t, ~0ull - 1)), k.constant(t, 3)), k.constant(t, t.bits > 64 ? 5 : 1ull << (t.bits - 1)));
        }, [](U x, U, N, N w) { return (x + (w > 64 ? U(~0ull - 1) : U(-2))) * 3 ^ (w > 64 ? U(5) : U(1) << (w - 1)); }, 128, 1},
        intrinsic("umin", 2, [](U x, U y, N, N) { return x < y ? x : y; }),
        intrinsic("umax", 2, [](U x, U y, N, N) { return x > y ? x : y; }),
        intrinsic("smin", 2, [=](U x, U y, N, N w) { return s(x, w) < s(y, w) ? x : y; }),
        intrinsic("smax", 2, [=](U x, U y, N, N w) { return s(x, w) > s(y, w) ? x : y; }),
        intrinsic("abs", 1, [=](U x, U, N, N w) { return s(x, w) < 0 ? -x : x; }),
        intrinsic("ctpop", 1, [](U x, U, N, N) { U n = 0; for (; x; x >>= 1) n += x & 1; return n; }),
        intrinsic("ctlz", 1, [](U x, U, N, N w) { U n = w; for (; x; x >>= 1) --n; return n; }),
        intrinsic("cttz", 1, [](U x, U, N, N w) { U n = 0; while (n < w && !(x >> n & 1)) ++n; return n; }),
        intrinsic("bitreverse", 1, [](U x, U, N, N w) { U r = 0; for (N i = 0; i < w; ++i) r = r << 1 | (x >> i & 1); return r; }),
        intrinsic("bswap", 1, [](U x, U, N, N w) { U r = 0; for (N i = 0; i < w; i += 8) r = r << 8 | (x >> i & 255); return r; }, false, 16),
        intrinsic("fshl", 3, [](U x, U y, N n, N w) { return n ? x << n | y >> (w - n) : x; }),
        intrinsic("fshr", 3, [](U x, U y, N n, N w) { return n ? x << (w - n) | y >> n : y; }),
        intrinsic("uadd.sat", 2, [](U x, U y, N, N w) { return x + y > mask_of(w) ? mask_of(w) : x + y; }),
        intrinsic("usub.sat", 2, [](U x, U y, N, N) { return x > y ? x - y : 0; }),
        intrinsic("sadd.sat", 2, [=](U x, U y, N, N w) { return clamp_s(s(x, w) + s(y, w), w); }),
        intrinsic("ssub.sat", 2, [=](U x, U y, N, N w) { return clamp_s(s(x, w) - s(y, w), w); }),
        intrinsic("ushl.sat", 2, [](U x, U, N n, N w) { return x << n > mask_of(w) ? mask_of(w) : x << n; }, true),
        intrinsic("sshl.sat", 2, [=](U x, U, N n, N w) { return clamp_s(s(x, w) * (s128(1) << n), w); }, true),
        flagged("uadd", [](U x, U y, N, N w) { return with_flag(s128(x + y), w, false); }),
        flagged("usub", [](U x, U y, N, N w) { return with_flag(s128(x - y), w, false); }),
        flagged("umul", [](U x, U y, N, N w) { const U r = x * y; return r > mask_of(w) ? ~r : r; }),
        flagged("sadd", [=](U x, U y, N, N w) { return with_flag(s(x, w) + s(y, w), w, true); }),
        flagged("ssub", [=](U x, U y, N, N w) { return with_flag(s(x, w) - s(y, w), w, true); }),
        flagged("smul", [=](U x, U y, N, N w) { return with_flag(s(x, w) * s(y, w), w, true); }),
    };
    return f;
}

// Metal's own integer functions: 8, 16, 32 and 64 bits.
std::vector<IntFn> metal_int_functions() {
    using U = u128;
    using S = s128;
    using N = uint32_t;
    auto fn = [](const char *name, const char *sign, uint32_t args, std::function<U(U, U, N, N)> want) { // (x, y, n)
        const std::string base = std::string("air.") + name + "." + sign + ".";
        return IntFn{name, [=](Kernel &k, Type t, uint32_t x, uint32_t y, uint32_t n) {
            Kernel::Values v{x, y, n};
            v.resize(args);
            return k.call(base + suffix(t), t, v, std::vector<Type>(args, t));
        }, std::move(want), 64, 1};
    };
    auto s = [](U v, N w) { return sign_of(v, w); };
    auto count = [](Kernel &k, Type t, uint32_t y, uint32_t n) { // y % (w - n + 1), as uint
        return k.cast(t.bits == 32 ? 11 : t.bits < 32 ? 1 : 0, I32, k.bin(5, t, y, k.bin(1, t, k.constant(t, t.bits + 1), n)));
    };
    auto number = [](U y, N n, N w) { return static_cast<N>(y % (w - n + 1)); };
    auto low = [](N bits) { return bits ? mask_of(bits) : U(0); };
    auto field = [=](const char *name, const char *sign, bool insert, std::function<U(U, U, N, N)> want) {
        const std::string base = std::string("air.") + name + "." + sign + ".";
        return IntFn{name, [=](Kernel &k, Type t, uint32_t x, uint32_t y, uint32_t n) {
            const uint32_t off = k.cast(t.bits == 32 ? 11 : t.bits < 32 ? 1 : 0, I32, n), c = count(k, t, y, n);
            return insert ? k.call(base + suffix(t), t, {x, y, off, c}, {t, t, I32, I32}) : k.call(base + suffix(t), t, {x, off, c}, {t, I32, I32});
        }, std::move(want), 64, 1};
    };
    auto median = [](auto a, auto b, auto c) { return std::max(std::min(a, b), std::min(std::max(a, b), c)); };
    return {
        fn("add_sat", "u", 2, [](U x, U y, N, N w) { return std::min(x + y, mask_of(w)); }),
        fn("add_sat", "s", 2, [=](U x, U y, N, N w) { return clamp_s(s(x, w) + s(y, w), w); }),
        fn("sub_sat", "u", 2, [](U x, U y, N, N) { return x > y ? x - y : 0; }),
        fn("sub_sat", "s", 2, [=](U x, U y, N, N w) { return clamp_s(s(x, w) - s(y, w), w); }),
        fn("hadd", "u", 2, [](U x, U y, N, N) { return (x + y) >> 1; }),
        fn("hadd", "s", 2, [=](U x, U y, N, N w) { return U((s(x, w) + s(y, w)) >> 1); }),
        fn("rhadd", "u", 2, [](U x, U y, N, N) { return (x + y + 1) >> 1; }),
        fn("rhadd", "s", 2, [=](U x, U y, N, N w) { return U((s(x, w) + s(y, w) + 1) >> 1); }),
        fn("mul_hi", "u", 2, [](U x, U y, N, N w) { return x * y >> w; }),
        fn("mul_hi", "s", 2, [=](U x, U y, N, N w) { return U(s(x, w) * s(y, w) >> w); }),
        fn("mad_hi", "u", 3, [](U x, U y, N n, N w) { return (x * y >> w) + n; }),
        fn("mad_hi", "s", 3, [=](U x, U y, N n, N w) { return U((s(x, w) * s(y, w) >> w) + n); }),
        fn("mad_sat", "u", 3, [](U x, U y, N n, N w) { return std::min(x * y + n, mask_of(w)); }),
        fn("mad_sat", "s", 3, [=](U x, U y, N n, N w) { return clamp_s(s(x, w) * s(y, w) + n, w); }),
        fn("min3", "u", 3, [](U x, U y, N n, N) { return std::min(std::min(x, y), U(n)); }),
        fn("min3", "s", 3, [=](U x, U y, N n, N w) { return U(std::min(std::min(s(x, w), s(y, w)), S(n))); }),
        fn("max3", "u", 3, [](U x, U y, N n, N) { return std::max(std::max(x, y), U(n)); }),
        fn("max3", "s", 3, [=](U x, U y, N n, N w) { return U(std::max(std::max(s(x, w), s(y, w)), S(n))); }),
        fn("median3", "u", 3, [=](U x, U y, N n, N) { return median(x, y, U(n)); }),
        fn("median3", "s", 3, [=](U x, U y, N n, N w) { return U(median(s(x, w), s(y, w), S(n))); }),
        {"mad_sat with a large last term", [](Kernel &k, Type t, uint32_t x, uint32_t y, uint32_t) {
            return k.call("air.mad_sat.s." + suffix(t), t, {x, y, x}, {t, t, t});
        }, [=](U x, U y, N, N w) { return clamp_s(s(x, w) * s(y, w) + s(x, w), w); }, 64, 1},
        {"unsigned mad_sat with a large last term", [](Kernel &k, Type t, uint32_t x, uint32_t y, uint32_t) {
            return k.call("air.mad_sat.u." + suffix(t), t, {y, x, x}, {t, t, t});
        }, [](U x, U y, N, N w) { return std::min(x * y + x, mask_of(w)); }, 64, 1},
        field("extract_bits", "u", false, [=](U x, U y, N n, N w) { return x >> n & low(number(y, n, w)); }),
        field("extract_bits", "s", false, [=](U x, U y, N n, N w) { const N c = number(y, n, w); return c ? U(sign_of(x >> n & low(c), c)) : 0; }),
        field("insert_bits", "u", true, [=](U x, U y, N n, N w) { const U m = low(number(y, n, w)) << n; return (x & ~m) | (y << n & m); }),
        field("insert_bits", "s", true, [=](U x, U y, N n, N w) { const U m = low(number(y, n, w)) << n; return (x & ~m) | (y << n & m); }),
    };
}

void test_int_widths(uint32_t w, uint32_t lanes, const std::vector<IntFn> &all = int_functions()) {
    const std::vector<u128> x = values(w, 1), raw = values(w, 2);
    std::vector<u128> y = raw, n = raw;
    for (size_t i = 0; i < y.size(); ++i) { // No division by zero, no smallest / -1, no shift by the width
        if (!y[i] || (w > 1 && y[i] == mask_of(w))) y[i] = 1;
        n[i] = raw[(i + 7) % raw.size()] % w;
    }
    std::vector<const IntFn *> f;
    for (const IntFn &q : all) if (w <= q.most && w % q.step == 0) f.push_back(&q);
    const uint32_t threads = kLanes / lanes, per_kernel = 12;
    std::vector<Bytes> in;
    for (const std::vector<u128> *v : {&x, &std::as_const(y), &std::as_const(n)}) for (Bytes &b : words(*v)) in.push_back(std::move(b));
    const Type wide = I64.of(lanes), t = Type{Scalar::Int, w}.of(lanes);
    for (size_t first = 0; first < f.size(); first += per_kernel) {
        const size_t end = std::min(f.size(), first + per_kernel);
        const std::string where = suffix(t) + " " + f[first]->name + " ... " + f[end - 1]->name;
        guarded(where, [&] {
            Kernel k;
            const std::vector<Bytes> r = k.run(std::vector<Type>(6, wide), in, std::vector<Type>((end - first) * 2, wide), threads,
                                               [&](Kernel &q, const Kernel::Values &v) {
                auto make = [&](uint32_t lo, uint32_t hi) {
                    if (w <= 64) return q.cast(0, t, lo);
                    const Type big{Scalar::Int, 128};
                    const uint32_t a = q.bin(11, big, q.cast(1, big, lo), q.bin(7, big, q.cast(1, big, hi), q.constant(big, 64)));
                    return w == 128 ? a : q.cast(0, t, a);
                };
                const uint32_t a = make(v[0], v[1]), b = make(v[2], v[3]), c = make(v[4], v[5]);
                Kernel::Values out;
                for (size_t i = first; i < end; ++i) {
                    const uint32_t e = f[i]->emit(q, t, a, b, c);
                    out.push_back(q.cast(w > 64 ? 0 : w == 64 ? 11 : 1, wide, e));                                             // zext
                    out.push_back(w > 64 ? q.cast(0, wide, q.bin(8, t, e, q.constant(t, 64))) : q.cast(w == 64 ? 11 : 2, wide, e)); // sext, or the high word
                }
                return out;
            });
            for (size_t i = first; i < end; ++i) {
                Check ok(suffix(t) + " " + f[i]->name);
                const std::vector<uint64_t> lo = from_bytes<uint64_t>(r[(i - first) * 2]), hi = from_bytes<uint64_t>(r[(i - first) * 2 + 1]);
                const uint32_t stride = lanes == 3 ? 4 : lanes;
                for (uint32_t th = 0; th < threads; ++th) for (uint32_t l = 0; l < lanes; ++l) {
                    const uint32_t e = th * stride + l;
                    if (e >= kLanes) continue;
                    const u128 want = f[i]->want(x[e], y[e], static_cast<uint32_t>(n[e]), w) & mask_of(w);
                    const uint64_t second = static_cast<uint64_t>(w > 64 ? want >> 64 : static_cast<u128>(sign_of(want, w)));
                    ok(lo[e] == static_cast<uint64_t>(want) && hi[e] == second, hex(x[e]) + ", " + hex(y[e]) + ", " + std::to_string(static_cast<uint32_t>(n[e])) +
                       " gave " + hex(u128(hi[e]) << 64 | lo[e]) + ", expected " + hex(u128(second) << 64 | static_cast<uint64_t>(want)));
                }
            }
        });
    }
}

// An integer of w bits is (w + 7) / 8 bytes in memory, and nothing beside them changes.
void test_int_memory(uint32_t w, uint32_t align) {
    const std::vector<u128> x = values(w, 3);
    std::vector<uint32_t> place(kLanes);
    for (uint32_t i = 0; i < kLanes; ++i) place[i] = i * 16 + i % 8 / align * align;
    const Type t{Scalar::Int, w};
    const uint32_t bytes = (w + 7) / 8;
    guarded("memory of i" + std::to_string(w), [&] {
        Kernel k;
        std::vector<Bytes> after;
        const std::vector<Bytes> r = k.run({I64.of(2), I64, I32}, {Bytes(kLanes * 16, 0xa5), words(x)[0], to_bytes(place)}, {I64, I64}, kLanes,
                                           [&](Kernel &q, const Kernel::Values &v) {
            const uint32_t p = q.gep(t, q.buffer(0), v[2], 1);
            q.store(p, q.cast(w == 64 ? 11 : 0, t, v[1]), align);
            const uint32_t l = q.local(I64.of(2)), lp = q.gep(t, l, q.bin(10, I32, v[2], q.constant(I32, 7)), 0);
            q.store(lp, q.cast(w == 64 ? 11 : 0, t, v[1]), align);
            return Kernel::Values{q.cast(w == 64 ? 11 : 1, I64, q.load(t, p, align)), q.cast(w == 64 ? 11 : 1, I64, q.load(t, lp, align))};
        }, &after);
        Bytes want(kLanes * 16, 0xa5);
        const std::vector<uint64_t> back = from_bytes<uint64_t>(r[0]), local = from_bytes<uint64_t>(r[1]);
        Check ok("i" + std::to_string(w) + " in memory, align " + std::to_string(align));
        for (uint32_t i = 0; i < kLanes; ++i) {
            const uint64_t v = static_cast<uint64_t>(x[i]);
            std::memcpy(&want[place[i]], &v, bytes);
            ok(back[i] == v && local[i] == v, hex(v) + " came back as " + hex(back[i]) + " and " + hex(local[i]));
            ok(!std::memcmp(&want[i * 16], &after[0][i * 16], 16), "bytes around " + std::to_string(place[i]));
        }
    });
}

// <8 x i1> and i8, <2 x i4> and i8, ...: the first lane is the lowest.
void test_bitcast(uint32_t lanes, uint32_t w) {
    const uint32_t total = lanes * w;
    const std::vector<u128> x = values(total, 4);
    guarded("bitcast", [&] {
        Kernel k;
        const Type whole{Scalar::Int, total}, parts = Type{Scalar::Int, w}.of(lanes);
        const std::vector<Bytes> r = k.run({I64}, {words(x)[0]}, {I64, I64}, kLanes, [&](Kernel &q, const Kernel::Values &v) {
            const uint32_t p = q.cast(11, parts, q.cast(total == 64 ? 11 : 0, whole, v[0]));
            uint32_t sum = q.constant(I64, 0); // lane i, shifted to its place
            for (uint32_t i = 0; i < lanes; ++i) {
                const uint32_t e = q.op(InstKind::ExtractElement, 0, parts.of(1), {p, q.constant(I32, i)});
                sum = q.bin(11, I64, sum, q.bin(7, I64, q.cast(1, I64, e), q.constant(I64, i * w)));
            }
            const uint32_t back = q.cast(11, whole, p);
            return Kernel::Values{sum, total == 64 ? back : q.cast(1, I64, back)};
        });
        const std::vector<uint64_t> a = from_bytes<uint64_t>(r[0]), b = from_bytes<uint64_t>(r[1]);
        Check ok("i" + std::to_string(total) + " as " + suffix(parts));
        for (uint32_t i = 0; i < kLanes; ++i) ok(a[i] == x[i] && b[i] == x[i], hex(x[i]) + " gave " + hex(a[i]) + " and " + hex(b[i]));
    });
}

// A loop counter of w bits that wraps, and a switch on it.
void test_int_loop(uint32_t w) {
    const Type t{Scalar::Int, w};
    std::vector<uint32_t> start(kLanes);
    for (uint32_t i = 0; i < kLanes; ++i) start[i] = i;
    guarded("loop", [&] {
        Kernel k;
        const std::vector<Bytes> r = k.run({I32}, {to_bytes(start)}, {I32}, kLanes, [&](Kernel &q, const Kernel::Values &v) {
            // do { sum = sum * 3 + iv + (iv == 0 ? 5 : iv == -1 ? 9 : 1); iv += 3; } while (++n != 12)
            const uint32_t first = w == 32 ? v[0] : q.cast(0, t, v[0]), zero = q.constant(I32, 0);
            const uint32_t head = q.block(), low = q.block(), high = q.block(), other = q.block(), tail = q.block(), done = q.block();
            q.branch(head);
            q.at(head);
            const uint32_t iv = q.phi(t, {{first, 0}, {0, tail}}), sum = q.phi(I32, {{zero, 0}, {0, tail}}), n = q.phi(I32, {{zero, 0}, {0, tail}});
            q.switch_on(iv, other, {{0, low}, {~0ull, high}});
            for (uint32_t b : {low, high, other}) {
                q.at(b);
                q.branch(tail);
            }
            q.at(tail);
            const uint32_t add = q.phi(I32, {{q.constant(I32, 5), low}, {q.constant(I32, 9), high}, {q.constant(I32, 1), other}});
            const uint32_t s = q.bin(0, I32, q.bin(0, I32, q.bin(2, I32, sum, q.constant(I32, 3)), w == 32 ? iv : q.cast(1, I32, iv)), add);
            const uint32_t m = q.bin(0, I32, n, q.constant(I32, 1)), next = q.bin(0, t, iv, q.constant(t, 3));
            q.set_phi(iv, 1, next);
            q.set_phi(sum, 1, s);
            q.set_phi(n, 1, m);
            q.branch(q.op(InstKind::Cmp, 33, I1, {m, q.constant(I32, 12)}), head, done);
            q.at(done);
            return Kernel::Values{s};
        });
        const std::vector<uint32_t> got = from_bytes<uint32_t>(r[0]);
        Check ok("loop over i" + std::to_string(w));
        for (uint32_t i = 0; i < kLanes; ++i) {
            const uint32_t m = static_cast<uint32_t>(mask_of(w));
            uint32_t iv = i & m, sum = 0;
            for (int j = 0; j < 12; ++j, iv = (iv + 3) & m) sum = sum * 3 + iv + (iv == 0 ? 5 : iv == m ? 9 : 1);
            ok(got[i] == sum, std::to_string(i) + " gave " + std::to_string(got[i]) + ", expected " + std::to_string(sum));
        }
    });
}

void test_integers() {
    for (uint32_t w = 1; w <= 64; ++w) test_int_widths(w, 1);
    for (uint32_t w : {65u, 66u, 96u, 127u, 128u}) test_int_widths(w, 1);
    for (uint32_t w : {1u, 3u, 8u, 13u, 16u, 31u, 32u, 33u, 64u}) for (uint32_t n : {2u, 3u, 4u}) test_int_widths(w, n);
    for (uint32_t w = 1; w <= 64; ++w) {
        test_int_memory(w, 1);
        test_int_memory(w, w <= 8 ? 1 : w <= 16 ? 2 : w <= 32 ? 4 : 8);
    }
    for (auto [n, w] : {std::pair{2u, 1u}, {4u, 1u}, {8u, 1u}, {16u, 1u}, {2u, 4u}, {2u, 3u}, {3u, 5u}, {4u, 8u}, {8u, 8u}, {4u, 16u}, {2u, 32u}, {2u, 16u}, {3u, 21u}}) test_bitcast(n, w);
    for (uint32_t w = 2; w <= 32; ++w) test_int_loop(w);
}

void test_metal_integers() {
    std::vector<IntFn> all = metal_int_functions(), lanewise = all;
    lanewise.resize(all.size() - 4); // Offset and count of a bit field are scalars
    for (uint32_t w : {8u, 16u, 32u, 64u}) {
        test_int_widths(w, 1, all);
        for (uint32_t n : {2u, 3u, 4u}) test_int_widths(w, n, lanewise);
    }
}

// ---- Floating point. The interpreter gets rcp, sqrt, exp2, ... wrong by as much as an Adreno 829 does (NirExec::hardware)

constexpr uint32_t kFloats = 16384;
using Real = long double;

uint32_t bits_of(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
float from_bits(uint32_t u) { float v; std::memcpy(&v, &u, 4); return v; }
float flushed(float v) { return std::fpclassify(v) == FP_SUBNORMAL ? std::copysign(0.0f, v) : v; }
bool same(float a, float b) { return bits_of(a) == bits_of(b) || (std::isnan(a) && std::isnan(b)); }
std::string show(float v) {
    char s[64];
    std::snprintf(s, sizeof s, "%a", static_cast<double>(v));
    return s;
}
float from_half(uint16_t h) { return _mesa_half_to_float(h); }
// The nearest half of a value that is known more exactly; ties to even.
uint16_t to_half(Real v) {
    if (std::isnan(v)) return 0x7e00;
    const uint16_t sign = std::signbit(v) ? 0x8000 : 0;
    const Real a = std::fabs(v);
    if (a >= 65520.0L) return sign | 0x7c00;
    int e = a > 0 ? std::max(std::ilogb(a), -14) : -14;
    const int m = static_cast<int>(std::nearbyint(std::ldexp(a, 10 - e))); // Default rounding: ties to even
    return static_cast<uint16_t>(sign + m + ((e + 14) << 10));
}

const float kSpecials[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 2.0f, -2.0f, 3.0f, -3.0f, 1.5f, -2.5f, INFINITY, -INFINITY, NAN, 0x1p-126f, -0x1p-126f, 0x1.fffffep127f, -0x1.fffffep127f,
                           0x1p-149f, 0x1p23f, 0x1.000002p0f, 0x1.fffffep-1f, 0x1.fffffep-2f, 1e10f, -1e-10f, 16777216.0f, 8388609.0f, 0.4142135f, 2.4142137f, 0.625f, 88.8f};

struct Range { double lo, hi; bool logarithmic; }; // Logarithmic: of the magnitude, both signs if lo is negative

std::vector<float> floats(Range r, uint32_t seed) {
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<double> u(0, 1);
    std::vector<float> v(kFloats);
    for (float &x : v) {
        const double t = u(g);
        if (!r.logarithmic) x = static_cast<float>(r.lo + (r.hi - r.lo) * t);
        else x = static_cast<float>(std::exp(std::log(std::fabs(r.lo)) + (std::log(r.hi) - std::log(std::fabs(r.lo))) * t)) * (r.lo < 0 && (g() & 1) ? -1.0f : 1.0f);
    }
    return v;
}
constexpr uint32_t kSpecialPairs = std::size(kSpecials) * std::size(kSpecials);
void add_specials(std::vector<float> &x, std::vector<float> &y) {
    for (uint32_t i = 0; i < kSpecialPairs; ++i) { x[i] = kSpecials[i % std::size(kSpecials)]; y[i] = kSpecials[i / std::size(kSpecials)]; }
}

uint32_t compiled_size(const std::string &name, uint32_t args, bool fast) { // Instructions of a kernel with nothing but this function
    Kernel k;
    k.fast_math = fast;
    k.run(std::vector<Type>(args, F32), std::vector<Bytes>(args), {F32}, 1, [&](Kernel &q, const Kernel::Values &v) {
        return Kernel::Values{q.call("air." + name + ".f32", F32, v, std::vector<Type>(args, F32), fast ? kFast : 0)};
    });
    return k.compiled.reflection.sizedwords / 2;
}

std::vector<float> run_float(const std::string &name, uint32_t args, const std::vector<std::vector<float>> &in, uint32_t lanes = 1, bool fast = false) {
    Kernel k;
    k.hardware = true;
    k.fast_math = fast;
    std::vector<Bytes> data;
    for (uint32_t i = 0; i < args; ++i) data.push_back(to_bytes(in[i]));
    const Type t = F32.of(lanes);
    const std::string full = name[0] == '/' ? "" : "air." + name + (lanes > 1 ? ".v" + std::to_string(lanes) + "f32" : ".f32");
    return from_bytes<float>(k.run(std::vector<Type>(args, t), data, {t}, kFloats / lanes, [&](Kernel &q, const Kernel::Values &v) {
        return Kernel::Values{name[0] == '/' ? q.bin(4, t, v[0], v[1], fast ? kFast : 0) : q.call(full, t, v, std::vector<Type>(args, t), fast ? kFast : 0)};
    })[0]);
}

// Results that must be right to the last bit; denormal numbers count as zero.
void test_exact_floats() {
    struct Exact { const char *name; uint32_t args; Range range; std::function<float(float, float, float)> want; };
    const Range medium{-0x1p-20, 0x1p20, true}, wide{-0x1p-120, 0x1p120, true}, close{-0x1p-3, 0x1p3, true};
    const std::vector<Exact> all = {
        {"/", 2, close, [](float x, float y, float) { return x / y; }},
        {"/ ", 2, wide, [](float x, float y, float) { return x / y; }},
        {"sqrt", 1, {0x1p-126, 0x1p127, true}, [](float x, float, float) { return std::sqrt(x); }},
        {"fma", 3, close, [](float x, float y, float z) { return std::fma(x, y, z); }},
        {"fma", 3, {-0x1p-60, 0x1p60, true}, [](float x, float y, float z) { return std::fma(x, y, z); }},
        {"round", 1, medium, [](float x, float, float) { return std::round(x); }},
        {"rint", 1, medium, [](float x, float, float) { return std::nearbyint(x); }},
        {"fmod", 2, close, [](float x, float y, float) { return std::fmod(x, y); }},
        {"fmod", 2, {-0x1p-60, 0x1p60, true}, [](float x, float y, float) { return std::fmod(x, y); }},
        {"nextafter", 2, close, [](float x, float y, float) { return std::nextafter(x, y); }},
    };
    for (const Exact &e : all) for (uint32_t lanes : {1u, 4u}) guarded(e.name, [&] {
        std::vector<std::vector<float>> in = {floats(e.range, 1), floats(e.range, 2), floats(e.range, 3)};
        for (uint32_t i = 0; i < kFloats; i += 7) { // x * y + z with a great deal of cancellation, and halfway cases
            in[2][i] = -in[0][i] * in[1][i];
            if (i % 2) in[0][i] = std::trunc(in[0][i] * 8) + 0.5f;
        }
        add_specials(in[0], in[1]);
        const std::vector<float> r = run_float(e.name, e.args, in, lanes);
        Check ok(std::string(e.name) + " of " + std::to_string(lanes));
        for (uint32_t i = 0; i < kFloats; ++i) {
            const bool raw = std::string(e.name) == "nextafter"; // Works on the bits
            const float x = raw ? in[0][i] : flushed(in[0][i]), y = raw ? in[1][i] : flushed(in[1][i]), z = flushed(in[2][i]);
            const float want = e.want(x, y, z);
            ok(same(raw ? r[i] : flushed(r[i]), raw ? want : flushed(want)) || (std::fpclassify(want) == FP_SUBNORMAL && std::fabs(r[i]) <= 0x1p-126f) || (want == 0 && r[i] == 0 && !raw),
               show(x) + ", " + show(y) + ", " + show(z) + " gave " + show(r[i]) + ", expected " + show(want));
        }
    });
    guarded("frexp, ilogb, ldexp, modf, fract", [&] {
        std::vector<float> x = floats(wide, 4), unused(kFloats);
        std::vector<int32_t> n(kFloats);
        for (uint32_t i = 0; i < kFloats; ++i) n[i] = static_cast<int32_t>(i % 601) - 300;
        for (uint32_t i = 0; i < 512; ++i) x[2048 + i] = from_bits((i * 2654435761u >> 9) | (i & 1) << 31); // Denormal numbers
        add_specials(x, unused);
        for (bool fast : {false, true}) {
            Kernel k;
            k.hardware = true;
            k.fast_math = fast;
            const uint32_t flags = fast ? kFast : 0;
            const std::string f = fast ? "fast_" : "";
            const std::vector<Bytes> r = k.run({F32, I32}, {to_bytes(x), to_bytes(n)}, {F32, I32, I32, F32, F32, F32, F32}, kFloats, [&](Kernel &q, const Kernel::Values &v) {
                const uint32_t e = q.local(I32), whole = q.local(F32);
                const uint32_t m = q.call("air.frexp.f32", q.type(F32), {v[0], e}, {F32, I32}, flags);
                const uint32_t part = q.call("air." + f + "modf.f32", q.type(F32), {v[0], whole}, {F32, F32}, flags);
                return Kernel::Values{m, q.load(I32, e), q.call("air.ilogb.f32", I32, {v[0]}, {F32}, flags), q.call("air." + f + "ldexp.f32", F32, {v[0], v[1]}, {F32, I32}, flags),
                                      part, q.load(F32, whole), q.call("air." + f + "fract.f32", F32, {v[0]}, {F32}, flags)};
            });
            const std::vector<float> m = from_bytes<float>(r[0]), l = from_bytes<float>(r[3]), part = from_bytes<float>(r[4]), whole = from_bytes<float>(r[5]), fr = from_bytes<float>(r[6]);
            const std::vector<int32_t> e = from_bytes<int32_t>(r[1]), g = from_bytes<int32_t>(r[2]);
            Check ok_frexp("frexp"), ok_ilogb("ilogb"), ok_ldexp(f + "ldexp"), ok_modf(f + "modf"), ok_fract(f + "fract");
            for (uint32_t i = 0; i < kFloats; ++i) {
                int we = 0;
                const float wm = std::frexp(x[i], &we), wl = flushed(std::ldexp(flushed(x[i]), n[i]));
                ok_frexp(same(m[i], wm) && (!std::isfinite(x[i]) || e[i] == we), show(x[i]) + " gave " + show(m[i]) + " " + std::to_string(e[i]));
                ok_ilogb(g[i] == (x[i] == 0 || std::isnan(x[i]) ? INT32_MIN : std::isinf(x[i]) ? INT32_MAX : std::ilogb(x[i])), show(x[i]) + " gave " + std::to_string(g[i]));
                ok_ldexp(same(flushed(l[i]), wl) || (wl == 0 && l[i] == 0) || (fast && !std::isfinite(x[i])), show(x[i]) + ", " + std::to_string(n[i]) + " gave " + show(l[i]) + ", expected " + show(wl));
                if (fast && !std::isfinite(x[i])) continue;
                float ww = 0;
                const float wp = std::modf(flushed(x[i]), &ww), wf = std::fmin(flushed(x[i]) - std::floor(flushed(x[i])), 0x1.fffffep-1f);
                ok_modf(same(part[i] + 0.0f, wp + 0.0f) && same(whole[i] + 0.0f, ww + 0.0f), show(x[i]) + " gave " + show(part[i]) + " " + show(whole[i]));
                if (std::isfinite(x[i])) ok_fract(fr[i] == wf || (fast && std::fabs(fr[i] - wf) <= 0x1p-24f), show(x[i]) + " gave " + show(fr[i]) + ", expected " + show(wf));
            }
        }
    });
}

struct MathFn { const char *name; uint32_t args; Range x, y; Real limit; std::function<Real(Real, Real)> want; }; // The limit in ulp

// f(pi * x), exact at the multiples of 1/2. f is sinl, cosl or tanl.
Real pi_times(Real x, Real (*f)(Real)) {
    if (!std::isfinite(x)) return NAN;
    const Real n = std::nearbyint(2 * x), r = 3.14159265358979323846264338327950288L * (x - n / 2);
    const int q = static_cast<int>(std::fmod(n, 4.0L)) & 3; // x = n/2 + ..., n modulo 4
    if (f == static_cast<Real (*)(Real)>(tanl)) return q & 1 ? -1 / tanl(r) : tanl(r);
    const int k = (q + (f == static_cast<Real (*)(Real)>(cosl))) & 3;
    return (k & 1 ? cosl(r) : sinl(r)) * (k & 2 ? -1 : 1);
}

std::vector<MathFn> math_functions() {
    using R = Real;
    const Range none{0, 0, false};
    auto one = [&](const char *n, Range x, R limit, R (*f)(R)) { return MathFn{n, 1, x, none, limit, [=](R a, R) { return f(a); }}; };
    return {
        one("acos", {-1, 1, false}, 4, acosl), one("acos", {-1e-20, 1, true}, 4, acosl), one("acosh", {1, 1e6, true}, 4, acoshl), one("acosh", {1, 1.6, false}, 4, acoshl), one("acosh", {1, 3e38, true}, 4, acoshl),
        one("asin", {-1, 1, false}, 4, asinl), one("asin", {-1e-20, 1, true}, 4, asinl), one("asinh", {-1e4, 1e4, false}, 4, asinhl), one("asinh", {-1e-30, 3e38, true}, 4, asinhl),
        one("atan", {-100, 100, false}, 5, atanl), one("atan", {-1e-30, 3e38, true}, 5, atanl), one("atanh", {-0.999, 0.999, false}, 5, atanhl), one("atanh", {-1e-30, 0.9999999, true}, 5, atanhl),
        one("cos", {-7, 7, false}, 4, cosl), one("cos", {-30000, 30000, false}, 4, cosl), one("cos", {-1e-30, 3e38, true}, 4, cosl),
        one("sin", {-7, 7, false}, 4, sinl), one("sin", {-30000, 30000, false}, 4, sinl), one("sin", {-1e-30, 3e38, true}, 4, sinl),
        one("tan", {-1.5, 1.5, false}, 6, tanl), one("tan", {-30000, 30000, false}, 6, tanl), one("tan", {-1e-30, 3e38, true}, 6, tanl),
        one("cosh", {-89, 89, false}, 4, coshl), one("sinh", {-89, 89, false}, 4, sinhl), one("sinh", {-1e-30, 89, true}, 4, sinhl), one("tanh", {-10, 10, false}, 5, tanhl), one("tanh", {-1e-30, 100, true}, 5, tanhl),
        one("cospi", {-9, 9, false}, 4, [](R x) { return pi_times(x, cosl); }), one("sinpi", {-9, 9, false}, 4, [](R x) { return pi_times(x, sinl); }), one("tanpi", {-9, 9, false}, 6, [](R x) { return pi_times(x, tanl); }),
        one("cospi", {-1e-20, 1e9, true}, 4, [](R x) { return pi_times(x, cosl); }), one("sinpi", {-1e-20, 1e9, true}, 4, [](R x) { return pi_times(x, sinl); }),
        one("exp", {-87, 88.7, false}, 4, expl), one("exp", {-1e-20, 100, true}, 4, expl), one("exp10", {-37.9, 38.5, false}, 4, [](R x) { return powl(10.0L, x); }), one("rsqrt", {1e-37, 3e38, true}, 1, [](R x) { return 1 / sqrtl(x); }),
        {"atan2", 2, {-50, 50, false}, {-50, 50, false}, 6, [](R y, R x) { return atan2l(y, x); }}, {"atan2", 2, {-1e-30, 1e30, true}, {-1e-30, 1e30, true}, 6, [](R y, R x) { return atan2l(y, x); }},
        {"pow", 2, {0.01, 100, false}, {-8, 8, false}, 16, [](R x, R y) { return powl(x, y); }}, {"pow", 2, {1e-37, 3e38, true}, {-1e-3, 90, true}, 16, [](R x, R y) { return powl(x, y); }},
        {"powr", 2, {0.01, 100, false}, {-8, 8, false}, 16, [](R x, R y) { return powl(x, y); }}, {"powr", 2, {0.999, 1.001, false}, {-80000, 80000, false}, 16, [](R x, R y) { return powl(x, y); }},
    };
}

// sin, cos and tan of one x share the reduction of the angle, but only where it has been computed.
void test_shared_angles() {
    guarded("sin and cos in several blocks", [&] {
        std::vector<float> x(kLanes);
        std::vector<uint32_t> way(kLanes);
        for (uint32_t i = 0; i < kLanes; ++i) { x[i] = i % 3 ? 0.37f * float(i) - 9 : 1e6f * float(i + 1); way[i] = i & 1; } // Some past 2^17
        Kernel k;
        const std::vector<Bytes> r = k.run({F32, I32}, {to_bytes(x), to_bytes(way)}, {F32, F32}, kLanes, [&](Kernel &q, const Kernel::Values &v) {
            const auto call = [&](const char *f) { return q.call(f, F32, {v[0]}, {F32}, 0); };
            const uint32_t yes = q.block(), no = q.block(), after = q.block(), cond = q.op(InstKind::Cmp, 32, I1, {v[1], q.constant(I32, 1)});
            q.branch(cond, yes, no);
            q.at(yes);
            const uint32_t sine = call("air.sin.f32");
            q.branch(after);
            q.at(no);
            const uint32_t tangent = call("air.tan.f32");
            q.branch(after);
            q.at(after);
            const uint32_t either = q.phi(F32, {{sine, yes}, {tangent, no}});
            return Kernel::Values{either, call("air.cos.f32")};
        });
        const std::vector<float> either = from_bytes<float>(r[0]), cosine = from_bytes<float>(r[1]);
        Check ok("sin, cos and tan of one value in several blocks");
        for (uint32_t i = 0; i < kLanes; ++i) {
            const double want = i & 1 ? std::sin(double(x[i])) : std::tan(double(x[i])), c = std::cos(double(x[i]));
            ok(std::fabs(either[i] - want) <= 1e-6 * std::max(1.0, std::fabs(want)), "x = " + std::to_string(x[i]) + ": sin or tan gave " + std::to_string(either[i]));
            ok(std::fabs(cosine[i] - c) <= 1e-6, "x = " + std::to_string(x[i]) + ": cos gave " + std::to_string(cosine[i]));
        }
    });
    Kernel both, one;
    const std::vector<Bytes> x = {to_bytes(std::vector<float>(kLanes, 0.5f))};
    both.run({F32}, x, {F32, F32}, kLanes, [](Kernel &q, const Kernel::Values &v) {
        return Kernel::Values{q.call("air.sin.f32", F32, v, {F32}, 0), q.call("air.cos.f32", F32, v, {F32}, 0)};
    });
    one.run({F32}, x, {F32}, kLanes, [](Kernel &q, const Kernel::Values &v) { return Kernel::Values{q.call("air.sin.f32", F32, v, {F32}, 0)}; });
    Check ok("the size of sin(x) and cos(x)");
    ok(both.compiled.ir3_bytes.size() < one.compiled.ir3_bytes.size() * 5 / 4, std::to_string(both.compiled.ir3_bytes.size()) + " bytes, sin(x) alone " + std::to_string(one.compiled.ir3_bytes.size()));
}

// fma() in fast code: the instruction of the GPU, which rounds the product too, or with NM_AIR_EXACT_FMA=1 the right result.
void test_fast_fma() {
    guarded("fma in fast code", [] {
        std::vector<std::vector<float>> in;
        for (uint32_t k = 0; k < 3; ++k) in.push_back(floats({-0x1p-3, 0x1p3, true}, 30 + k));
        for (uint32_t i = 0; i < kFloats; i += 2) in[2][i] = -in[0][i] * in[1][i]; // The result is the rounding error of the product
        const auto check = [&](const char *name, float (*want)(float, float, float)) {
            const std::vector<float> r = run_float("fma", 3, in, 1, true);
            Check ok(name);
            for (uint32_t i = 0; i < kFloats; ++i) {
                const float x = in[0][i], y = in[1][i], z = in[2][i];
                ok(same(r[i], want(x, y, z)) || (want(x, y, z) == 0 && r[i] == 0), show(x) + ", " + show(y) + ", " + show(z) + " gave " + show(r[i]) + ", expected " + show(want(x, y, z)));
            }
            return compiled_size("fma", 3, true);
        };
        const uint32_t fast = check("fma in fast code is a mad", [](float x, float y, float z) { const volatile float p = x * y; return p + z; });
        setenv("NM_AIR_EXACT_FMA", "1", 1);
        const uint32_t exact = check("fma in fast code with NM_AIR_EXACT_FMA=1", [](float x, float y, float z) { return std::fma(x, y, z); });
        unsetenv("NM_AIR_EXACT_FMA");
        if (std::getenv("NM_AIR_TEST_ULP")) std::printf("fma: %u instructions, exact %u\n", fast, exact);
    });
}

void test_precise_math() {
    const std::vector<MathFn> all = math_functions();
    for (size_t n = 0; n < all.size(); ++n) guarded(all[n].name, [&] {
        const MathFn &f = all[n];
        std::vector<std::vector<float>> in = {floats(f.x, 10), floats(f.args > 1 ? f.y : f.x, 11)};
        std::vector<float> unused(kFloats);
        for (int k = 0; k < 256 && !f.x.logarithmic; ++k) in[0][1024 + k] = static_cast<float>(std::clamp((k - 128) * 1.5707963267948966, f.x.lo, f.x.hi)); // Next to the zeros of sin and cos
        const std::string name = f.name;
        add_specials(in[0], f.args > 1 ? in[1] : unused);
        const uint32_t lanes = n % 3 == 0 ? 3 : 1;
        std::vector<std::vector<float>> packed = in;
        if (lanes == 3) for (auto &v : packed) for (uint32_t i = 3; i < kFloats; i += 4) v[i] = 1; // float3 takes the room of float4
        const std::vector<float> r = run_float(f.name, f.args, packed, lanes == 3 ? 4 : 1);
        Real worst = 0;
        Check ok(name + " [" + std::to_string(f.x.lo) + ", " + std::to_string(f.x.hi) + "]");
        for (uint32_t i = 0; i < kFloats; ++i) {
            const float x = flushed(packed[0][i]), y = flushed(packed[1][i]);
            Real want = f.want(x, y);
            if (name == "powr" && x == 0 && y != 0) want = y < 0 ? INFINITY : 0;
            if (name == "powr" && (x < 0 || (x == 0 && y == 0) || (std::isinf(x) && y == 0) || (x == 1 && std::isinf(y)) || std::isnan(x) || std::isnan(y))) want = NAN; // Metal's powr
            const std::string what = show(x) + (f.args > 1 ? ", " + show(y) : "") + " gave " + show(r[i]) + ", expected " + show(static_cast<float>(want));
            const float nearest = static_cast<float>(want);
            const float got = flushed(r[i]);
            if (std::isnan(want) || std::isinf(nearest) || want == 0) {
                const bool edge = std::isfinite(want) && want != 0 && std::fabs(want) < 0x1.00001p128L; // Within the error of the largest number
                ok(same(got, nearest) || (want == 0 && got == 0) || edge || (name == "tanpi" && std::isinf(want) && std::isinf(got)), what);
                continue;
            }
            if (std::fabs(want) < 0x1p-126L) { ok(std::fabs(r[i]) <= 0x1.00001p-126f, what); continue; }
            const Real error = std::isfinite(r[i]) ? std::fabs(r[i] - want) / std::ldexp(1.0L, std::ilogb(want) - 23) : 1e30L;
            worst = std::max(worst, error);
            ok(error <= f.limit, what + ", " + std::to_string(static_cast<double>(error)) + " ulp");
        }
        if (std::getenv("NM_AIR_TEST_ULP")) std::printf("%-8s [%g, %g]: %.2Lf ulp of %.0Lf, %u instructions\n", f.name, f.x.lo, f.x.hi, worst, f.limit, compiled_size(f.name, f.args, false));
    });
    test_shared_angles();
}

// What fast math still promises for these (table 8.2 of the specification).
void test_fast_math() {
    const std::vector<std::pair<const char *, Real (*)(Real)>> all = {{"asin", asinl}, {"acos", acosl}, {"atan", atanl}};
    for (const auto &[name, want] : all) guarded(name, [&, f = name, w = want] {
        const std::vector<float> x = floats(std::string(f) == "atan" ? Range{-100, 100, false} : Range{-1, 1, false}, 20);
        const std::vector<float> r = run_float(std::string("fast_") + f, 1, {x}, 1, true);
        Check ok(std::string("fast ") + f);
        Real worst = 0;
        for (uint32_t i = 0; i < kFloats; ++i) {
            const Real right = w(x[i]), error = std::fabs(r[i] - right) / std::ldexp(1.0L, std::ilogb(right) - 23);
            worst = std::max(worst, error);
            ok(error <= 5, show(x[i]) + " gave " + show(r[i]) + ", expected " + show(static_cast<float>(right)) + ", " + std::to_string(static_cast<double>(error)) + " ulp");
        }
        if (std::getenv("NM_AIR_TEST_ULP")) std::printf("fast %-5s: %.2Lf ulp of 5, %u instructions\n", f, worst, compiled_size(std::string("fast_") + f, 1, true));
    });
}

// Every half number. One ulp is what the specification asks of Apple's newer GPUs.
void test_half_math() {
    std::vector<uint16_t> x(65536), y(65536);
    std::mt19937 g(5);
    for (uint32_t i = 0; i < x.size(); ++i) { x[i] = static_cast<uint16_t>(i); y[i] = static_cast<uint16_t>(g()); }
    struct Half { const char *name; uint32_t args; Real limit; std::function<Real(Real, Real)> want; };
    using R = Real;
    const auto one = [](const char *n, R limit, R (*f)(R)) { return Half{n, 1, limit, [=](R a, R) { return f(a); }}; };
    const std::vector<Half> all = {
        {"/", 2, 0.5L, [](R a, R b) { return a / b; }}, {"fma", 2, 0.5L, [](R a, R b) { return a * b + a; }}, one("sqrt", 0.5L, sqrtl), one("round", 0, roundl), {"fmod", 2, 0, [](R a, R b) { return fmodl(a, b); }},
        one("acos", 1, acosl), one("acosh", 1, acoshl), one("asin", 1, asinl), one("asinh", 1, asinhl), one("atan", 1, atanl), one("atanh", 1, atanhl), one("cos", 1, cosl), one("cosh", 1, coshl),
        one("exp", 1, expl), one("exp10", 1, [](R x) { return powl(10.0L, x); }), one("rsqrt", 1, [](R a) { return 1 / sqrtl(a); }), one("sin", 1, sinl), one("sinh", 1, sinhl), one("tan", 1, tanl), one("tanh", 1, tanhl),
        one("sinpi", 1, [](R a) { return pi_times(a, sinl); }), one("cospi", 1, [](R a) { return pi_times(a, cosl); }), one("tanpi", 1, [](R a) { return pi_times(a, tanl); }),
        {"atan2", 2, 1, [](R a, R b) { return atan2l(a, b); }}, {"pow", 2, 1, [](R a, R b) { return powl(a, b); }},
    };
    for (const Half &f : all) guarded(std::string("half ") + f.name, [&] {
        const std::string name = f.name;
        Kernel k;
        k.hardware = true;
        const Bytes r = k.run({F16, F16}, {to_bytes(x), to_bytes(y)}, {F16}, 65536, [&](Kernel &q, const Kernel::Values &v) {
            if (name == "/") return Kernel::Values{q.bin(4, F16, v[0], v[1])};
            if (name == "fma") return Kernel::Values{q.call("air.fma.f16", F16, {v[0], v[1], v[0]}, {F16, F16, F16})};
            return Kernel::Values{q.call("air." + name + ".f16", F16, f.args > 1 ? v : Kernel::Values{v[0]}, std::vector<Type>(f.args, F16))};
        })[0];
        const std::vector<uint16_t> got = from_bytes<uint16_t>(r);
        Check ok("half " + name);
        for (uint32_t i = 0; i < 65536; ++i) {
            const float a = from_half(x[i]), b = from_half(y[i]), v = from_half(got[i]);
            const R want = f.want(a, b);
            const float nearest = from_half(to_half(want));
            const std::string what = show(a) + (f.args > 1 || name == "fma" ? ", " + show(b) : "") + " gave " + show(v) + ", expected " + show(nearest);
            if (!std::isfinite(want) || f.limit <= 0.5L) { ok(same(v, nearest) || (v == 0 && nearest == 0) || (name == "tanpi" && std::isinf(want) && std::isinf(v)), what); continue; }
            const R error = std::isfinite(v) ? std::fabs(v - want) / std::ldexp(1.0L, std::max(want == 0 ? -14 : std::ilogb(want), -14) - 10) : std::fabs(want) >= 65504 ? 0 : 1e30L;
            ok(error <= f.limit, what + ", " + std::to_string(static_cast<double>(error)) + " ulp");
        }
    });
}

// The nearest bfloat, ties to even: a sign, 8 bits of exponent and 7 of mantissa. The bits of one are the upper half of a float's.
float nearest_bfloat(Real x) {
    if (!std::isfinite(x) || x == 0) return static_cast<float>(x);
    const Real step = std::ldexp(1.0L, std::max(std::ilogb(x), -126) - 7), r = std::nearbyint(x / step) * step;
    return std::fabs(r) >= 0x1p128L ? std::copysign(HUGE_VALF, static_cast<float>(x > 0 ? 1 : -1)) : static_cast<float>(r);
}
float from_bfloat(uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); }
uint16_t to_bfloat(float v) { return static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16); }

// On arm64 Darwin long double has only 53 significand bits. Rounding a
// uint64_t through it first can turn midpoint +/- 1 into an exact tie.
Real integer_bfloat(uint64_t value) {
    if (value < 256) return Real(value);
    const unsigned shift = std::bit_width(value) - 8;
    const uint64_t leading = value >> shift, remainder = value - (leading << shift);
    const uint64_t half = uint64_t{1} << (shift - 1);
    const bool up = remainder > half || (remainder == half && (leading & 1));
    return std::ldexp(Real(leading + up), shift);
}

void test_bfloat() {
    constexpr uint32_t kCount = 65536;
    std::vector<uint16_t> a(kCount), b(kCount), h(kCount);
    std::vector<float> f(kCount);
    std::vector<int32_t> n(kCount);
    std::vector<int64_t> w(kCount);
    std::mt19937_64 g(8);
    for (uint32_t i = 0; i < kCount; ++i) { // b near a in half of the cases, so that sums and differences do something. f, n and w: many at or next to the middle of two bfloats
        a[i] = static_cast<uint16_t>(i);
        b[i] = static_cast<uint16_t>(i % 2 ? g() : i + g() % 1024 - 512);
        h[i] = static_cast<uint16_t>(g());
        f[i] = std::bit_cast<float>(static_cast<uint32_t>(i % 3 ? (g() & 0xffff8000u) + g() % 3 - 1 : g()));
        n[i] = static_cast<int32_t>((g() & 0xff800000u) + g() % 5 - 2) >> g() % 24;
        w[i] = static_cast<int64_t>((g() & 0xff80000000000000u) + g() % 5 - 2) >> g() % 56;
    }
    struct Case { const char *name; Type out; std::function<uint32_t(Kernel &, const Kernel::Values &)> emit; std::function<Real(uint32_t)> want; Real error = 0; bool alu = false; }; // Error: in steps of a bfloat, on top of the rounding; alu: denormal numbers count as zero
    const auto x = [&](uint32_t i) { return static_cast<Real>(from_bfloat(a[i])); };
    const auto y = [&](uint32_t i) { return static_cast<Real>(from_bfloat(b[i])); };
    const auto binary = [&](const char *name, uint32_t opcode, Real (*op)(Real, Real)) {
        return Case{name, BF16, [=](Kernel &q, const Kernel::Values &v) { return q.bin(opcode, BF16, v[0], v[1]); }, [=](uint32_t i) { return op(flushed(from_bfloat(a[i])), flushed(from_bfloat(b[i]))); }, 0, true};
    };
    const auto compare = [&](const char *name, uint32_t predicate, bool (*op)(Real, Real)) {
        return Case{name, I32, [=](Kernel &q, const Kernel::Values &v) { return q.cast(1, I32, q.op(InstKind::Cmp, predicate, I1, {v[0], v[1]})); }, [=](uint32_t i) { return Real(op(x(i), y(i))); }};
    };
    const auto convert = [&](const char *name, Type to, Type from, uint32_t arg, std::function<Real(uint32_t)> want) {
        return Case{name, to, [=](Kernel &q, const Kernel::Values &v) { return q.call(name, to, {v[arg]}, {from}); }, std::move(want)};
    };
    const auto clipped = [&](uint32_t i) { return std::isnan(x(i)) || std::fabs(x(i)) >= 0x1p31L ? 0 : std::trunc(x(i)); };
    const std::vector<Case> all = {
        binary("a + b", 0, [](Real p, Real q) { return p + q; }), binary("a - b", 1, [](Real p, Real q) { return p - q; }), binary("a * b", 2, [](Real p, Real q) { return p * q; }), binary("a / b", 4, [](Real p, Real q) { return p / q; }),
        {"-a", BF16, [](Kernel &q, const Kernel::Values &v) { return q.op(InstKind::UnOp, 0, BF16, {v[0]}); }, [=](uint32_t i) { return -x(i); }},
        {"a * 1.5", BF16, [](Kernel &q, const Kernel::Values &v) { return q.bin(2, BF16, v[0], q.constant(BF16, 0x3fc0)); }, [=](uint32_t i) { return x(i) * 1.5L; }},
        {"llvm.fmuladd.bf16", BF16, [](Kernel &q, const Kernel::Values &v) { return q.call("llvm.fmuladd.bf16", BF16, {v[0], v[1], v[0]}, {BF16, BF16, BF16}); }, [=](uint32_t i) { return x(i) * y(i) + x(i); }, 0x1p-16L},
        {"a > b ? a : b", BF16, [](Kernel &q, const Kernel::Values &v) { return q.op(InstKind::Select, 0, BF16, {q.op(InstKind::Cmp, 2, I1, {v[0], v[1]}), v[0], v[1]}); }, [=](uint32_t i) { return x(i) > y(i) ? x(i) : y(i); }},
        {"(b, a).y", BF16, [](Kernel &q, const Kernel::Values &v) {
            const uint32_t both = q.op(InstKind::InsertElement, 0, BF16.of(2), {q.op(InstKind::InsertElement, 0, BF16.of(2), {q.constant(BF16.of(2), 0), v[1], q.constant(I32, 0)}), v[0], q.constant(I32, 1)});
            return q.op(InstKind::ExtractElement, 0, BF16, {q.bin(1, BF16.of(2), both, q.constant(BF16.of(2), 0)), q.constant(I32, 1)});
        }, x},
        compare("a == b", 1, [](Real p, Real q) { return p == q; }), compare("a < b", 4, [](Real p, Real q) { return p < q; }), compare("a >= b", 3, [](Real p, Real q) { return p >= q; }), compare("a != b", 14, [](Real p, Real q) { return p != q; }),
        {"fpext", F32, [](Kernel &q, const Kernel::Values &v) { return q.cast(8, F32, v[0]); }, x},
        {"fptrunc", BF16, [](Kernel &q, const Kernel::Values &v) { return q.cast(7, BF16, v[2]); }, [&](uint32_t i) { return Real(f[i]); }},
        {"sitofp", BF16, [](Kernel &q, const Kernel::Values &v) { return q.cast(6, BF16, v[3]); }, [&](uint32_t i) { return Real(n[i]); }},
        {"uitofp", BF16, [](Kernel &q, const Kernel::Values &v) { return q.cast(5, BF16, v[3]); }, [&](uint32_t i) { return Real(static_cast<uint32_t>(n[i])); }},
        convert("air.convert.f.f32.f.bf16", F32, BF16, 0, x), convert("air.convert.f.bf16.f.f32", BF16, F32, 2, [&](uint32_t i) { return Real(f[i]); }),
        convert("air.convert.f.bf16.f.f16", BF16, F16, 5, [&](uint32_t i) { return Real(from_half(h[i])); }), convert("air.convert.f.f16.f.bf16", F16, BF16, 0, x),
        convert("air.convert.f.bf16.s.i32", BF16, I32, 3, [&](uint32_t i) { return Real(n[i]); }), convert("air.convert.f.bf16.u.i32", BF16, I32, 3, [&](uint32_t i) { return Real(static_cast<uint32_t>(n[i])); }),
        convert("air.convert.f.bf16.s.i64", BF16, I64, 4, [&](uint32_t i) { return w[i] < 0 ? -integer_bfloat(0u - uint64_t(w[i])) : integer_bfloat(w[i]); }), convert("air.convert.f.bf16.u.i64", BF16, I64, 4, [&](uint32_t i) { return integer_bfloat(static_cast<uint64_t>(w[i])); }),
        {"air.convert.f.bf16.s.i8", BF16, [](Kernel &q, const Kernel::Values &v) { return q.call("air.convert.f.bf16.s.i8", BF16, {q.cast(0, I8, v[3])}, {I8}); }, [&](uint32_t i) { return Real(static_cast<int8_t>(n[i])); }},
        convert("air.convert.s.i32.f.bf16", I32, BF16, 0, clipped),
    };
    for (const Case &c : all) guarded(std::string("bfloat ") + c.name, [&] {
        Kernel k;
        k.hardware = c.alu;
        const Bytes r = k.run({BF16, BF16, F32, I32, I64, F16}, {to_bytes(a), to_bytes(b), to_bytes(f), to_bytes(n), to_bytes(w), to_bytes(h)}, {c.out}, kCount,
                              [&](Kernel &q, const Kernel::Values &v) { return Kernel::Values{c.emit(q, v)}; })[0];
        Check ok(std::string("bfloat ") + c.name);
        for (uint32_t i = 0; i < kCount; ++i) {
            const Real want = c.want(i);
            if (c.out.s == Scalar::Int) {
                const int32_t mine = reinterpret_cast<const int32_t *>(r.data())[i];
                if (want != 0 || std::fabs(x(i)) < 1 || std::string(c.name).starts_with("a ")) ok(Real(mine) == want, show(from_bfloat(a[i])) + ", " + show(from_bfloat(b[i])) + " gave " + std::to_string(mine));
                continue;
            }
            const float got = c.out.s == Scalar::F32 ? reinterpret_cast<const float *>(r.data())[i] : c.out.s == Scalar::BF16 ? from_bfloat(reinterpret_cast<const uint16_t *>(r.data())[i]) : from_half(reinterpret_cast<const uint16_t *>(r.data())[i]);
            const float nearest = c.out.s == Scalar::F32 ? static_cast<float>(want) : c.out.s == Scalar::BF16 ? nearest_bfloat(want) : from_half(to_half(want));
            const Real step = std::ldexp(1.0L, std::max(want == 0 || !std::isfinite(want) ? -126 : std::ilogb(want), -126) - 7);
            ok(same(got, nearest) || (c.alu && std::fabs(want) < 0x1p-126L && flushed(got) == 0) || (std::isfinite(got) && std::fabs(got - want) <= (0.5L + c.error) * step && c.error > 0), "case " + std::to_string(i) + ": " + show(from_bfloat(a[i])) + ", " + show(from_bfloat(b[i])) + " gave " + show(got) + ", expected " + show(nearest));
        }
    });
}

// ---- SIMD-groups. Metal's have 32 threads; a thread's lane is its place among them, whatever the size of the hardware's wave.

struct Shape { uint32_t chip, wave, workgroup; };
constexpr Shape kShapes[] = {{NM_AIR_CHIP_ADRENO_829, 64, 32}, {NM_AIR_CHIP_ADRENO_829, 64, 64}, {NM_AIR_CHIP_ADRENO_829, 64, 96},
                             {NM_AIR_CHIP_ADRENO_740, 64, 128}, {NM_AIR_CHIP_ADRENO_740, 128, 128}};

std::string show(const Shape &s) { return "wave " + std::to_string(s.wave) + ", threadgroup " + std::to_string(s.workgroup); }

// Every SIMD-group multiplies its own 8 x 8 matrices: R = (A * B + C) * k + D, D with the group's number on its diagonal.
template <class T> void test_matrix(const Shape &shape, Type elem) {
    guarded("simdgroup_matrix", [&] {
        const Type m = elem.of(64), at{Scalar::Int, 64, 2};
        const bool brain = elem.s == Scalar::BF16;
        const std::string lane = brain ? "bf16" : elem.bits == 16 ? "f16" : "f32", mat = "v64" + lane, mem = ".p1" + lane, fn = "air.simdgroup_matrix_8x8_";
        const uint32_t groups = shape.workgroup / 32, floats = groups * 64;
        std::mt19937 g(9);
        std::vector<float> a(floats), b(floats), c(floats);
        for (auto *v : {&a, &b, &c}) for (float &x : *v) x = static_cast<float>(g() % 9);
        const auto raw = [&](const std::vector<float> &v) {
            std::vector<T> r;
            for (float x : v) if constexpr (sizeof(T) == 2) r.push_back(brain ? to_bfloat(x) : to_half(x)); else r.push_back(x);
            return to_bytes(r);
        };
        Kernel k;
        k.chip = shape.chip;
        k.wave = shape.wave;
        k.workgroup = shape.workgroup;
        k.builtins = {AirArgKind::SimdgroupIndexInThreadgroup};
        std::vector<Bytes> after;
        const Type pair = elem.of(2);
        k.run({pair, pair, pair, pair}, {raw(a), raw(b), raw(c), {}}, {I32}, shape.workgroup, [&](Kernel &q, const Kernel::Values &v) {
            const Type p{elem.s, elem.bits, 1};
            const uint32_t ptr = q.pointer(p, 1), size = q.constant(at, 8);
            const auto pair_of = [&](uint32_t x, uint32_t y) {
                const uint32_t zero = q.constant(at, 0);
                return q.op(InstKind::InsertElement, 0, at, {q.op(InstKind::InsertElement, 0, at, {zero, x, q.constant(I32, 0)}), y, q.constant(I32, 1)});
            };
            const uint32_t stride = pair_of(q.constant(I64, 1), q.constant(I64, 8));
            const uint32_t origin = pair_of(q.constant(I64, 0), q.bin(2, I64, q.cast(1, I64, v[4]), q.constant(I64, 8))); // 8 rows per group
            const auto load = [&](uint32_t n) { return q.call(fn + "load." + mat + mem, q.type(m), {q.gep(p, q.buffer(n), q.constant(I64, 0), 1), size, stride, origin}, {I64, at, at, at}, 0); };
            const uint32_t sum = q.call(fn + "multiply_accumulate." + mat + "." + mat + "." + mat + "." + mat, m, {load(0), load(1), load(2)}, {m, m, m});
            const uint32_t factor = q.constant(p, brain ? 0x4040 : elem.bits == 16 ? 0x4200 : 0x40400000); // 3
            const uint32_t splat = q.op(InstKind::ShuffleVector, 0, m, {q.op(InstKind::InsertElement, 0, m, {q.constant(m, 0), factor, q.constant(I32, 0)}), q.constant(m, 0), q.constant(I32.of(64), 0)});
            const uint32_t diagonal = q.call(fn + "init_diag." + mat + "." + lane, m, {q.cast(5, p, v[4])}, {p});
            const uint32_t r = q.bin(0, m, q.bin(2, m, sum, splat), diagonal);
            q.call(fn + "store." + mat + mem, q.type(Type{Scalar::Int, 32}), {r, q.gep(p, q.buffer(3), q.constant(I64, 0), 1), size, stride, origin}, {m, I64, at, at, at}, 0);
            (void)ptr;
            return Kernel::Values{q.constant(I32, 0)};
        }, &after);
        const std::vector<T> got = from_bytes<T>(after[3]);
        Check ok("simdgroup_matrix of " + std::string(brain ? "bfloat" : elem.bits == 16 ? "half" : "float") + ", " + show(shape));
        const auto rounded = [&](float x) { return brain ? nearest_bfloat(x) : x; }; // The numbers are too small for half to round them
        for (uint32_t i = 0; i < floats; ++i) {
            const uint32_t n = i / 64 * 64, row = i % 64 / 8, col = i % 8;
            float want = c[i];
            for (uint32_t j = 0; j < 8; ++j) want += a[n + row * 8 + j] * b[n + j * 8 + col];
            want = rounded(rounded(rounded(want) * 3) + (row == col ? static_cast<float>(i / 64) : 0.0f));
            float r = 0;
            if constexpr (sizeof(T) == 2) r = brain ? from_bfloat(got[i]) : from_half(got[i]); else r = got[i];
            ok(r == want, "group " + std::to_string(i / 64) + " [" + std::to_string(row) + "][" + std::to_string(col) + "] gave " + show(r) + ", expected " + show(want));
        }
    });
}

// Threadgroups of every kind: whole SIMD-groups, one that ends inside a SIMD-group, several waves, less than a quad.
constexpr Shape kGroupShapes[] = {{NM_AIR_CHIP_ADRENO_829, 64, 1}, {NM_AIR_CHIP_ADRENO_829, 64, 7}, {NM_AIR_CHIP_ADRENO_829, 64, 32}, {NM_AIR_CHIP_ADRENO_829, 64, 48},
                                  {NM_AIR_CHIP_ADRENO_829, 64, 64}, {NM_AIR_CHIP_ADRENO_829, 64, 100}, {NM_AIR_CHIP_ADRENO_740, 128, 100}, {NM_AIR_CHIP_ADRENO_740, 128, 256}};

// Which threads take part: one threadgroup per pattern. All, most, few, one per SIMD-group, only the odd SIMD-groups, one of the whole threadgroup.
constexpr uint32_t kPatterns = 6;
std::vector<uint32_t> active_threads(uint32_t workgroup) {
    std::mt19937 g(11);
    std::vector<uint32_t> r;
    for (uint32_t p = 0; p < kPatterns; ++p) {
        const uint32_t one = g() % 32;
        for (uint32_t i = 0; i < workgroup; ++i)
            r.push_back(p == 0 || (p == 1 && g() % 4 != 0) || (p == 2 && g() % 8 == 0) || (p == 3 && i % 32 == one) || (p == 4 && i / 32 % 2 == 1) || (p == 5 && i == workgroup / 2));
    }
    return r;
}

// The threads that take part, seen from one of them.
struct Group {
    const std::vector<uint32_t> &active;
    uint32_t first, size, end, me; // End: of the threadgroup
    bool has(int64_t lane) const { return lane >= 0 && lane < size && first + lane < end && active[first + static_cast<uint32_t>(lane)]; }
    template <class F> void each(F f) const { for (uint32_t l = 0; l < size; ++l) if (has(l)) f(l); }
};
Group group_of(const std::vector<uint32_t> &active, uint32_t thread, uint32_t workgroup, uint32_t size) {
    const uint32_t start = thread / workgroup * workgroup, place = thread - start;
    return {active, start + place / size * size, size, start + workgroup, place % size};
}

// r = active ? op(...) : 0
std::vector<Bytes> run_group_op(const Shape &shape, const std::vector<uint32_t> &active, const std::vector<Type> &in, const std::vector<Bytes> &data, Type out,
                                const std::vector<AirArgKind> &builtins, const Kernel::Body &op, Kernel &k) {
    k.chip = shape.chip;
    k.wave = shape.wave;
    k.workgroup = shape.workgroup;
    k.builtins = builtins;
    std::vector<Type> types = in;
    std::vector<Bytes> all = data;
    types.push_back(I32);
    all.push_back(to_bytes(active));
    return k.run(types, all, {out}, static_cast<uint32_t>(active.size()), [&](Kernel &q, const Kernel::Values &v) {
        const uint32_t yes = q.block(), done = q.block();
        q.branch(q.op(InstKind::Cmp, 33, I1, {v[in.size()], q.constant(I32, 0)}), yes, done);
        q.at(yes);
        const uint32_t r = op(q, v)[0];
        q.branch(done);
        q.at(done);
        return Kernel::Values{q.phi(out, {{q.constant(out, 0), 0}, {r, yes}})};
    });
}

// A number of type t as its bits, and back.
uint64_t encode(Type t, double v) {
    if (t.s == Scalar::F16) return to_half(static_cast<Real>(v));
    if (t.s == Scalar::F32) { const float f = static_cast<float>(v); uint32_t u; std::memcpy(&u, &f, 4); return u; }
    return static_cast<uint64_t>(static_cast<int64_t>(v)) & static_cast<uint64_t>(mask_of(t.bits));
}
double decode(Type t, uint64_t v) {
    if (t.s == Scalar::F16) return static_cast<double>(from_half(static_cast<uint16_t>(v)));
    if (t.s == Scalar::F32) { const uint32_t u = static_cast<uint32_t>(v); float f; std::memcpy(&f, &u, 4); return f; }
    return static_cast<double>(static_cast<int64_t>(sign_of(v, t.bits)));
}
uint64_t element(const Bytes &b, Type t, size_t i) {
    uint64_t v = 0;
    std::memcpy(&v, b.data() + i * (t.bits / 8), t.bits / 8);
    return v;
}

uint64_t combine(const std::string &op, Type t, bool is_signed, uint64_t a, uint64_t b) {
    if (t.s != Scalar::Int) {
        const double x = decode(t, a), y = decode(t, b);
        return encode(t, op == "sum" ? x + y : op == "product" ? x * y : op == "min" ? std::fmin(x, y) : std::fmax(x, y));
    }
    const uint64_t mask = static_cast<uint64_t>(mask_of(t.bits));
    if (op == "min" || op == "max") {
        const bool less = is_signed ? sign_of(a, t.bits) < sign_of(b, t.bits) : a < b;
        return less == (op == "min") ? a : b;
    }
    return (op == "sum" ? a + b : op == "product" ? a * b : op == "and" ? a & b : op == "or" ? a | b : a ^ b) & mask;
}

// Sums, scans and shuffles of SIMD-groups and quad-groups.
void test_group_values(const Shape &shape, const std::string &op, Type t, bool is_signed) {
    const bool quad = op.rfind("quad_", 0) == 0;
    const std::string what = op.substr(5);
    const bool prefix = what.rfind("prefix_", 0) == 0, reduce = what == "sum" || what == "product" || what == "min" || what == "max" || what == "and" || what == "or" || what == "xor";
    const bool fill = what.find("_and_fill_") != std::string::npos, first = what == "broadcast_first";
    const uint32_t size = quad ? 4 : 32;
    const Type one = t.of(1);
    std::string suffix = t.n > 1 ? "v" + std::to_string(t.n) : "";
    suffix = (t.s == Scalar::Int ? (is_signed ? ".s." : ".u.") + suffix + "i" : "." + suffix + "f") + std::to_string(t.bits);
    const std::string name = "air." + op + suffix;
    guarded(name, [&] {
        const std::vector<uint32_t> active = active_threads(shape.workgroup);
        const uint32_t count = static_cast<uint32_t>(active.size());
        std::mt19937 g(7);
        // Floats stay exact: small whole numbers, for products powers of two; integers use all their bits.
        const auto values_of = [&] {
            std::vector<uint64_t> v(size_t(count) * t.n);
            for (uint64_t &x : v) {
                const uint32_t r = g();
                if (t.s == Scalar::Int) x = (uint64_t(r) << 16 ^ g()) & static_cast<uint64_t>(mask_of(t.bits));
                else x = encode(one, what.find("product") == std::string::npos ? static_cast<int>(r % 33) - 16 : r % 5 == 0 ? 2 : r % 5 == 1 ? 0.5 : r % 5 == 2 ? -1 : 1);
            }
            return v;
        };
        const auto pack = [&](const std::vector<uint64_t> &v) {
            Bytes b(count * t.bytes());
            for (size_t i = 0; i < v.size(); ++i) std::memcpy(b.data() + i / t.n * t.bytes() + i % t.n * (t.bits / 8), &v[i], t.bits / 8);
            return b;
        };
        const std::vector<uint64_t> x = values_of(), y = values_of();
        std::vector<uint32_t> arg(count);
        const bool same_for_all = what != "shuffle" ; // Metal wants the same number in every thread, except for a shuffle's lane
        for (uint32_t i = 0; i < count; ++i) arg[i] = same_for_all && i % shape.workgroup % size ? arg[i - 1] : g() % size;
        const auto run_with = [&](int constant) {
            Kernel k;
            const Bytes r = run_group_op(shape, active, {t, t, I32}, {pack(x), pack(y), to_bytes(arg)}, t, {}, [&](Kernel &q, const Kernel::Values &v) {
                if (reduce || prefix || first) return Kernel::Values{q.call(name, t, {v[0]}, {t})};
                const uint32_t n = constant >= 0 ? q.constant(I16, static_cast<uint32_t>(constant)) : q.cast(0, I16, v[2]);
                if (fill) return Kernel::Values{q.call(name, t, {v[0], v[1], n, q.constant(I16, size)}, {t, t, I16, I16})};
                return Kernel::Values{q.call(name, t, {v[0], n}, {t, I16})};
            }, k)[0];
            Check ok(name + (constant >= 0 ? " by " + std::to_string(constant) : "") + ", " + show(shape));
            for (uint32_t i = 0; i < count; ++i) for (uint32_t c = 0; c < t.n; ++c) {
                const Group at = group_of(active, i, shape.workgroup, size);
                const auto value = [&](const std::vector<uint64_t> &v, int64_t lane) { return v[(at.first + static_cast<uint32_t>(lane)) * t.n + c]; };
                const int64_t n = constant >= 0 ? constant : arg[i], me = at.me;
                uint64_t want = 0;
                if (active[i] && (reduce || prefix)) {
                    const std::string f = prefix ? what.substr(17) : what;
                    bool any = false;
                    at.each([&](uint32_t l) {
                        if (prefix && (l > at.me || (l == at.me && what[7] == 'e'))) return;
                        want = any ? combine(f, one, is_signed, want, value(x, l)) : value(x, l);
                        any = true;
                    });
                    if (!any) want = f == "product" ? encode(one, 1) : 0;
                } else if (active[i] && fill) {
                    const int64_t from = what.back() == 'n' ? me + n : me - n; // Down or up
                    const bool inside = from >= 0 && from < size;
                    const int64_t lane = (from + size) % size;
                    if (!at.has(lane)) continue; // Undefined
                    want = value(inside ? x : y, lane);
                } else if (active[i]) {
                    int64_t from = what == "shuffle" || what == "broadcast" ? n : what == "shuffle_xor" ? me ^ n : what == "shuffle_down" ? me + n : what == "shuffle_up" ? me - n
                                 : what == "shuffle_rotate_down" ? (me + n) % size : what == "shuffle_rotate_up" ? (me + size - n) % size : -1;
                    if (first) { from = size; at.each([&](uint32_t l) { from = std::min<int64_t>(from, l); }); }
                    if (!at.has(from)) continue; // Undefined
                    want = value(x, from);
                }
                const uint64_t got = element(r, one, size_t(i) * t.bytes() / one.bytes() + c);
                ok(got == want || (t.s != Scalar::Int && decode(one, got) == decode(one, want)), "thread " + std::to_string(i) + " gave " + hex(got) + ", expected " + hex(want));
            }
        };
        run_with(-1);
        if (reduce || prefix || first || what == "shuffle") return;
        for (int n : quad ? std::vector<int>{0, 1, 2, 3} : std::vector<int>{0, 1, 5, 31}) run_with(n);
    });
}

// Questions with one answer per group, and the places of the threads.
void test_group_questions(const Shape &shape, bool quad) {
    const uint32_t size = quad ? 4 : 32;
    const std::vector<uint32_t> active = active_threads(shape.workgroup);
    const uint32_t count = static_cast<uint32_t>(active.size());
    std::mt19937 g(3);
    std::vector<uint32_t> x(count), y(count);
    for (uint32_t i = 0; i < count; ++i) { // Groups where all say yes, none, some
        const uint32_t kind = i / size % 4;
        x[i] = kind == 0 ? 1 : kind == 1 ? 0 : g() % 2;
        y[i] = i % size && i % shape.workgroup && kind != 3 ? y[i - 1] : g() % 1000;
    }
    const auto ballot = [&](const Group &at, const std::vector<uint32_t> &v) { uint64_t r = 0; at.each([&](uint32_t l) { if (v[at.first + l]) r |= uint64_t(1) << l; }); return r; };
    const std::vector<uint32_t> ones(count, 1);
    const std::string p = quad ? "air.quad_" : "air.simd_";
    struct Question { std::string name; Type ret; int args; std::function<uint64_t(const Group &, uint32_t)> want; }; // Args: none, a bool, the number y
    const std::vector<Question> all = {
        {p + "all", I1, 1, [&](const Group &at, uint32_t) { return uint64_t(ballot(at, x) == ballot(at, ones)); }},
        {p + "any", I1, 1, [&](const Group &at, uint32_t) { return uint64_t(ballot(at, x) != 0); }},
        {p + "ballot" + (quad ? "" : ".i64"), quad ? I16 : I64, 1, [&](const Group &at, uint32_t) { return ballot(at, x); }},
        {p + "active_threads_mask" + (quad ? "" : ".i64"), quad ? I16 : I64, 0, [&](const Group &at, uint32_t) { return ballot(at, ones); }},
        {p + "is_first", I1, 0, [&](const Group &at, uint32_t) { const uint64_t m = ballot(at, ones); return uint64_t((m & (0 - m)) == uint64_t(1) << at.me); }},
        {"air.is_uniform.i32", I1, 2, [&](const Group &at, uint32_t i) { bool same = true; at.each([&](uint32_t l) { same &= y[at.first + l] == y[i]; }); return uint64_t(same); }},
    };
    for (const Question &f : all) if (!quad || f.args < 2) guarded(f.name, [&] {
        Kernel k;
        const std::vector<uint64_t> got = from_bytes<uint64_t>(run_group_op(shape, active, {I32, I32}, {to_bytes(x), to_bytes(y)}, I64, {}, [&](Kernel &q, const Kernel::Values &v) {
            Kernel::Values args;
            if (f.args == 1) args = {q.op(InstKind::Cmp, 33, I1, {v[0], q.constant(I32, 0)})};
            if (f.args == 2) args = {v[1]};
            const uint32_t r = q.call(f.name, f.ret, args, std::vector<Type>(args.size(), f.args == 1 ? I1 : I32));
            return Kernel::Values{f.ret.bits == 64 ? r : q.cast(1, I64, r)};
        }, k)[0]);
        Check ok(f.name + ", " + show(shape));
        for (uint32_t i = 0; i < count; ++i) {
            const uint64_t want = active[i] ? f.want(group_of(active, i, shape.workgroup, size), i) : 0;
            ok(got[i] == want, "thread " + std::to_string(i) + " gave " + hex(got[i]) + ", expected " + hex(want));
        }
    });
}

void test_group_places(const Shape &shape) {
    struct Place { std::vector<std::string> getters; AirArgKind kind; std::function<uint32_t(uint32_t)> want; }; // First the name of the argument
    const uint32_t n = shape.workgroup;
    const Place all[] = {{{"thread_index_in_simdgroup", "air.get_thread_index_in_simdgroup.i32"}, AirArgKind::ThreadIndexInSimdgroup, [](uint32_t i) { return i % 32; }},
                         {{"simdgroup_index_in_threadgroup", "air.get_simdgroup_index_in_threadgroup.i32"}, AirArgKind::SimdgroupIndexInThreadgroup, [](uint32_t i) { return i / 32; }},
                         {{"threads_per_simdgroup", "air.get_simdgroup_size.i32"}, AirArgKind::ThreadsPerSimdgroup, [](uint32_t) { return 32u; }},
                         {{"simdgroups_per_threadgroup", "air.get_simdgroups_per_threadgroup.i32", "air.get_dispatch_simdgroups_per_threadgroup.i32"}, AirArgKind::SimdgroupsPerThreadgroup, [n](uint32_t) { return (n + 31) / 32; }},
                         {{"thread_index_in_quadgroup"}, AirArgKind::ThreadIndexInQuadgroup, [](uint32_t i) { return i % 4; }},
                         {{"quadgroup_index_in_threadgroup"}, AirArgKind::QuadgroupIndexInThreadgroup, [](uint32_t i) { return i / 4; }}};
    const std::vector<uint32_t> active = active_threads(n);
    for (const Place &p : all) for (const std::string &getter : p.getters) guarded(getter, [&] {
        Kernel k;
        const std::vector<uint32_t> got = from_bytes<uint32_t>(run_group_op(shape, active, {}, {}, I32, {p.kind}, [&](Kernel &q, const Kernel::Values &v) {
            return Kernel::Values{getter.rfind("air.", 0) == 0 ? q.call(getter, I32, {}, {}) : v[1]};
        }, k)[0]);
        Check ok(getter + ", " + show(shape));
        for (uint32_t i = 0; i < active.size(); ++i) ok(got[i] == (active[i] ? p.want(i % n) : 0), "thread " + std::to_string(i) + " gave " + std::to_string(got[i]));
        const bool says_32 = k.compiled.reflection.flags & NM_AIR_REFL_USES_SIMDGROUP_MATRIX;
        ok(says_32, "threadExecutionWidth is not reported as 32");
    });
}

// A grid that is not whole threadgroups: those at its far edges have fewer threads. The expected values follow the definitions of the
// Metal Shading Language Specification, "Attributes for Kernel Function Input Arguments".
void test_grid_edges(std::array<uint32_t, 3> grid, std::array<uint32_t, 3> group) {
    const std::string name = "grid of " + std::to_string(grid[0]) + " x " + std::to_string(grid[1]) + " x " + std::to_string(grid[2]);
    guarded(name, [&] {
        struct Thread { std::array<uint32_t, 3> at, in, group, size; uint32_t index, threads; };
        const uint32_t count = grid[0] * grid[1] * grid[2], full = group[0] * group[1] * group[2];
        std::vector<Thread> all(count);
        for (uint32_t i = 0; i < count; ++i) {
            Thread &t = all[i];
            t.at = {i % grid[0], i / grid[0] % grid[1], i / grid[0] / grid[1]};
            for (uint32_t c = 0; c < 3; ++c) {
                t.in[c] = t.at[c] % group[c];
                t.group[c] = t.at[c] / group[c];
                t.size[c] = std::min(group[c], grid[c] - t.group[c] * group[c]);
            }
            t.index = t.in[0] + t.size[0] * (t.in[1] + t.size[1] * t.in[2]);
            t.threads = t.size[0] * t.size[1] * t.size[2];
        }
        using Want = std::function<uint32_t(const Thread &, uint32_t)>;
        const auto parts = [](uint32_t n, uint32_t of) { return (n + of - 1) / of; };
        const std::vector<std::pair<AirArgKind, Want>> one = {
            {AirArgKind::ThreadIndexInThreadgroup, [](const Thread &t, uint32_t) { return t.index; }},
            {AirArgKind::ThreadIndexInSimdgroup, [](const Thread &t, uint32_t) { return t.index % 32; }},
            {AirArgKind::SimdgroupIndexInThreadgroup, [](const Thread &t, uint32_t) { return t.index / 32; }},
            {AirArgKind::SimdgroupsPerThreadgroup, [&](const Thread &t, uint32_t) { return parts(t.threads, 32); }},
            {AirArgKind::DispatchSimdgroupsPerThreadgroup, [&](const Thread &, uint32_t) { return parts(full, 32); }},
            {AirArgKind::ThreadIndexInQuadgroup, [](const Thread &t, uint32_t) { return t.index % 4; }},
            {AirArgKind::QuadgroupIndexInThreadgroup, [](const Thread &t, uint32_t) { return t.index / 4; }},
            {AirArgKind::QuadgroupsPerThreadgroup, [&](const Thread &t, uint32_t) { return parts(t.threads, 4); }},
            {AirArgKind::DispatchQuadgroupsPerThreadgroup, [&](const Thread &, uint32_t) { return parts(full, 4); }}};
        const std::vector<std::pair<AirArgKind, Want>> three = {
            {AirArgKind::ThreadPosInThreadgroup, [](const Thread &t, uint32_t c) { return t.in[c]; }},
            {AirArgKind::ThreadgroupPosInGrid, [](const Thread &t, uint32_t c) { return t.group[c]; }},
            {AirArgKind::ThreadsPerThreadgroup, [](const Thread &t, uint32_t c) { return t.size[c]; }},
            {AirArgKind::DispatchThreadsPerThreadgroup, [&](const Thread &, uint32_t c) { return group[c]; }},
            {AirArgKind::ThreadgroupsPerGrid, [&](const Thread &, uint32_t c) { return parts(grid[c], group[c]); }},
            {AirArgKind::GridSize, [&](const Thread &, uint32_t c) { return grid[c]; }}};
        Kernel k;
        k.grid = grid;
        k.grid_group = group;
        std::vector<Type> out;
        for (const auto &p : one) { k.builtins.push_back(p.first); out.push_back(I32); }
        for (const auto &p : three) { k.builtins3.push_back(p.first); out.push_back(I32x3); }
        out.push_back(I32); // The sum of a SIMD-group's threads' numbers: the group is the threads that thread_index_in_simdgroup says
        const std::vector<Bytes> r = k.run({}, {}, out, count, [&](Kernel &q, const Kernel::Values &v) {
            Kernel::Values all = v;
            all.push_back(q.call("air.simd_sum.u.i32", I32, {v[0]}, {I32}));
            return all;
        });
        Check ok(name);
        for (size_t n = 0; n < out.size(); ++n) {
            const std::vector<uint32_t> got = from_bytes<uint32_t>(r[n]);
            const uint32_t lanes = out[n].n, stride = lanes == 3 ? 4 : 1;
            for (uint32_t i = 0; i < count; ++i) for (uint32_t c = 0; c < lanes; ++c) {
                uint32_t want = 0;
                if (n < one.size()) want = one[n].second(all[i], c);
                else if (n < one.size() + three.size()) want = three[n - one.size()].second(all[i], c);
                else for (uint32_t l = all[i].index / 32 * 32; l < std::min(all[i].index / 32 * 32 + 32, all[i].threads); ++l) want += l;
                ok(got[i * stride + c] == want, "value " + std::to_string(n) + " of thread " + std::to_string(i) + " is " + std::to_string(got[i * stride + c]) + ", expected " + std::to_string(want));
            }
        }
    });
}

void test_grids() {
    test_grid_edges({17, 5, 3}, {8, 4, 2}); // As the driver's test compute.builtins_nonuniform_3d
    test_grid_edges({16, 8, 2}, {8, 4, 2});
    test_grid_edges({100, 1, 1}, {64, 1, 1});
    test_grid_edges({37, 11, 1}, {32, 8, 1});
    test_grid_edges({3, 5, 7}, {16, 16, 4});
}

// What the driver gives a kernel of OpenCL: the address of three words of global offset and the number of dimensions, in entry 31 of the
// table of addresses.
void set_range(Kernel &k, const std::array<uint32_t, 4> &range) {
    std::vector<uint32_t> words(12, 0xdeadbeefu);
    std::copy(range.begin(), range.end(), words.begin() + 4);  // It lies somewhere in its buffer
    std::vector<uint64_t> table(32);
    for (uint64_t i = 0; i < 31; ++i) table[i] = (i + 1) * NirExec::kVaStep;
    table[31] = 31 * NirExec::kVaStep + 16;
    k.memory[30] = to_bytes(words);
    k.memory[31] = to_bytes(table);
}

// OpenCL's functions, which take the dimension; there is no dimension 3.
void test_work_items(const Shape &shape) {
    const uint32_t n = shape.workgroup, count = n * 3;
    const std::vector<std::pair<const char *, std::function<uint32_t(uint32_t, uint32_t)>>> all = {
        {"air.get_global_id.i32", [](uint32_t i, uint32_t d) { return d ? 0 : i; }}, {"air.get_local_id.i32", [n](uint32_t i, uint32_t d) { return d ? 0 : i % n; }},
        {"air.get_group_id.i32", [n](uint32_t i, uint32_t d) { return d ? 0 : i / n; }}, {"air.get_local_size.i32", [n](uint32_t, uint32_t d) { return d ? 1 : n; }},
        {"air.get_num_groups.i32", [](uint32_t, uint32_t d) { return d ? 1 : 3; }}, {"air.get_local_linear_id.i32", [n](uint32_t i, uint32_t) { return i % n; }}};
    for (const auto &[name, want] : all) guarded(name, [&, f = std::string(name), w = want] {
        std::vector<uint32_t> dim(count);
        for (uint32_t i = 0; i < count; ++i) dim[i] = i % 4;
        Kernel k;
        k.workgroup = n;
        set_range(k, {});
        const bool linear = f.find("linear") != std::string::npos;
        const std::vector<uint32_t> got = from_bytes<uint32_t>(k.run({I32}, {to_bytes(dim)}, {I32}, count, [&](Kernel &q, const Kernel::Values &v) {
            return Kernel::Values{linear ? q.call(f, I32, {}, {}) : q.call(f, I32, {v[0]}, {I32})};
        })[0]);
        Check ok(f + ", " + show(shape));
        for (uint32_t i = 0; i < count; ++i) ok(got[i] == w(i, dim[i]), "thread " + std::to_string(i) + " gave " + std::to_string(got[i]));
    });
}

// clEnqueueNDRangeKernel with a global offset: the IDs begin there (OpenCL C 1.2, 6.12.1), but not the linear ID (OpenCL C 2.0).
void test_global_offset(const Shape &shape) {
    const uint32_t n = shape.workgroup, count = n * 3;
    for (const std::array<uint32_t, 4> &range : {std::array<uint32_t, 4>{100, 70000, 0xFFFFFFF0u, 2}, {3, 0, 0, 1}, {0, 0, 0, 3}, {0, 0, 0, 0}})
        guarded("a global offset", [&] {
            std::vector<uint32_t> dim(count);
            for (uint32_t i = 0; i < count; ++i) dim[i] = i % 4;
            Kernel k;
            k.workgroup = n;
            set_range(k, range);
            const std::vector<Bytes> r = k.run({I32}, {to_bytes(dim)}, {I32, I32, I32, I32}, count, [&](Kernel &q, const Kernel::Values &v) {
                return Kernel::Values{q.call("air.get_global_id.i32", I32, {v[0]}, {I32}), q.call("air.get_global_offset.i32", I32, {v[0]}, {I32}),
                                      q.call("air.get_work_dim.i32", I32, {}, {}), q.call("air.get_global_linear_id.i32", I32, {}, {})};
            });
            Check ok("a global offset of " + std::to_string(range[0]) + " in " + std::to_string(range[3]) + " dimensions, " + show(shape));
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t offset = dim[i] < 3 ? range[dim[i]] : 0;
                const uint32_t want[4] = {(dim[i] ? 0 : i) + offset, offset, range[3] ? range[3] : 3, i};
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint32_t got = from_bytes<uint32_t>(r[c])[i];
                    ok(got == want[c], "thread " + std::to_string(i) + ", value " + std::to_string(c) + ": " + std::to_string(got) + ", expected " + std::to_string(want[c]));
                }
            }
        });
}

// Threads leave a loop at different times: the operation sees those that are still in it, and all of them after it.
void test_group_loop(const Shape &shape) {
    guarded("SIMD-group sum in a loop", [&] {
        const uint32_t n = shape.workgroup, count = n * 4;
        std::mt19937 g(5);
        std::vector<uint32_t> turns(count);
        for (uint32_t &t : turns) t = 1 + g() % 6;
        Kernel k;
        k.chip = shape.chip;
        k.wave = shape.wave;
        k.workgroup = n;
        const std::vector<Bytes> r = k.run({I32}, {to_bytes(turns)}, {I32, I32}, count, [&](Kernel &q, const Kernel::Values &v) {
            const uint32_t head = q.block(), done = q.block(), zero = q.constant(I32, 0), one = q.constant(I32, 1);
            q.branch(head);
            q.at(head);
            const uint32_t i = q.phi(I32, {{zero, 0}, {0, head}}), sum = q.phi(I32, {{zero, 0}, {0, head}});
            const uint32_t s = q.bin(0, I32, sum, q.call("air.simd_sum.u.i32", I32, {q.bin(0, I32, i, one)}, {I32})), next = q.bin(0, I32, i, one);
            q.set_phi(i, 1, next);
            q.set_phi(sum, 1, s);
            q.branch(q.op(InstKind::Cmp, 33, I1, {next, v[0]}), head, done);
            q.at(done);
            return Kernel::Values{s, q.call("air.simd_sum.u.i32", I32, {s}, {I32})};
        });
        const std::vector<uint32_t> in = from_bytes<uint32_t>(r[0]), after = from_bytes<uint32_t>(r[1]);
        Check ok("SIMD-group sum in a loop, " + show(shape));
        const std::vector<uint32_t> all(count, 1);
        std::vector<uint32_t> want(count);
        for (uint32_t i = 0; i < count; ++i) for (uint32_t t = 0; t < turns[i]; ++t)
            group_of(all, i, n, 32).each([&](uint32_t l) { if (turns[group_of(all, i, n, 32).first + l] > t) want[i] += t + 1; });
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t total = 0;
            const Group at = group_of(all, i, n, 32);
            at.each([&](uint32_t l) { total += want[at.first + l]; });
            ok(in[i] == want[i], "in it: thread " + std::to_string(i) + " gave " + std::to_string(in[i]) + ", expected " + std::to_string(want[i]));
            ok(after[i] == total, "after it: thread " + std::to_string(i) + " gave " + std::to_string(after[i]) + ", expected " + std::to_string(total));
        }
    });
}

// A kernel writes the plain members of an argument buffer in device memory, and reads them back.
void test_argument_buffer_writes() {
    guarded("writes to an argument buffer", [&] {
        std::vector<uint32_t> value(kLanes), place(kLanes);
        for (uint32_t i = 0; i < kLanes; ++i) { value[i] = 1000 + i; place[i] = 4 * i; }
        Kernel k;
        k.input_is_argbuf = true;
        std::vector<Bytes> after;
        const std::vector<Bytes> r = k.run({I32, I32}, {to_bytes(value), to_bytes(place)}, {I32, I32, I32}, kLanes, [&](Kernel &q, const Kernel::Values &v) {
            const uint32_t p = q.gep(I32, q.buffer(0), v[1], 1), zero = q.constant(I32, 0);
            q.store(p, q.bin(2, I32, v[0], q.constant(I32, 2)), 4);
            const uint32_t stored = q.load(I32, p, 4);
            const uint32_t old = q.call("air.atomic.global.add.u.i32", I32, {p, q.constant(I32, 7), zero, q.constant(I32, 2), q.constant(I1, 1)}, {I64, I32, I32, I32, I1});
            return Kernel::Values{stored, old, q.load(I32, p, 4)};
        }, &after);
        Check ok("writes to an argument buffer");
        const std::vector<uint32_t> got[4] = {from_bytes<uint32_t>(r[0]), from_bytes<uint32_t>(r[1]), from_bytes<uint32_t>(r[2]), from_bytes<uint32_t>(after[0])};
        for (uint32_t i = 0; i < kLanes; ++i) for (uint32_t n = 0; n < 4; ++n) {
            const uint32_t want = value[i] * 2 + (n < 2 ? 0 : 7);
            ok(got[n][i] == want, "thread " + std::to_string(i) + ", step " + std::to_string(n) + " gave " + std::to_string(got[n][i]) + ", expected " + std::to_string(want));
        }
    });
}

// How the driver has to bind an argument buffer in device memory: as a buffer the kernel writes, then nothing may read it through the
// descriptor of a constant buffer, or as constants. A write to another place does not count.
void test_argument_buffer_access() {
    enum Case { Reads, WritesElsewhere, WritesThroughAnAddress, WritesAfterReading };
    const std::pair<const char *, bool> cases[] = {{"only read", false}, {"read, and a store to another buffer", false}, {"read, and a store through an address from memory", false},
                                                   {"read, then written", true}};
    for (int c = 0; c < 4; ++c) guarded(cases[c].first, [&] {
        Kernel k;
        k.input_is_argbuf = true;
        std::vector<uint32_t> value(kLanes), place(kLanes);
        std::vector<uint64_t> address(kLanes);
        for (uint32_t i = 0; i < kLanes; ++i) { value[i] = 1000 + i; place[i] = 4 * i; address[i] = 4 * NirExec::kVaStep + 4 * i; } // Of buffer 3, the output
        std::vector<Bytes> after;
        const Bytes r = k.run({I32, I32, I64}, {to_bytes(value), to_bytes(place), to_bytes(address)}, {I32}, kLanes, [&](Kernel &q, const Kernel::Values &v) {
            const uint32_t own = q.gep(I32, q.buffer(0), v[1], 1);
            if (c == WritesElsewhere) q.store(q.gep(I32, q.buffer(1), v[1], 1), q.constant(I32, 7), 4);
            if (c == WritesThroughAnAddress) q.store(q.to_pointer(v[2], 1), q.constant(I32, 7), 4);
            if (c == WritesAfterReading) q.store(own, q.constant(I32, 7), 4);
            return Kernel::Values{v[0]};
        }, &after)[0];
        Check ok(std::string("argument buffer: ") + cases[c].first);
        ok(from_bytes<uint32_t>(r) == value, "read other values");
        uint32_t access = 0;
        for (const NmAirBinding &b : k.compiled.meta.bindings) if (b.kind == NM_AIR_BIND_ARGUMENT_BUFFER) access = b.access;
        ok(bool(access & NM_AIR_ACCESS_WRITE) == cases[c].second, "access " + std::to_string(access));
        ok(k.constant_buffers.count(0) == !cases[c].second, k.constant_buffers.count(0) ? "read as constants" : "not read as constants");
        ok(from_bytes<uint32_t>(after[0]) == (cases[c].second ? std::vector<uint32_t>(kLanes, 7) : value), "holds other values");
    });
}
// A pointer to one of two buffers, made in one block and used in another. The driver has the kernel reach a buffer that is too large
// for a descriptor by its 64-bit address (`by_address`, one bit for each buffer): that must not change what the kernel does.
void test_chosen_buffers(uint32_t chip, uint32_t by_address) {
    enum Shape { Selected, Merged, InLocal, InLocalArray };
    static const char *const names[] = {"selected", "merged by a phi", "kept in a local variable", "taken from a local array"};
    for (int shape = 0; shape < 4; ++shape) {
        const std::string name = std::string("pointer ") + names[shape] + ", buffers by address " + std::to_string(by_address) + ", chip " +
                                 std::to_string(chip >> 24 == 0x43 ? 7 : 8) + "xx";
        guarded(name, [&] {
            std::mt19937 g(shape * 4 + by_address);
            std::vector<uint32_t> data[2], bits(kLanes), place[2], want(kLanes);
            for (uint32_t b = 0; b < 2; ++b) {
                for (uint32_t i = 0; i < 2 * kLanes; ++i) data[b].push_back(g());
                for (uint32_t i = 0; i < kLanes; ++i) place[b].push_back(i * 8); // Every thread has its own element
                std::shuffle(place[b].begin(), place[b].end(), g);
            }
            std::vector<uint32_t> after_want[2] = {data[0], data[1]};
            for (uint32_t i = 0; i < kLanes; ++i) {
                bits[i] = g() & 3u;
                const uint32_t b = bits[i] & 1u;
                uint32_t *element = &after_want[b][place[b][i] / 4];
                if (bits[i] & 2u) {
                    want[i] = element[0] * 3u + element[1];
                    element[1] ^= element[0];
                }
            }
            Kernel k;
            k.chip = chip;
            k.global_buffers = by_address;
            std::vector<Bytes> after;
            const Bytes r = k.run({I32x2, I32x2, I32, I32, I32}, {to_bytes(data[0]), to_bytes(data[1]), to_bytes(bits), to_bytes(place[0]), to_bytes(place[1])}, {I32},
                                  kLanes, [&](Kernel &q, const Kernel::Values &v) {
                const uint32_t type = q.pointer(I32, 1);
                const uint32_t one = q.constant(I32, 1), zero = q.constant(I32, 0), eight = q.constant(I32, 8);
                const uint32_t local = shape >= InLocal ? q.local_pointers(type, 2) : 0;
                const uint32_t second = q.bin(10, I32, v[2], one), is_second = q.op(InstKind::Cmp, 33, I1, {second, zero});
                const uint32_t used = q.op(InstKind::Cmp, 33, I1, {q.bin(10, I32, v[2], q.constant(I32, 2)), zero});
                const auto to_element = [&](uint32_t b) { return q.gep(I32, q.buffer(b), v[3 + b], 1); };
                uint32_t p = 0, from = 0;
                if (shape == Selected) {
                    const uint32_t a = to_element(0), b = to_element(1);
                    p = q.choose(is_second, b, a, type);
                } else if (shape == InLocalArray) {
                    q.store(q.gep(I32, local, zero, 0), to_element(0), 8);
                    q.store(q.gep(I32, local, eight, 0), to_element(1), 8);
                    p = q.load_pointer(type, q.gep(I32, local, q.bin(2, I32, second, eight), 0));
                } else {
                    const uint32_t side[2] = {q.block(), q.block()};
                    from = q.block();
                    q.branch(is_second, side[1], side[0]);
                    uint32_t made[2];
                    for (uint32_t b = 0; b < 2; ++b) {
                        q.at(side[b]);
                        made[b] = to_element(b);
                        if (shape == InLocal) q.store(q.gep(I32, local, zero, 0), made[b], 8);
                        q.branch(from);
                    }
                    q.at(from);
                    p = shape == Merged ? q.phi(type, {{made[0], side[0]}, {made[1], side[1]}}) : q.load_pointer(type, q.gep(I32, local, zero, 0));
                }
                const uint32_t use = q.block(), end = q.block();
                q.branch(used, use, end);
                q.at(use);
                const uint32_t next = q.gep(I32, p, q.constant(I32, 4), 1), x = q.load(I32, p, 4), y = q.load(I32, next, 4);
                q.store(next, q.bin(12, I32, x, y), 4);
                const uint32_t sum = q.bin(0, I32, q.bin(2, I32, x, q.constant(I32, 3)), y);
                q.branch(end);
                q.at(end);
                return Kernel::Values{q.phi(I32, {{zero, from}, {sum, use}})};
            }, &after)[0];
            const std::vector<uint32_t> got = from_bytes<uint32_t>(r);
            Check ok(name);
            for (uint32_t i = 0; i < kLanes; ++i) ok(got[i] == want[i], "thread " + std::to_string(i) + " read " + std::to_string(got[i]) + ", expected " + std::to_string(want[i]));
            for (uint32_t b = 0; b < 2; ++b) ok(from_bytes<uint32_t>(after[b]) == after_want[b], "buffer " + std::to_string(b) + " holds other values");
        });
    }
}

void test_argument_buffers() {
    for (uint32_t chip : {NM_AIR_CHIP_ADRENO_740, NM_AIR_CHIP_ADRENO_829}) for (uint32_t mask = 0; mask < 4; ++mask) test_chosen_buffers(chip, mask);
    test_argument_buffer_writes();
    test_argument_buffer_access();
}

// Kernels that cannot be compiled are refused; the process lives on.
void test_refusals() {
    const auto refused = [](const std::string &name, uint32_t workgroup, const Kernel::Body &body) {
        Check ok(name);
        Kernel k;
        k.workgroup = workgroup;
        try {
            k.run({I32}, {Bytes(4 * workgroup)}, {I32}, workgroup, body);
            ok(false, "was compiled");
        } catch (const std::runtime_error &e) {
            ok(std::string(e.what()).rfind("refused: ", 0) == 0, e.what());
        }
    };
    refused("more waves in a threadgroup than the GPU has, and a barrier", 8192, [](Kernel &q, const Kernel::Values &v) {
        q.call_void("air.wg.barrier", {q.constant(I32, 2), q.constant(I32, 1)}, {I32, I32});
        return v;
    });
    refused("a loop without an exit", 64, [](Kernel &q, const Kernel::Values &v) {
        const uint32_t loop = q.block(), after = q.block();
        q.branch(loop);
        q.at(loop);
        q.call("air.atomic.global.add.u.i32", I32, {q.buffer(0), v[0], q.constant(I32, 0), q.constant(I32, 2), q.constant(I1, 1)}, {I64, I32, I32, I32, I1});
        q.branch(loop);
        q.at(after);
        return v;
    });
}

// A barrier, then `depth` branches one in the other, each on a value read in the one around it: the branch stack leaves few waves.
Kernel::Values deep_branches(Kernel &q, uint32_t x, uint32_t depth) {
    q.call_void("air.wg.barrier", {q.constant(I32, 1), q.constant(I32, 1)}, {I32, I32});
    const auto step = [&](uint32_t v, uint32_t n) { return q.bin(0, I32, q.bin(2, I32, v, q.constant(I32, 3)), q.constant(I32, n)); };
    std::vector<uint32_t> value = {x}, from = {0}, after;
    for (uint32_t d = 0; d < depth; ++d) {
        const uint32_t inside = q.block();
        after.push_back(q.block());
        q.branch(q.op(InstKind::Cmp, 33, I1, {q.bin(10, I32, value[d], q.constant(I32, 1)), q.constant(I32, 0)}), inside, after[d]);
        q.at(inside);
        const uint32_t offset = q.bin(2, I32, q.bin(10, I32, value[d], q.constant(I32, 255)), q.constant(I32, 4));
        value.push_back(q.load(I32, q.gep(I32, q.buffer(0), offset, 1), 4));
        from.push_back(inside);
    }
    uint32_t v = step(value[depth], depth), block = from[depth];
    for (uint32_t d = depth; d-- > 0; block = after[d]) {
        q.branch(after[d]);
        q.at(after[d]);
        v = q.phi(I32, {{value[d], from[d]}, {v, block}});
        if (d) v = step(v, d);
    }
    return {v};
}

// What a kernel says about the threads that fit with a barrier (Weverses/NativeMetal-A829 ec0c8b7, deep_barrier).
void test_barrier_waves() {
    std::vector<uint32_t> data(1024);
    std::mt19937 g(9);
    for (uint32_t &v : data) v = g() | (g() % 8 ? 1u : 0u);
    for (uint32_t depth : {1u, 34u, 38u}) guarded("branches in a kernel with a barrier", [&] { // The stack leaves 512 / 34 = 15 waves, 512 / 38 = 13
        Kernel k;
        k.grid = {1024, 1, 1}; // The threadgroup's size is not known to the compiler
        k.grid_group = {128, 1, 1};
        const auto body = [depth](Kernel &q, const Kernel::Values &v) { return deep_branches(q, v[0], depth); };
        const std::vector<uint32_t> got = from_bytes<uint32_t>(k.run({I32}, {to_bytes(data)}, {I32}, 1024, body)[0]);
        Check ok(std::to_string(depth) + " branches and a barrier");
        for (uint32_t i = 0; i < 1024; ++i) {
            const std::function<uint32_t(uint32_t, uint32_t)> run = [&](uint32_t x, uint32_t d) {
                const uint32_t v = d == depth || !(x & 1) ? x : run(data[x & 255], d + 1);
                return d ? v * 3 + d : v;
            };
            const uint32_t want = run(data[i], 0);
            ok(got[i] == want, "thread " + std::to_string(i) + " gave " + std::to_string(got[i]) + ", expected " + std::to_string(want));
        }
        const NmAirReflection &refl = k.compiled.reflection;
        const uint32_t waves = refl.max_waves, lanes = refl.flags & NM_AIR_REFL_DOUBLE_THREADSIZE ? 128 : 64;
        ok(refl.flags & NM_AIR_REFL_CS_HAS_BARRIER, "the barrier is not reported");
        ok(waves >= 2 && waves % 2 == 0, std::to_string(waves) + " waves, which start in pairs");
        ok(depth == 1 || waves < 16, std::to_string(waves) + " waves in spite of the branch stack");
        const auto compiles = [&](uint32_t threads) {
            Kernel fixed;
            fixed.workgroup = threads;
            try {
                fixed.run({I32}, {to_bytes(data)}, {I32}, 1024, body);
                return true;
            } catch (const std::runtime_error &e) {
                ok(std::string(e.what()).rfind("refused: ", 0) == 0, e.what());
                return false;
            }
        };
        ok(compiles(waves * lanes), "a threadgroup of as many threads as fit is refused");
        ok(depth == 1 || !compiles(waves * lanes + 1), "a threadgroup of one thread more is compiled");
    });
}

// Of NaN and a number min, max, clamp and saturate choose the number (IEEE 754-2008, minNum and maxNum). Shaders rely on that in fast
// code too, for what pow() makes of a negative number.
void test_nan_choices() {
    for (Type t : {F32, F16}) for (bool fast : {true, false}) guarded("min and max of NaN", [&] {
        Kernel k;
        k.fast_math = fast;
        const std::string type = t.bits == 16 ? ".f16" : ".f32", prefix = fast && t.bits == 32 ? "air.fast_" : "air.";
        const std::vector<float> x = {-1.0f, -0.25f, -8.0f, -100.0f};
        const uint32_t flags = fast ? kFast : 0;
        struct Case { const char *name; std::vector<double> others; double want; };
        const std::vector<Case> cases = {{"fmax", {0.0}, 0.0}, {"fmax", {0.5}, 0.5}, {"fmin", {2.0}, 2.0}, {"fmin", {1.0}, 1.0}, {"saturate", {}, 0.0}, {"clamp", {0.0, 1.0}, 0.0},
                                         {"clamp", {0.25, 4.0}, 0.25}, {"fmax3", {0.0, 0.0}, 0.0}, {"fmin3", {3.0, 2.0}, 2.0}};
        const std::vector<Bytes> r = k.run({F32}, {to_bytes(x)}, std::vector<Type>(cases.size(), t), 4, [&](Kernel &q, const Kernel::Values &v) {
            const uint32_t base = t.bits == 16 ? q.cast(7, F16, v[0]) : v[0];
            const uint32_t power = q.call(prefix + "powr" + type, t, {base, q.constant(t, encode(t, 2.5))}, {t, t}, flags);
            Kernel::Values out;
            for (const Case &c : cases) {
                Kernel::Values a = {power};
                for (double o : c.others) a.push_back(q.constant(t, encode(t, o)));
                out.push_back(q.call(prefix + c.name + type, t, a, std::vector<Type>(a.size(), t), flags));
            }
            return out;
        });
        Check ok(std::string("min and max of NaN, ") + (fast ? "fast" : "strict") + type);
        for (size_t c = 0; c < cases.size(); ++c) for (uint32_t i = 0; i < 4; ++i) {
            const double got = decode(t, element(r[c], t, i));
            ok(got == cases[c].want, std::string(cases[c].name) + " of NaN and " + std::to_string(cases[c].want) + " gave " + std::to_string(got));
        }
    });
}

// memmove where source and target overlap, in a buffer and in a variable, against the C library's.
void test_overlapping_moves() {
    for (uint32_t bytes : {16u, 23u, 60u, 200u}) for (int32_t shift : {4, -4, 20, -20}) for (bool in_buffer : {true, false}) guarded("memmove", [&] {
        const uint32_t from = shift < 0 ? static_cast<uint32_t>(-shift) : 0, to = from + static_cast<uint32_t>(shift), words = 64;
        std::vector<uint32_t> before(words);
        for (uint32_t i = 0; i < words; ++i) before[i] = 0x01020304u * (i % 50 + 1);
        std::vector<uint32_t> want = before;
        std::memmove(reinterpret_cast<uint8_t *>(want.data()) + to, reinterpret_cast<const uint8_t *>(before.data()) + from, bytes);
        Kernel k;
        k.workgroup = 1;
        std::vector<Bytes> after;
        k.run({I32}, {to_bytes(before)}, {I32}, 1, [&](Kernel &q, const Kernel::Values &v) {
            const uint32_t space = in_buffer ? 1 : 0, memory = in_buffer ? q.buffer(0) : q.local(I32.of(16)); // 64 bytes
            const uint32_t size = std::min(bytes, in_buffer ? bytes : 40u);
            const auto word = [&](uint32_t base, uint32_t n, uint32_t s) { return q.gep(I32, base, q.constant(I32, 4 * n), s); };
            if (!in_buffer) for (uint32_t i = 0; i < 16; ++i) q.store(word(memory, i, 0), q.load(I32, word(q.buffer(0), i, 1), 4), 4);
            const auto at = [&](uint32_t offset) { return q.gep(I8, memory, q.constant(I32, offset), space); };
            q.call_void(in_buffer ? "llvm.memmove.p1.p1.i64" : "llvm.memmove.p0.p0.i64", {at(to), at(from), q.constant(I64, size), q.constant(I1, 0)}, {I64, I64, I64, I1});
            if (!in_buffer) for (uint32_t i = 0; i < 16; ++i) q.store(word(q.buffer(0), i, 1), q.load(I32, word(memory, i, 0), 4), 4);
            return Kernel::Values{v[0]};
        }, &after);
        if (!in_buffer) {
            want = before;
            std::memmove(reinterpret_cast<uint8_t *>(want.data()) + to, reinterpret_cast<const uint8_t *>(before.data()) + from, std::min(bytes, 40u));
        }
        Check ok("memmove of " + std::to_string(bytes) + " bytes by " + std::to_string(shift) + (in_buffer ? " in a buffer" : " in a variable"));
        const std::vector<uint32_t> got = from_bytes<uint32_t>(after[0]);
        for (uint32_t i = 0; i < words; ++i) ok(got[i] == want[i], "word " + std::to_string(i) + " is " + std::to_string(got[i]) + ", expected " + std::to_string(want[i]));
    });
}

// Two vertex functions work out the same position, and one of them hands on a part of the product as well. With fast math the compiler
// may multiply in another order in one of them; [[invariant]] forbids that.
void test_invariant_positions() {
    constexpr uint32_t n = 256;
    const float scale = 0.0008f;
    for (bool more : {false, true}) guarded("invariant position", [&] {
        Kernel k;
        k.vertex = k.invariant = k.fast_math = true;
        const std::vector<Bytes> r = k.run({}, {}, std::vector<Type>(more ? 2 : 1, F32.of(4)), n, [&](Kernel &q, const Kernel::Values &v) {
            const uint32_t m = q.bin(0, I32, q.bin(2, I32, v[0], q.constant(I32, 7)), q.constant(I32, 13));
            const uint32_t a = q.bin(2, F32, q.cast(5, F32, m), q.cast(5, F32, q.bin(0, I32, m, q.constant(I32, 4))), kFast);
            const uint32_t b = q.bin(2, F32, a, q.constant(F32, std::bit_cast<uint32_t>(scale)), kFast);
            Kernel::Values out = {q.splat(b, F32.of(4))};
            if (more) out.push_back(q.splat(a, F32.of(4)));
            return out;
        });
        Check ok(more ? "invariant position, with more outputs" : "invariant position alone");
        const std::vector<float> got = from_bytes<float>(r[0]);
        for (uint32_t i = 0; i < n; ++i) {
            const float m = static_cast<float>(i * 7 + 13), product = m * (m + 4.0f), want = product * scale;
            for (uint32_t c = 0; c < 4; ++c) ok(got[4 * i + c] == want, "vertex " + std::to_string(i) + ": " + std::to_string(got[4 * i + c]) + ", expected " + std::to_string(want));
        }
    });
}

// Every texel of a texture has a value of its own.
Texture numbered_texture(uint32_t dim, bool array, uint32_t width, uint32_t height, uint32_t layers, uint32_t levels) {
    Texture t;
    t.dim = dim;
    t.array = array;
    t.width = width;
    t.height = height;
    t.layers = layers;
    t.allocate(levels);
    uint32_t n = 0;
    for (auto &level : t.levels) for (Texture::Texel &x : level) x = {++n, n * 3, n ^ 0x5a5a, n + 7};
    return t;
}


// read(coord, face, layer, level) of a cube: the faces are the layers of the texture in the order +X, -X, +Y, -Y, +Z, -Z.
void test_cube_read(uint32_t access, bool array, bool half) {
    const std::string name = std::string("air.read_texture_cube") + (array ? "_array" : "") + (half ? ".v4f16" : ".u.v4i32");
    guarded(name, [&] {
        const uint32_t levels = access == 3 ? 1 : 4, cubes = array ? 3 : 1;
        Kernel k;
        k.textures = {{numbered_texture(4, array, 13, 13, 6 * cubes, levels), access}};
        Texture &t = k.textures[0].texture;
        if (half) for (auto &l : t.levels) for (Texture::Texel &x : l) for (uint32_t &c : x) c = std::bit_cast<uint32_t>(float(c % 2048));
        std::vector<uint32_t> at, face, layer, level;
        std::vector<Texture::Texel> want;
        for (uint32_t l = 0; l < levels; ++l) for (uint32_t c = 0; c < 6 * cubes; ++c) for (uint32_t y = 0; y < t.down(l); ++y) for (uint32_t x = 0; x < t.across(l); ++x) {
            at.insert(at.end(), {x, y});
            face.push_back(c % 6);
            layer.push_back(c / 6);
            level.push_back(l);
            want.push_back(*t.at(l, x, y, c));
        }
        const uint32_t count = static_cast<uint32_t>(want.size());
        const Type texel = half ? F16.of(4) : I32x4;
        const Bytes r = k.run({I32x2, I32, I32, I32}, {to_bytes(at), to_bytes(face), to_bytes(layer), to_bytes(level)}, {I32x4}, count, [&](Kernel &q, const Kernel::Values &v) {
            Kernel::Values a = {q.texture(0), q.call("air.get_read_sampler", q.pointer(I8, 2), {}, {}, 0), v[0], v[1]};
            std::vector<Type> types = {I64, I64, I32x2, I32};
            if (array) { a.push_back(v[2]); types.push_back(I32); }
            a.insert(a.end(), {access == 3 ? q.constant(I32, 0) : v[3], q.constant(I32, access)});
            types.insert(types.end(), {I32, I32});
            const uint32_t color = q.extract(q.call_pair(name, texel, I8, a, types), 0, texel);
            return Kernel::Values{half ? q.cast(3, I32x4, color) : color};
        })[0];
        const std::vector<uint32_t> got = from_bytes<uint32_t>(r);
        Check ok(name + ", access " + std::to_string(access));
        for (uint32_t i = 0; i < count; ++i) for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t w = half ? static_cast<uint32_t>(std::bit_cast<float>(want[i][c])) : want[i][c];
            ok(got[4 * i + c] == w, "face " + std::to_string(face[i]) + " cube " + std::to_string(layer[i]) + " level " + std::to_string(level[i]) + " (" + std::to_string(at[2 * i]) + ", " +
                                        std::to_string(at[2 * i + 1]) + ")[" + std::to_string(c) + "] gave " + std::to_string(got[4 * i + c]) + ", expected " + std::to_string(w));
        }
    });
}

// A thread of a read_write texture sees what it wrote before fence().
void test_texture_fence(uint32_t level) {
    if (level && !has_level_slots(default_chip())) return; // Read through the texture cache there
    guarded("read after fence()", [&] {
        constexpr uint32_t kCount = 64;
        Kernel k;
        k.textures = {{numbered_texture(2, false, 256, 1, 1, 3), 3}};
        const Texture before = k.textures[0].texture;
        std::vector<uint32_t> at;
        for (uint32_t i = 0; i < kCount; ++i) at.insert(at.end(), {i, 0});
        const std::vector<Bytes> r = k.run({I32x2}, {to_bytes(at)}, {I32x4, I32x4}, kCount, [&](Kernel &q, const Kernel::Values &v) {
            const uint32_t lod = q.constant(I32, level), access = q.constant(I32, 3);
            const auto read = [&] {
                return q.extract(q.call_pair("air.read_texture_2d.u.v4i32", I32x4, I8, {q.texture(0), q.call("air.get_read_sampler", q.pointer(I8, 2), {}, {}, 0), v[0], lod, access},
                                             {I64, I64, I32x2, I32, I32}), 0, I32x4);
            };
            const uint32_t first = read();
            q.call_void("air.write_texture_2d.u.v4i32", {q.texture(0), v[0], q.bin(0, I32x4, first, q.constant(I32x4, 5)), lod, access}, {I64, I32x2, I32x4, I32, I32});
            q.call_void("air.fence_texture_2d", {q.texture(0)}, {I64});
            return Kernel::Values{first, read()};
        });
        const std::vector<uint32_t> first = from_bytes<uint32_t>(r[0]), second = from_bytes<uint32_t>(r[1]);
        Check ok("read after fence(), level " + std::to_string(level));
        for (uint32_t i = 0; i < kCount; ++i) for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t was = before.levels[level][i][c];
            ok(first[4 * i + c] == was, "before: " + std::to_string(first[4 * i + c]) + ", expected " + std::to_string(was));
            ok(second[4 * i + c] == was + 5, "after: " + std::to_string(second[4 * i + c]) + ", expected " + std::to_string(was + 5));
        }
        for (uint32_t l = 0; l < 3; ++l) if (l != level) ok(k.textures[0].texture.levels[l] == before.levels[l], "level " + std::to_string(l) + " changed");
    });
}

// Levels a shader may name that no texture here has.
constexpr uint32_t kNoLevel[] = {6, 14, 15, 16, 200, 0x7fffffff, 0xfffffffe, 0xffffffff};

// write(color, coord, level) with a level the compiler knows (then all threads write that one) and with one it does not know. The
// textures next to it do not change, whatever the level.
struct LevelCase { uint32_t dim; bool array; uint32_t levels; bool heap; bool shader_write = true; };
void test_level_writes(const LevelCase &c, bool known, uint32_t level_to_write) {
    const auto [dim, array, levels, heap, shader_write] = c;
    if (heap && !has_level_slots(default_chip()) && !(known && level_to_write == 0)) return; // Such a write goes to level 0 there
    const std::string shape = std::string(dim == 4 ? "cube" : "2d") + (array ? "_array" : ""), name = "air.write_texture_" + shape + ".u.v4i32";
    guarded(name, [&, dim = dim, array = array, levels = levels, heap = heap, shader_write = shader_write] {
        const uint32_t layers = (dim == 4 ? 6 : 1) * (array ? 2 : 1);
        Kernel k;
        for (uint32_t n = 0; n < 4; ++n) k.textures.push_back({numbered_texture(dim, array, 16, 16, layers, n == 1 ? levels : 1), 2, shader_write});
        std::vector<Texture> want;
        for (const Kernel::TextureArg &t : k.textures) want.push_back(t.texture);
        std::vector<uint32_t> at, layer, level, value;
        const auto add_write = [&](uint32_t x, uint32_t y, uint32_t face, uint32_t to) {
            at.insert(at.end(), {x, y});
            layer.push_back(face);
            level.push_back(to);
            value.push_back(1000000 + static_cast<uint32_t>(value.size()));
            if (!shader_write && to) return; // Metal wants that usage for a write; at least it goes nowhere else
            if (Texture::Texel *t = want[1].at(to, x, y, face)) t->fill(value.back());
        };
        for (uint32_t l = 0; l < 7; ++l) for (uint32_t face = 0; face < layers; ++face) for (uint32_t i = 0; i < 4; ++i) { // Levels past the last: nothing happens
            const uint32_t x = i & (want[1].across(l) - 1), y = i / 2 & (want[1].down(l) - 1);
            if (known && l != level_to_write) continue;
            if (x + 2 * y != i && want[1].across(l) < 2) continue; // One write per texel
            add_write(x, y, face, l);
        }
        if (!known) for (uint32_t l : kNoLevel) add_write(0, 0, 0, l);
        const uint32_t count = static_cast<uint32_t>(value.size());
        k.workgroup = 1;
        k.textures_in_heap = heap;
        const std::vector<uint64_t> id(count, k.heap_id(1));
        k.run({I32x2, I32, I32, I32, I64}, {to_bytes(at), to_bytes(layer), to_bytes(level), to_bytes(value), to_bytes(id)}, {I32}, count, [&](Kernel &q, const Kernel::Values &v) {
            Kernel::Values a = {heap ? q.to_pointer(v[4], 1) : q.texture(1), v[0]};
            std::vector<Type> types = {I64, I32x2};
            const auto add = [&](uint32_t value, Type t) { a.push_back(value); types.push_back(t); };
            const uint32_t six = q.constant(I32, 6);
            if (dim == 4) add(q.bin(5, I32, v[1], six), I32); // Remainder
            if (array) add(dim == 4 ? q.bin(3, I32, v[1], six) : v[1], I32);
            add(q.splat(v[3], I32x4), I32x4);
            add(known ? q.constant(I32, level_to_write) : v[2], I32);
            add(q.constant(I32, 2), I32);
            q.call_void(name, a, types);
            return Kernel::Values{v[3]};
        });
        Check ok(name + (known ? ", level " + std::to_string(level_to_write) : ", any level") + " of " + std::to_string(levels) + (heap ? ", from an argument buffer" : "") +
                 (shader_write ? "" : ", without the usage"));
        for (uint32_t l = 0; l < levels; ++l) ok(k.textures[1].texture.levels[l] == want[1].levels[l], "level " + std::to_string(l) + " differs");
        for (uint32_t n : {0u, 2u, 3u}) ok(k.textures[n].texture.levels == want[n].levels, "texture " + std::to_string(n) + " changed");
    });
}

// read(coord, level) of a read_write texture with a level known at run time only: 0 past the last level, never a texel of another texture.
void test_level_reads(uint32_t levels, bool heap) {
    guarded("read_write reads at any level", [&] {
        Kernel k;
        for (uint32_t n = 0; n < 4; ++n) k.textures.push_back({numbered_texture(2, false, 16, 16, 1, n == 1 ? levels : 1), 3});
        for (uint32_t n : {0u, 2u, 3u}) for (Texture::Texel &x : k.textures[n].texture.levels[0]) x.fill(0xbad);
        std::vector<uint32_t> level = {0, 1, 2, 3, 4, 5};
        level.insert(level.end(), std::begin(kNoLevel), std::end(kNoLevel));
        const uint32_t count = static_cast<uint32_t>(level.size());
        k.workgroup = 1;
        k.textures_in_heap = heap;
        const std::vector<uint64_t> id(count, k.heap_id(1));
        const std::vector<uint32_t> got = from_bytes<uint32_t>(k.run({I32, I64}, {to_bytes(level), to_bytes(id)}, {I32x4}, count, [&](Kernel &q, const Kernel::Values &v) {
            const uint32_t sampler = q.call("air.get_read_sampler", q.pointer(I8, 2), {}, {}, 0);
            return Kernel::Values{q.extract(q.call_pair("air.read_texture_2d.u.v4i32", I32x4, I8, {heap ? q.to_pointer(v[1], 1) : q.texture(1), sampler, q.constant(I32x2, 0), v[0], q.constant(I32, 3)},
                                                        {I64, I64, I32x2, I32, I32}), 0, I32x4)};
        })[0]);
        Check ok("read_write reads at any level of " + std::to_string(levels) + (heap ? ", from an argument buffer" : ""));
        for (uint32_t i = 0; i < count; ++i) for (uint32_t c = 0; c < 4; ++c) {
            const Texture::Texel *t = k.textures[1].texture.at(level[i], 0, 0, 0);
            const uint32_t want = t ? (*t)[c] : 0;
            ok(got[4 * i + c] == want, "level " + std::to_string(level[i]) + " gave " + std::to_string(got[4 * i + c]) + ", expected " + std::to_string(want));
        }
    });
}

// write(color, coord) of a texture_buffer, which has no levels, and read(coord) after fence().
void test_texture_buffer(uint32_t access, bool heap) {
    guarded("texture_buffer", [&] {
        constexpr uint32_t kCount = 64;
        Kernel k;
        for (uint32_t n = 0; n < 3; ++n) k.textures.push_back({numbered_texture(5, false, 256, 1, 1, 1), access});
        std::vector<Texture> want;
        for (const Kernel::TextureArg &t : k.textures) want.push_back(t.texture);
        std::vector<uint32_t> at(kCount), value(4 * kCount);
        for (uint32_t i = 0; i < kCount; ++i) {
            at[i] = 3 * i + 1;
            for (uint32_t c = 0; c < 4; ++c) value[4 * i + c] = want[1].levels[0][at[i]][c] = 5000 + 10 * i + c;
        }
        k.textures_in_heap = heap;
        const std::vector<uint64_t> id(kCount, k.heap_id(1));
        const std::vector<uint32_t> got = from_bytes<uint32_t>(k.run({I32, I32x4, I64}, {to_bytes(at), to_bytes(value), to_bytes(id)}, {I32x4}, kCount, [&](Kernel &q, const Kernel::Values &v) {
            const uint32_t texture = heap ? q.to_pointer(v[2], 1) : q.texture(1), how = q.constant(I32, access);
            q.call_void("air.write_texture_buffer_1d.u.v4i32", {texture, v[0], v[1], how}, {I64, I32, I32x4, I32});
            if (access != 3) return Kernel::Values{v[1]};
            q.call_void("air.fence_texture_buffer_1d", {texture}, {I64});
            return Kernel::Values{q.extract(q.call_pair("air.read_texture_buffer_1d.u.v4i32", I32x4, I8, {texture, q.call("air.get_read_sampler", q.pointer(I8, 2), {}, {}, 0), v[0], how},
                                                        {I64, I64, I32, I32}), 0, I32x4)};
        })[0]);
        Check ok("texture_buffer, access " + std::to_string(access) + (heap ? ", from an argument buffer" : ""));
        for (uint32_t n = 0; n < 3; ++n) ok(k.textures[n].texture.levels == want[n].levels, "texture " + std::to_string(n) + " differs");
        ok(got == value, "read other values than it wrote");
    });
}

void test_textures() {
    for (uint32_t access : {0u, 1u, 3u}) for (bool array : {false, true}) for (bool half : {false, true}) test_cube_read(access, array, half);
    for (uint32_t level : {0u, 1u, 2u}) test_texture_fence(level);
    for (bool heap : {false, true}) for (uint32_t levels : {1u, 5u}) {
        for (uint32_t dim : {2u, 4u}) for (bool array : {false, true}) {
            test_level_writes({dim, array, levels, heap}, false, 0);
            for (uint32_t level : {0u, 1u, 3u}) test_level_writes({dim, array, levels, heap}, true, level);
        }
        test_level_reads(levels, heap);
    }
    test_level_writes({2, false, 5, true, false}, false, 0);
    for (bool heap : {false, true}) for (uint32_t access : {2u, 3u}) test_texture_buffer(access, heap);
}

// Packed colours. Expected: the formulas for these formats (sRGB: IEC 61966-2-1), in double.
void test_packed_colours() {
    std::vector<uint32_t> words;
    for (uint32_t i = 0; i < 2048; ++i) words.push_back(i * 0x9e3779b1u ^ i << 22 ^ i);
    for (uint32_t i = 0; i < 256; ++i) words.push_back(i * 0x01010101u);
    const uint32_t count = static_cast<uint32_t>(words.size());
    const auto decoded = [](uint32_t byte) { const double c = byte / 255.0; return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); };
    const auto small_float = [](uint32_t v, uint32_t mantissa) { // 5 bits of exponent, no sign
        const uint32_t e = v >> mantissa, m = v & ((1u << mantissa) - 1);
        if (e == 31) return m ? std::nan("") : HUGE_VAL;
        return e ? std::ldexp(1.0 + double(m) / (1u << mantissa), int(e) - 15) : std::ldexp(double(m) / (1u << mantissa), -14);
    };
    const auto snorm = [](uint32_t v, uint32_t bits) { return std::max(double(static_cast<int32_t>(v << (32 - bits)) >> (32 - bits)) / ((1 << (bits - 1)) - 1), -1.0); };
    const auto unpack = [&](const std::string &name, uint32_t lanes, double error, const std::function<double(uint32_t, uint32_t)> &want) {
        guarded(name, [&] {
            const bool half = name.ends_with("f16");
            Kernel k;
            const Bytes r = k.run({I32}, {to_bytes(words)}, {F32.of(4)}, count, [&](Kernel &q, const Kernel::Values &v) {
                const uint32_t color = q.call(name, (half ? F16 : F32).of(lanes), {v[0]}, {I32});
                uint32_t all = q.constant(F32.of(4), 0);
                for (uint32_t c = 0; c < lanes; ++c) {
                    const uint32_t x = q.op(InstKind::ExtractElement, 0, half ? F16 : F32, {color, q.constant(I32, c)});
                    all = q.op(InstKind::InsertElement, 0, F32.of(4), {all, half ? q.cast(8, F32, x) : x, q.constant(I32, c)});
                }
                return Kernel::Values{all};
            })[0];
            const std::vector<float> got = from_bytes<float>(r);
            Check ok(name);
            for (uint32_t i = 0; i < count; ++i) for (uint32_t c = 0; c < lanes; ++c) {
                const double w = want(words[i], c), g = got[4 * i + c];
                ok(std::isnan(w) ? std::isnan(g) : g == w || std::fabs(g - w) <= error, std::to_string(words[i]) + "[" + std::to_string(c) + "] gave " + std::to_string(g) + ", expected " + std::to_string(w));
            }
        });
    };
    const auto srgb = [&](uint32_t u, uint32_t c) { return c == 3 ? (u >> 24) / 255.0 : decoded(u >> 8 * c & 255); };
    unpack("air.unpack.unorm4x8.srgb.v4f32", 4, 1e-6, srgb);
    unpack("air.unpack.unorm4x8.srgb.v4f16", 4, 2.5e-4, srgb); // Half a step of a half below 1
    unpack("air.unpack.unorm.rg11b10f.v3f32", 3, 0, [&](uint32_t u, uint32_t c) { return c < 2 ? small_float(u >> 11 * c & 2047, 6) : small_float(u >> 22, 5); });
    unpack("air.unpack.unorm.rgb9e5.v3f32", 3, 0, [](uint32_t u, uint32_t c) { return std::ldexp(double(u >> 9 * c & 511), int(u >> 27) - 24); });
    unpack("air.unpack.snorm.rgb10a2.v4f32", 4, 1.2e-7, [&](uint32_t u, uint32_t c) { return c < 3 ? snorm(u >> 10 * c & 1023, 10) : snorm(u >> 30, 2); });
    for (bool half : {false, true}) {
        const std::string name = std::string("air.pack.unorm4x8.srgb.v4") + (half ? "f16" : "f32");
        guarded(name, [&] {
            std::vector<float> x;
            for (uint32_t i = 0; i < 4096; ++i) x.push_back(static_cast<float>(i) / 1024.0f * 0.3f - 0.1f);
            for (float special : {0.0f, -0.0f, 1.0f, 2.0f, -5.0f, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), std::nanf("")}) x.push_back(special);
            const uint32_t n = static_cast<uint32_t>(x.size()) / 4;
            Kernel k;
            const std::vector<uint32_t> got = from_bytes<uint32_t>(k.run({F32.of(4)}, {to_bytes(x)}, {I32}, n, [&](Kernel &q, const Kernel::Values &v) {
                return Kernel::Values{q.call(name, I32, {half ? q.cast(7, F16.of(4), v[0]) : v[0]}, {half ? F16.of(4) : F32.of(4)})};
            })[0]);
            Check ok(name);
            for (uint32_t i = 0; i < n; ++i) for (uint32_t c = 0; c < 4; ++c) {
                const double v = std::isnan(x[4 * i + c]) ? 0.0 : std::clamp(half ? double(_mesa_half_to_float(_mesa_float_to_half(x[4 * i + c]))) : double(x[4 * i + c]), 0.0, 1.0);
                const double want = 255.0 * (c == 3 ? v : v < 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1 / 2.4) - 0.055);
                ok(std::fabs((got[i] >> 8 * c & 255) - want) <= 0.501, std::to_string(x[4 * i + c]) + "[" + std::to_string(c) + "] gave " + std::to_string(got[i] >> 8 * c & 255) + ", expected " + std::to_string(want));
            }
        });
    }
}

// Every thread changes the same float. What the additions return must be each partial sum once, whatever the order of the threads.
// Without rasterization rate maps a position on the screen and the one in the picture are the same (CoreRE's unwarpVideo asks).
void test_rate_map_positions() {
    const std::vector<float> places = {0.5f, 0.5f, 639.25f, 17.5f, -3.0f, 4096.0f, 1919.5f, 1079.5f};
    for (const char *way : {"screen_to_physical", "physical_to_screen"}) guarded(way, [&] {
        const Bytes in = to_bytes(places), out = Kernel().run({F32.of(2), I32}, {in, Bytes(1024)}, {F32.of(2)}, 4, [&](Kernel &q, const Kernel::Values &v) {
            return Kernel::Values{q.call("air.map_" + std::string(way) + "_coordinates.v2f32.p2i8.i32", F32.of(2), {v[0], q.buffer(1), q.constant(I32, 0)}, {F32.of(2), I64, I32})};
        })[0];
        Check ok(way);
        ok(out == in, "a position was moved");
    });
}

void test_float_atomics() {
    constexpr uint32_t kCount = 192;
    std::vector<uint32_t> index(kCount);
    for (uint32_t i = 0; i < kCount; ++i) index[i] = i;
    const auto run = [&](const std::string &op, bool by_index, std::vector<float> &old) { // Returns what is in memory afterwards
        std::vector<Bytes> after;
        Kernel k;
        const std::string name = "air.atomic.global." + op + ".f32";
        std::vector<float> memory(kCount, op == "min" || op == "max" ? 100.5f : 0.0f);
        old = from_bytes<float>(k.run({I32, F32}, {to_bytes(index), to_bytes(memory)}, {F32}, kCount, [&](Kernel &q, const Kernel::Values &v) {
            const uint32_t x = by_index ? q.cast(5, F32, v[0]) : q.constant(F32, std::bit_cast<uint32_t>(1.0f)), p = q.gep(F32, q.buffer(1), q.constant(I32, 12), 1);
            return Kernel::Values{q.call(name, F32, {p, x, q.constant(I32, 0), q.constant(I32, 2), q.constant(I1, 1)}, {I64, F32, I32, I32, I1})};
        }, &after)[0]);
        memory = from_bytes<float>(after[1]);
        for (uint32_t i = 0; i < kCount; ++i) if (i != 3 && memory[i] != (op == "min" || op == "max" ? 100.5f : 0.0f)) throw std::runtime_error("changed its neighbour");
        return memory[3];
    };
    for (const auto &[op, sign] : {std::pair<std::string, float>{"add", 1.0f}, {"sub", -1.0f}}) guarded("atomic float " + op, [&] {
        Check ok("atomic float " + op);
        std::vector<float> old;
        const float end = run(op, false, old);
        ok(end == sign * kCount, "sum " + std::to_string(end));
        std::sort(old.begin(), old.end(), [&](float a, float b) { return a * sign < b * sign; });
        for (uint32_t i = 0; i < kCount; ++i) ok(old[i] == sign * float(i), "partial sum " + std::to_string(i) + ": " + std::to_string(old[i]));
        const float sum = run(op, true, old);
        ok(sum == sign * float(kCount * (kCount - 1) / 2), "sum of the indices " + std::to_string(sum));
    });
    for (const auto &[op, want] : {std::pair<std::string, float>{"min", 0.0f}, {"max", float(kCount - 1)}}) guarded("atomic float " + op, [&] {
        std::vector<float> old;
        const float end = run(op, true, old);
        Check ok("atomic float " + op);
        ok(end == want, "gave " + std::to_string(end));
    });
}

// Ifs in ifs with jumps to the end of any if around them, as switch, break and an early return make them. Block 0 is the first, 1 the last.
struct BranchGraph {
    std::mt19937 g;
    std::vector<std::array<uint32_t, 2>> to; // Where a block goes; two equal ones: without a condition
    std::vector<uint32_t> order;             // Each block after all that go to it
    explicit BranchGraph(uint32_t seed) : g(seed), to(2) {
        region(0, 1, {}, 4);
        std::vector<bool> seen(to.size());
        visit(0, seen);
        std::reverse(order.begin(), order.end());
    }
    uint32_t add() {
        to.push_back({});
        return static_cast<uint32_t>(to.size()) - 1;
    }
    void region(uint32_t from, uint32_t end, std::vector<uint32_t> ends, uint32_t depth) {
        ends.push_back(end);
        for (uint32_t n = 1 + g() % 3; n; --n) {
            const uint32_t next = add(), kind = depth ? g() % 4 : 0;
            const uint32_t yes = kind ? add() : ends[g() % ends.size()], no = kind == 3 ? add() : next;
            to[from] = {no, yes};
            if (kind) region(yes, next, ends, depth - 1);
            if (kind == 3) region(no, next, ends, depth - 1);
            from = next;
        }
        to[from] = {end, end};
    }
    void visit(uint32_t b, std::vector<bool> &seen) {
        seen[b] = true;
        if (b != 1) for (uint32_t next : to[b]) if (!seen[next]) visit(next, seen);
        order.push_back(b);
    }
};

// Every thread goes through the blocks that its value chooses, and each block changes the value.
void test_branch_graph(uint32_t chip, uint32_t seed) {
    guarded("branch graph " + std::to_string(seed), [&] {
        constexpr uint32_t kThreads = 512;
        const BranchGraph graph(seed);
        const auto &to = graph.to;
        const auto bit = [](uint32_t b) { return 1u << (b * 7 + 9) % 32; };
        std::vector<uint32_t> in(kThreads), want(kThreads);
        std::mt19937 g(seed);
        for (uint32_t i = 0; i < kThreads; ++i) {
            uint32_t v = in[i] = g();
            for (uint32_t b = 0;; b = to[b][(v & bit(b)) != 0]) {
                v = (v ^ (v >> 15)) * 0x9e3779b1u + b;
                if (b == 1) break;
            }
            want[i] = v;
        }
        Kernel k;
        k.chip = chip;
        const std::vector<uint32_t> got = from_bytes<uint32_t>(k.run({I32}, {to_bytes(in)}, {I32}, kThreads, [&](Kernel &q, const Kernel::Values &x) {
            std::vector<std::vector<AirPhiIncoming>> from(to.size());
            std::vector<uint32_t> block(to.size());
            uint32_t v = x[0];
            for (uint32_t b : graph.order) {
                if (b) {
                    q.at(block[b]);
                    v = from[b].size() == 1 ? from[b][0].val_id : q.phi(I32, from[b]);
                }
                v = q.bin(0, I32, q.bin(2, I32, q.bin(12, I32, v, q.bin(8, I32, v, q.constant(I32, 15))), q.constant(I32, 0x9e3779b1u)), q.constant(I32, b));
                if (b == 1) break; // The last in order too
                for (uint32_t n = 0; n < (to[b][0] == to[b][1] ? 1u : 2u); ++n) {
                    if (from[to[b][n]].empty()) block[to[b][n]] = q.block();
                    from[to[b][n]].push_back({v, block[b]});
                }
                if (to[b][0] == to[b][1]) q.branch(block[to[b][0]]);
                else q.branch(q.op(InstKind::Cmp, 33, I1, {q.bin(10, I32, v, q.constant(I32, bit(b))), q.constant(I32, 0)}), block[to[b][1]], block[to[b][0]]);
            }
            return Kernel::Values{v};
        })[0]);
        Check ok("branch graph " + std::to_string(seed) + ", chip " + std::to_string(chip >> 24 == 0x43 ? 7 : 8) + "xx");
        for (uint32_t i = 0; i < kThreads; ++i) ok(got[i] == want[i], "thread " + std::to_string(i) + " gave " + std::to_string(got[i]) + ", expected " + std::to_string(want[i]));
    });
}
void test_branches() {
    for (uint32_t chip : {NM_AIR_CHIP_ADRENO_740, NM_AIR_CHIP_ADRENO_829}) for (uint32_t seed = 0; seed < 150; ++seed) test_branch_graph(chip, seed);
}

void test_simd_groups() {
    const std::vector<std::string> arithmetic = {"sum", "product", "min", "max", "prefix_inclusive_sum", "prefix_exclusive_sum", "prefix_inclusive_product", "prefix_exclusive_product"};
    const std::vector<std::string> moves = {"shuffle", "shuffle_up", "shuffle_down", "shuffle_xor", "shuffle_rotate_up", "shuffle_rotate_down", "shuffle_and_fill_up",
                                            "shuffle_and_fill_down", "broadcast", "broadcast_first"};
    for (const Shape &s : kGroupShapes) {
        for (const std::string group : {"simd_", "quad_"}) {
            for (const std::string &f : arithmetic) {
                for (Type t : {F32, F16}) test_group_values(s, group + f, t, false);
                for (Type t : {I32, I16, I8}) for (bool is_signed : {false, true}) test_group_values(s, group + f, t, is_signed);
            }
            for (const char *f : {"and", "or", "xor"}) for (Type t : {I32, I16, I8}) test_group_values(s, group + f, t, false);
            for (const std::string &f : moves) for (Type t : {F32, F16, I32, I16, I8}) test_group_values(s, group + f, t, false);
            for (const char *f : {"sum", "prefix_exclusive_sum", "shuffle_down", "shuffle_and_fill_up", "broadcast_first"})
                for (uint32_t n : {2u, 3u, 4u}) test_group_values(s, group + f, F32.of(n), false);
        }
        test_group_questions(s, false);
        test_group_questions(s, true);
        test_group_places(s);
        test_group_loop(s);
        test_work_items(s);
        test_global_offset(s);
    }
}

void test_simd_matrices() {
    for (const Shape &s : kShapes) {
        test_matrix<float>(s, F32);
        test_matrix<uint16_t>(s, F16);
        test_matrix<uint16_t>(s, BF16);
    }
}

} // namespace

int main(int argc, char **argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    const std::pair<const char *, void (*)()> tests[] = {{"integers", test_integers}, {"Metal's integer functions", test_metal_integers},
                                                              {"exact floating point", test_exact_floats}, {"precise math", test_precise_math}, {"fast math", test_fast_math}, {"fast fma", test_fast_fma}, {"half math", test_half_math}, {"bfloat", test_bfloat},
                                                         {"SIMD-groups", test_simd_groups}, {"grids", test_grids}, {"textures", test_textures}, {"packed colours", test_packed_colours}, {"rate map positions", test_rate_map_positions}, {"float atomics", test_float_atomics}, {"argument buffers", test_argument_buffers}, {"refusals", test_refusals}, {"barrier waves", test_barrier_waves}, {"NaN", test_nan_choices}, {"memmove", test_overlapping_moves}, {"positions", test_invariant_positions}, {"simdgroup_matrix", test_simd_matrices}, {"branches", test_branches}};
    for (const auto &[name, test] : tests) {
        if (std::string(name).find(only) == std::string::npos) continue;
        const int before = failures, first = checks;
        test();
        std::printf("[%s] %s: %d checks, %d failed\n", failures == before ? "PASS" : "FAIL", name, checks - first, failures - before);
    }
    return failures != 0;
}
