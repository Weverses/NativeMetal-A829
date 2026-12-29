// SPDX-License-Identifier: MIT
// Random passes, drawn in the recorded and in the new order by a small model of the hardware: targets behind a colour cache,
// reads from memory. Every draw has to read the same values and leave the same picture, and no read may meet a write that has
// not reached memory. Build: clang++ -std=c++20 -Ischema/include -Icpp/pm4-a8xx/include path_schedule_test.cpp
#include "pm4_a8xx/path_schedule.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
using nm::pm4_a8xx::PathSchedule;
namespace {
constexpr uint32_t W = 320, H = 256, STEP = 8, NX = W / STEP, NY = H / STEP, N = NX * NY;
struct Rect { uint32_t x0, y0, x1, y1; };
struct Pipe { struct { uint32_t fs_flags; } pl; uint32_t out; uint32_t output_mask() const { return out; } };
struct Truth { uint32_t reads, writes; Rect px; bool zero; };      // what the draw really does, and where
uint64_t mix(uint64_t a, uint64_t b) { a ^= b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2); return a * 0xff51afd7ed558ccdull ^ a >> 33; }
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL " __VA_ARGS__); std::printf("\n"); std::exit(1); } } while (0)

struct Pass {
    std::vector<NmCommandRecord> cmds; std::vector<uint8_t> payload; std::map<uint32_t, Truth> truth; std::map<uint32_t, Pipe> pipes;
    std::mt19937 rng; uint32_t bound = ~0u; Rect sc{0, 0, W, H}; uint32_t vb = 0; bool late = false;
    explicit Pass(uint32_t seed) : rng(seed) { op(NM_CMD_BEGIN_PASS); }
    uint32_t r(uint32_t n) { return uint32_t(rng() % n); }
    NmCommandRecord &op(uint16_t o) { cmds.push_back({}); cmds.back().opcode = o; return cmds.back(); }
    Rect box(const Rect &in) { uint32_t a = in.x0 + r(in.x1 - in.x0), b = in.x0 + r(in.x1 - in.x0), c = in.y0 + r(in.y1 - in.y0), d = in.y0 + r(in.y1 - in.y0);
        return {std::min(a, b), std::min(c, d), std::max(a, b) + 1, std::max(c, d) + 1}; }
    void scissor(const Rect &q) { NmViewportScissorPayload v{}; v.width = W; v.height = H; v.scissor_x = q.x0; v.scissor_y = q.y0; v.scissor_w = q.x1 - q.x0; v.scissor_h = q.y1 - q.y0;
        const uint32_t at = uint32_t(payload.size()); payload.resize(at + sizeof(v)); std::memcpy(payload.data() + at, &v, sizeof(v));
        auto &c = op(NM_CMD_SET_VIEWPORT_SCISSOR); c.payload_offset = at; c.payload_bytes = sizeof(v); sc = q; }
    void pipe(uint32_t id, uint32_t reads, uint32_t writes, bool rect) { if (bound == id) return; bound = id; vb = 0;
        auto &c = op(NM_CMD_BIND_RENDER_PIPELINE); c.payload_offset = 0x10000 + id; c.payload_bytes = sizeof(NmRenderPipelinePayload);
        pipes[c.payload_offset] = {{NM_FS_PATH_DRAW | (rect ? NM_FS_PATH_RECT : 0u) | reads << 8}, writes};
        if (id & 1) { op(NM_CMD_SET_VERTEX_BUFFERS); vb = uint32_t(cmds.size() - 1); } else if (id % 4 == 2 && r(3) == 0) late = true; }
    void draw(uint32_t reads, uint32_t writes, const Rect &px, const Rect *known, bool zero = false) {
        if (late && r(2)) { op(NM_CMD_SET_VERTEX_BUFFERS); late = false; }       // set after a draw with the same pipeline
        if (reads) op(NM_CMD_BARRIER).inline_args[0] = 1;
        auto &t = op(NM_CMD_SET_GRAPHICS_BINDLESS); t.inline_args[0] = r(2); t.inline_args[1] = rng();
        auto &c = op(NM_CMD_DRAW_PRIMITIVES);
        if (known) c.inline_args[3] = uint64_t(known->x0) | uint64_t(known->y0) << 16 | uint64_t(known->x1) << 32 | uint64_t(known->y1) << 48;
        truth[uint32_t(cmds.size() - 1)] = {reads, writes, px, zero}; }
};
struct Surface { std::vector<uint64_t> cache = std::vector<uint64_t>(N), mem = std::vector<uint64_t>(N); std::vector<bool> dirty = std::vector<bool>(N); };
struct Model {
    Surface t[3 + PathSchedule::kMaxCopies];
    std::map<uint32_t, uint64_t> seen;      // what each draw read
    void drain() { for (auto &s : t) { s.mem = s.cache; s.dirty.assign(N, false); } }
    void draw(uint32_t ci, const Truth &d, uint32_t copy, bool ordered) {
        uint64_t in = 0; const auto at = [&](uint32_t k) { return k == 2 && copy ? 2 + copy : k; };
        for (uint32_t y = 0; y < NY; ++y) for (uint32_t x = 0; x < NX; ++x) {
            const uint32_t px = x * STEP, py = y * STEP, i = y * NX + x;
            if (px < d.px.x0 || px >= d.px.x1 || py < d.px.y0 || py >= d.px.y1) continue;
            uint64_t v = ci;
            for (uint32_t k = 0; k < 3; ++k) if (d.reads >> k & 1) { auto &s = t[at(k)];
                if (ordered) CHECK(!s.dirty[i], "draw %u reads target %u at %u,%u before it reached memory", ci, k, px, py);
                v = mix(v, ordered ? s.mem[i] : s.cache[i]); }
            in = mix(in, v);
            for (uint32_t k = 0; k < 3; ++k) if (d.writes >> k & 1) { auto &s = t[at(k)];
                s.cache[i] = k == 2 && d.zero ? 0 : mix(s.cache[i], v); s.dirty[i] = true; } }
        seen[ci] = in; }
};
}
// ns per draw: overlapping paths of about 100 pixels in a canvas of 900x600
int timing() {
    NmRenderPassBeginPayload rp{}; rp.render_width = 900; rp.render_height = 600; rp.color_count = 3; rp.colors[2].pixel_format = NM_FMT_R32_FLOAT;
    rp.colors[2].load_action = NM_LOAD_ACTION_CLEAR; rp.colors[2].store_action = NM_STORE_ACTION_DONT_CARE;
    Pass p(7); const Rect all{0, 0, 900, 600}; p.scissor(all);
    for (uint32_t u = 0; u < 5000; ++u) { const uint32_t x = p.r(800), y = p.r(500); const Rect q{x, y, x + 20 + p.r(80), y + 20 + p.r(80)}; p.pipe(2, 0, 4, false); p.draw(0, 4, q, nullptr); p.pipe(4, 4, 5, true); p.draw(4, 5, q, &q, true); }
    p.op(NM_CMD_END_PASS); PathSchedule s; for (const uint32_t copies : {1u, 4u}) { double best = 1e9; for (int k = 0; k < 40; ++k) { const auto t = std::chrono::steady_clock::now();
        s.build(p.cmds.data(), p.payload.data(), 0, uint32_t(p.cmds.size() - 1), rp, copies, [&](const NmCommandRecord &c) -> const Pipe & { static const Pipe *last; static uint32_t at; if (at != c.payload_offset || !last) { at = c.payload_offset; last = &p.pipes[at]; } return *last; });
        best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t).count()); }
        std::printf("%u target(s): %.0f ns per draw, %.2f ms for %zu draws, %u levels, %zu steps\n", copies, best / double(p.truth.size()), best / 1e6, p.truth.size(), s.stats.waits, s.steps.size()); }
    return 0;
}
int main(int argc, char **argv) {
    if (argc > 1 && !std::strcmp(argv[1], "time")) return timing();
    const uint32_t rounds = argc > 1 ? uint32_t(std::atoi(argv[1])) : 4000; uint64_t fetches = 0, waits[2] = {}, binds = 0, before = 0; uint32_t sorted = 0, reasons[PathSchedule::Reasons] = {};
    for (uint32_t seed = 1; seed <= rounds; ++seed) {
        Pass p(seed); const uint32_t units = 1 + p.r(60), size = 24 + p.r(120); const bool odd = p.r(5) == 0;
        const auto near = [&](Rect in) { Rect q = p.box(in); q.x1 = std::min(q.x1, q.x0 + size); q.y1 = std::min(q.y1, q.y0 + size); return q; };
        const Rect all{0, 0, W, H}; if (p.r(3)) p.scissor(all);                  // else the first draws use the default
        if (p.r(2)) { p.pipe(20, 1, 1, false); p.draw(1, 1, all, nullptr); }                             // a clear that reads the picture
        for (uint32_t u = 0; u < units; ++u) {
            const Rect q = near(all); const uint32_t kind = p.r(8);
            if (kind < 3) {                                                                              // a path: add, consume
                for (uint32_t k = 0, n = 1 + p.r(3); k < n; ++k) { const uint32_t id = 1 + p.r(3); p.pipe(id, 0, 4, false); p.draw(0, 4, p.box(q), nullptr); }
                p.pipe(4, 4, 5, true); p.draw(4, 5, q, &q, true);
            } else if (kind < 6) {                                                                       // a clip mask, a path into it, a picture through it
                p.pipe(5, 0, 2, true); p.draw(0, 2, q, &q); p.scissor(q); p.pipe(6, 0, 2, false); p.draw(0, 2, p.box(q), nullptr);
                p.pipe(2, 0, 4, false); p.draw(0, 4, p.box(q), nullptr); p.pipe(7, 4, 6, true); p.draw(4, 6, q, &q, true); p.scissor(all);
                for (uint32_t k = 0, n = 1 + p.r(2); k < n; ++k) { const uint32_t rd = p.r(2) ? 3 : 2; p.pipe(8 + rd, rd, 1, false); p.draw(rd, 1, p.r(2) ? q : p.box(q), nullptr); }
            } else if (kind == 6) { if (p.r(2)) p.scissor(q); const Rect s = p.sc; p.pipe(12, 0, 1, false); p.draw(0, 1, p.box(s), nullptr); p.scissor(all);   // drawn straight
            } else if (odd) { const uint32_t rd = (p.r(2) ? 4 : 0) | p.r(2); uint32_t wr = 1 + p.r(7); if (!rd && wr == 4) wr = 5; p.pipe(30 + rd * 8 + wr, rd, wr, false); p.draw(rd, wr, p.box(all), nullptr); }      // anything, but coverage
                // is only added inside the rectangle that consumes it and the mask only read inside its own (see path_schedule.hpp)
        }
        p.op(NM_CMD_END_PASS);
        NmRenderPassBeginPayload rp{}; rp.render_width = W; rp.render_height = H; rp.color_count = 3; rp.colors[2].pixel_format = NM_FMT_R32_FLOAT;
        rp.colors[2].load_action = NM_LOAD_ACTION_CLEAR; rp.colors[2].store_action = NM_STORE_ACTION_DONT_CARE;
        Model a; for (auto &[ci, d] : p.truth) a.draw(ci, d, 0, false);
        for (const uint32_t copies : {1u, 4u}) {
            PathSchedule s; s.pixels_per_wait = UINT32_MAX; const bool ok = s.build(p.cmds.data(), p.payload.data(), 0, uint32_t(p.cmds.size() - 1), rp, copies, [&](const NmCommandRecord &c) -> const Pipe & { return p.pipes[c.payload_offset]; });
            ++reasons[s.reason]; if (!ok) continue;
            Model b; b.drain(); size_t drawn = 0; uint32_t pipe = 0, state[4] = {}, vb = 0;
            // the state each draw had in the recorded order
            std::map<uint32_t, std::array<uint32_t, 5>> want; { std::array<uint32_t, 5> w{}; for (uint32_t i = 0; i < p.cmds.size(); ++i) { const auto &c = p.cmds[i];
                if (c.opcode == NM_CMD_BIND_RENDER_PIPELINE) { w[0] = c.payload_offset; w[4] = 0; } if (c.opcode == NM_CMD_SET_VIEWPORT_SCISSOR) w[1] = i;
                if (c.opcode == NM_CMD_SET_GRAPHICS_BINDLESS) w[2 + c.inline_args[0]] = i; if (c.opcode == NM_CMD_SET_VERTEX_BUFFERS) w[4] = i; if (c.opcode == NM_CMD_DRAW_PRIMITIVES) want[i] = w; } }
            for (const auto &q : s.steps) { const auto &c = p.cmds[q.ci];
                if (q.reset & PathSchedule::ResetViewport) state[0] = 0;
                if (q.reset & PathSchedule::BindAgain) CHECK(c.opcode == NM_CMD_BIND_RENDER_PIPELINE, "seed %u: bound again without a bind", seed);
                if (q.drain) { b.drain(); ++waits[copies > 1]; }
                if (c.opcode == NM_CMD_BIND_RENDER_PIPELINE) { pipe = c.payload_offset; vb = 0; } else if (c.opcode == NM_CMD_SET_VIEWPORT_SCISSOR) state[0] = q.ci;
                else if (c.opcode == NM_CMD_SET_GRAPHICS_BINDLESS) state[1 + c.inline_args[0]] = q.ci; else if (c.opcode == NM_CMD_SET_VERTEX_BUFFERS) vb = q.ci;
                else if (c.opcode == NM_CMD_DRAW_PRIMITIVES) { const auto &w = want[q.ci]; const auto &d = p.truth[q.ci];
                    CHECK(w[0] == pipe && w[1] == state[0] && (!w[2] || w[2] == state[1]) && (!w[3] || w[3] == state[2]) && w[4] == vb, "seed %u: draw %u has another state", seed, q.ci);
                    CHECK(((d.reads | d.writes) & 4) == 0 || q.copy < copies, "seed %u: draw %u uses copy %u", seed, q.ci, q.copy);
                    b.draw(q.ci, d, (d.reads | d.writes) & 4 ? q.copy : 0, true); ++drawn; } }
            CHECK(drawn == p.truth.size(), "seed %u: %zu of %zu draws", seed, drawn, p.truth.size());
            CHECK(a.seen == b.seen, "seed %u, %u copies: a draw read something else", seed, copies);
            CHECK(a.t[0].cache == b.t[0].cache && a.t[1].cache == b.t[1].cache, "seed %u, %u copies: another picture", seed, copies);
            ++sorted; if (copies == 1) { fetches += s.stats.fetches; binds += s.stats.binds; before += s.stats.binds_before; }
        }
    }
    CHECK(sorted > 0 && waits[0] < fetches, "no pass reduced its feedback waits");
    std::printf("PASS %u passes put in order; reading draws %llu, waits %llu with one coverage target, %llu with four; pipeline changes %llu -> %llu; not ordered:", sorted, (unsigned long long)fetches, (unsigned long long)waits[0], (unsigned long long)waits[1], (unsigned long long)before, (unsigned long long)binds);
    for (uint32_t i = 1; i < PathSchedule::Reasons; ++i) if (reasons[i]) std::printf(" reason %u: %u", i, reasons[i]);
    std::printf("\n");
}
