// SPDX-License-Identifier: MIT
#pragma once

#include "native_metal/command_batch.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nm::pm4_a8xx {

// The order of the draws of a system-memory pass that fills paths the way QuartzCore does: add coverage into a
// transient target, read it back into the picture and set it to zero, perhaps through a clip mask in a second one.
//
// A shader that reads a target sees memory, so what was drawn there before has to leave the colour cache first: a
// clean, an invalidate and a wait. In the recorded order nearly every second draw waits. Draws that touch different
// pixels may change places, so each gets a level: one above the last write of any pixel it reads, and not below the
// last use of any pixel it writes. Raster order keeps the rest right within a level, where one wait is enough for all.
// Within a level, draws of one pipeline are put together unless a pixel they share says otherwise.
//
// What a draw touches is its scissor, or better: the rectangle the front end read from the vertex data of a path blit
// (NM_FS_PATH_RECT), the rectangle that consumes the coverage for the draws that added it, the rectangle that began the
// clip mask for those that read it. QuartzCore's own drawing depends on the last two: coverage left outside, or a mask
// read outside, would show in any order. A draw nobody knows simply touches all of its scissor.
//
// With more than one coverage target each path can add into one that is free where it needs it. That is allowed
// because the target is zero again after every path.
class PathSchedule {
public:
    static constexpr uint32_t kMaxCopies = 8;
    static constexpr uint8_t kAnyCopy = 0xff;       // the draw does not use the coverage target
    enum Reason : uint32_t { Sorted, Targets, Pipelines, SideEffects, Viewports, Tables, OtherState, Barriers,
                             Indirect, NoGain, Reasons };
    // What to take back before a step: state that was set for a draw which now comes earlier.
    enum Reset : uint8_t { ResetViewport = 1, ResetBlendColor = 2, BindAgain = 4 };
    struct Step {
        uint32_t ci;
        uint8_t copy;           // the coverage target this draw uses
        bool drain = false;
        bool unordered = false; // reads and writes a pixel once, so its primitives need not take turns
        uint8_t reset = 0;
    };
    struct Stats { uint32_t fetches = 0, waits = 0, binds = 0, binds_before = 0, copies = 1; };

    std::vector<Step> steps;
    Stats stats;
    Reason reason = Sorted;
    uint32_t refused_opcode = 0;
    // A wait takes a few microseconds, and clearing one more coverage target as long as about one for so many pixels.
    uint32_t pixels_per_wait = 8000;

    template<class PipelineAt>
    bool build(const NmCommandRecord *cmds, const uint8_t *payload, uint32_t begin, uint32_t end,
               const NmRenderPassBeginPayload &rp, uint32_t copies, PipelineAt pipeline_at) {
        const uint32_t w = rp.render_width, h = rp.render_height;
        steps.clear();
        stats = {};
        refused_opcode = 0;
        const auto &cov = rp.colors[2];
        if (!w || !h || w > 16384 || h > 16384 || rp.color_count != 3 || cov.pixel_format != NM_FMT_R32_FLOAT ||
            cov.load_action != NM_LOAD_ACTION_CLEAR || cov.clear_value[0] != 0 ||
            cov.store_action != NM_STORE_ACTION_DONT_CARE) return refuse(Targets);
        whole = {0, 0, w, h};
        if (!collect(cmds, payload, begin, end, pipeline_at)) return false;
        copies = own_units ? std::clamp(copies, 1u, kMaxCopies) : 1u;
        // A canvas draws much the same every frame, so what paid for this size is tried first, and only looked into
        // again every now and then.
        if (copies > 1 && copies == paid.copies && whole == paid.whole && ++paid.times < 32) {
            rank(copies);
            return replay();
        }
        rank(1);
        const uint32_t cost = (copies - 1) * (1 + uint32_t(uint64_t(w) * h / pixels_per_wait));
        if (copies > 1 && levels() > cost) {
            const uint32_t one = levels();
            rank(copies);
            if (levels() + cost >= one) rank(1);
        }
        if (stats.copies > 1) paid = {stats.copies, whole, 0};
        else if (whole == paid.whole) paid = {};
        return replay();
    }

private:
    struct Box {
        uint32_t x0, y0, x1, y1;
        bool valid() const { return x0 < x1 && y0 < y1; }
        bool operator==(const Box &o) const { return x0 == o.x0 && y0 == o.y0 && x1 == o.x1 && y1 == o.y1; }
    };
    // The commands that set the state of a draw. A pipeline bind sets the ones from Vertex on anew.
    enum Slot { Viewport, Table0, Table1, BlendColor, DepthStencil, Vertex, Prefetch, DepthBias, Slots };
    struct State { uint32_t cmd[Slots]{}; };
    struct Draw {
        State state;
        uint32_t ci, bind, pipe;
        uint8_t reads, writes, copy;
        bool adds, starts_unit; // adds coverage; the first to do so after it was last consumed
        bool once;              // see Step::unordered
        Box box;
        uint32_t rank;          // level, then phase
    };
    static constexpr uint32_t kCell = 32, kMixed = UINT32_MAX;
    static constexpr uint32_t kLevel = 1u << 16;
    struct Use {
        uint32_t read_from = 0;     // the first rank that may read what was written here
        uint32_t last = 0;          // one above the last rank that used it, 0: unused
        uint32_t pipe = kMixed;     // the pipeline that did, or several
        // Where a draw of `p` may write here.
        uint32_t write_from(uint32_t p) const { return last - (last != 0 && pipe == p); }
        void read(uint32_t r, uint32_t p) {
            if (r + 1 > last) { last = r + 1; pipe = p; }
            else if (r + 1 == last && pipe != p) pipe = kMixed;
        }
        void write(uint32_t r, uint32_t p) {
            read(r, p);
            read_from = (r / kLevel + 1) * kLevel;
        }
    };
    struct Pipe { uint32_t payload; uint64_t sds; };

    Box whole{};
    struct { uint32_t copies = 0; Box whole{}; uint32_t times = 0; } paid;
    bool own_units = false;         // the coverage target is used by paths alone
    std::vector<Draw> draws;
    std::vector<Pipe> pipes;
    std::vector<Use> grid;
    std::vector<uint32_t> order;
    std::vector<uint64_t> keys, spare;
    bool deep = false;              // more levels or phases than a rank holds

    bool refuse(Reason r, uint32_t opcode = 0) {
        reason = r;
        refused_opcode = opcode;
        steps.clear();
        return false;
    }

    static Box cut(Box a, const Box &b) {
        a = {std::max(a.x0, b.x0), std::max(a.y0, b.y0), std::min(a.x1, b.x1), std::min(a.y1, b.y1)};
        return a.valid() ? a : Box{0, 0, 0, 0};
    }
    static Box join(const Box &a, const Box &b) {
        if (!a.valid()) return b;
        if (!b.valid()) return a;
        return {std::min(a.x0, b.x0), std::min(a.y0, b.y0), std::max(a.x1, b.x1), std::max(a.y1, b.y1)};
    }

    template<class PipelineAt>
    bool collect(const NmCommandRecord *cmds, const uint8_t *payload, uint32_t begin, uint32_t end,
                 PipelineAt &pipeline_at) {
        draws.clear();
        pipes.clear();
        own_units = true;
        State state{};
        Box scissor = whole, mask = whole;
        uint32_t bind = 0, pipe = 0, flags = 0, reads = 0, writes = 0;
        size_t first_add = SIZE_MAX;
        for (uint32_t i = begin + 1; i < end; ++i) {
            const auto &c = cmds[i];
            switch (c.opcode) {
            case NM_CMD_NOP:
                break;
            case NM_CMD_BIND_RENDER_PIPELINE: {
                if (c.payload_bytes < sizeof(NmRenderPipelinePayload)) return refuse(Pipelines);
                const auto &p = pipeline_at(c);
                flags = p.pl.fs_flags;
                if (!(flags & NM_FS_PATH_DRAW)) return refuse(SideEffects);
                reads = (flags >> 8) & 0xffu;
                writes = p.output_mask();
                if ((reads | writes) >> 3) return refuse(Pipelines);
                bind = i;
                for (pipe = 0; pipe < pipes.size(); ++pipe) {
                    if (pipes[pipe].payload == c.payload_offset && pipes[pipe].sds == c.inline_args[2]) break;
                }
                if (pipe == pipes.size()) pipes.push_back({c.payload_offset, c.inline_args[2]});
                for (unsigned k = Vertex; k < Slots; ++k) state.cmd[k] = 0;
                break;
            }
            case NM_CMD_SET_VIEWPORT_SCISSOR: {
                NmViewportScissorPayload v;
                if (c.payload_bytes != sizeof(v)) return refuse(Viewports);
                std::memcpy(&v, payload + c.payload_offset, sizeof(v));
                if (v.viewport_index) return refuse(Viewports);
                scissor = cut({v.scissor_x, v.scissor_y, v.scissor_x + std::min(v.scissor_w, 1u << 20),
                               v.scissor_y + std::min(v.scissor_h, 1u << 20)}, whole);
                state.cmd[Viewport] = i;
                break;
            }
            case NM_CMD_SET_GRAPHICS_BINDLESS:
                if (c.inline_args[0] > 1) return refuse(Tables);
                state.cmd[Table0 + c.inline_args[0]] = i;
                break;
            case NM_CMD_SET_VERTEX_BUFFERS: state.cmd[Vertex] = i; break;
            case NM_CMD_SET_FS_PREFETCH: state.cmd[Prefetch] = i; break;
            case NM_CMD_SET_DEPTH_BIAS: state.cmd[DepthBias] = i; break;
            case NM_CMD_SET_BLEND_COLOR: state.cmd[BlendColor] = i; break;
            case NM_CMD_SET_DEPTH_STENCIL_STATE: state.cmd[DepthStencil] = i; break;
            case NM_CMD_BARRIER:
                // The front end's own, before a draw that reads. The waits between levels stand for it.
                if (c.inline_args[0] != 1 || c.inline_args[1] != 0) return refuse(Barriers);
                break;
            case NM_CMD_DRAW_PRIMITIVES:
            case NM_CMD_DRAW_INDEXED_PRIMITIVES: {
                if (!bind) return refuse(Pipelines);
                Box box = scissor;
                bool known = false, once = false;
                if ((flags & NM_FS_PATH_RECT) && c.opcode == NM_CMD_DRAW_PRIMITIVES && c.inline_args[3]) {
                    const uint64_t r = c.inline_args[3];
                    box = cut({uint16_t(r), uint16_t(r >> 16), uint16_t(r >> 32), uint16_t(r >> 48) & 0x7fffu}, scissor);
                    known = true;
                    once = !(r >> 63) && (reads & writes) == 4;     // NM_PATH_RECT_OVERLAPS
                }
                const bool adds = writes == 4 && !reads && !known;
                const bool consumes = (reads & 4) && (writes & 4) && known;
                if ((reads | writes) & 4 && !adds && !consumes) own_units = false;
                if (consumes && first_add != SIZE_MAX) {
                    for (size_t j = first_add; j < draws.size(); ++j) {
                        if (draws[j].adds) draws[j].box = cut(draws[j].box, box);
                    }
                }
                if (known && !reads && writes == 2) mask = box;         // a new clip mask, set to zero first
                else if (writes & 2) mask = join(mask, box);
                if (reads & 2) box = cut(box, mask);
                draws.push_back({state, i, bind, pipe, uint8_t(reads), uint8_t(writes), kAnyCopy, adds,
                                 adds && first_add == SIZE_MAX, once, box, 0});
                if (adds && first_add == SIZE_MAX) first_add = draws.size() - 1;
                if (consumes) first_add = SIZE_MAX;
                break;
            }
            case NM_CMD_DRAW_PRIMITIVES_INDIRECT:
            case NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT:
                return refuse(Indirect);
            default:
                return refuse(OtherState, c.opcode);
            }
        }
        // Coverage nobody consumed stays for the end of the pass; it must not be drawn into a copy.
        if (first_add != SIZE_MAX) own_units = false;
        return (!draws.empty() && draws.size() < (1u << 24) && pipes.size() <= 0xffu) || refuse(NoGain);
    }

    uint32_t levels() const {
        uint32_t top = 0;
        for (const auto &d : draws) top = std::max(top, d.rank / kLevel);
        return top;
    }

    void rank(uint32_t copies) {
        const uint32_t nx = (whole.x1 + kCell - 1) / kCell, ny = (whole.y1 + kCell - 1) / kCell, area = nx * ny;
        const uint32_t targets = 2 + copies;
        grid.assign(size_t(targets) * area, {});
        deep = false;
        // A draw over the whole target is remembered here instead of in every cell; `most` is the highest of all cells.
        Use all[2 + kMaxCopies]{}, most[2 + kMaxCopies]{};
        stats.copies = copies;
        const auto each = [&](const Box &b, uint32_t t, auto fn) {
            for (uint32_t y = b.y0 / kCell; y <= (b.y1 - 1) / kCell; ++y) {
                Use *row = grid.data() + size_t(t) * area + y * nx;
                for (uint32_t x = b.x0 / kCell; x <= (b.x1 - 1) / kCell; ++x) fn(row[x]);
            }
        };
        const auto lowest = [&](const Draw &d, uint32_t t, bool read, bool write) {
            uint32_t r = 0;
            const auto need = [&](const Use &u) {
                if (read) r = std::max(r, u.read_from);
                if (write) r = std::max(r, u.write_from(d.pipe));
            };
            if (d.box == whole) {
                need(most[t]);
            } else {
                need(all[t]);
                each(d.box, t, need);
            }
            return r;
        };
        uint32_t copy = 0;
        for (auto &d : draws) {
            d.rank = 0;
            d.copy = kAnyCopy;
            if (!d.box.valid()) continue;       // draws nothing
            if (d.starts_unit && copies > 1) {
                uint32_t best = UINT32_MAX;
                for (uint32_t k = 0; k < copies; ++k) {
                    const uint32_t r = lowest(d, 2 + k, false, true);
                    if (r / kLevel < best / kLevel) { best = r; copy = k; }
                }
            }
            if ((d.reads | d.writes) & 4) d.copy = uint8_t(copy);
            uint32_t r = 0;
            const auto target = [&](uint32_t t) { return t == 2 ? 2 + copy : t; };
            for (uint32_t t = 0; t < 3; ++t) {
                const bool read = d.reads >> t & 1, write = d.writes >> t & 1;
                if (read || write) r = std::max(r, lowest(d, target(t), read, write));
            }
            d.rank = r;
            deep = deep || r / kLevel >= 0xfff0u || r % kLevel >= 0xfff0u;
            for (uint32_t t = 0; t < 3; ++t) {
                const bool read = d.reads >> t & 1, write = d.writes >> t & 1;
                if (!read && !write) continue;
                const auto mark = [&](Use &u) { write ? u.write(r, d.pipe) : u.read(r, d.pipe); };
                if (d.box == whole) mark(all[target(t)]);
                else each(d.box, target(t), mark);
                Use &m = most[target(t)];
                const uint32_t from = m.read_from;
                mark(m);
                m.read_from = std::max(m.read_from, from);
            }
        }
    }

    // By rank, then pipeline, then as recorded.
    void sort() {
        const size_t n = draws.size();
        keys.resize(n);
        spare.resize(n);
        order.resize(n);
        uint64_t any = 0;
        for (size_t i = 0; i < n; ++i) {
            keys[i] = (uint64_t(draws[i].rank) << 32 | uint64_t(std::min(draws[i].pipe, 0xffu)) << 24) | i;
            any |= keys[i] ^ keys[0];
        }
        for (unsigned shift = 24; shift < 64; shift += 8) {
            if (!(any >> shift & 0xff)) continue;       // the same everywhere
            uint32_t at[257]{};
            for (uint64_t k : keys) ++at[(k >> shift & 0xff) + 1];
            for (unsigned k = 1; k < 257; ++k) at[k] += at[k - 1];
            for (uint64_t k : keys) spare[at[k >> shift & 0xff]++] = k;
            keys.swap(spare);
        }
        for (size_t i = 0; i < n; ++i) order[i] = uint32_t(keys[i] & 0xffffffu);
    }

    bool replay() {
        if (deep) return refuse(NoGain);
        sort();
        for (size_t i = 0; i < draws.size(); ++i) {
            stats.fetches += draws[i].reads != 0;
            stats.binds_before += i == 0 || draws[i].pipe != draws[i - 1].pipe;
        }
        // The first level waits too if it reads: for what the start of the pass left behind.
        bool first_reads = false;
        for (const auto &d : draws) first_reads = first_reads || (d.reads && d.rank < kLevel);
        const Draw *prev = nullptr;
        State now{};    // what the commands so far have set; 0 is what the pass or the pipeline starts with
        for (uint32_t i : order) {
            const auto &d = draws[i];
            const bool wait = prev ? d.rank / kLevel != prev->rank / kLevel : first_reads;
            bool rebind = !prev || prev->pipe != d.pipe;
            stats.waits += wait;
            stats.binds += rebind;
            uint8_t reset = 0;
            if (now.cmd[Viewport] && !d.state.cmd[Viewport]) { reset |= ResetViewport; now.cmd[Viewport] = 0; }
            if (now.cmd[BlendColor] && !d.state.cmd[BlendColor]) { reset |= ResetBlendColor; now.cmd[BlendColor] = 0; }
            if (!rebind) {
                for (unsigned k = Vertex; k < Slots; ++k) rebind = rebind || (now.cmd[k] && !d.state.cmd[k]);
                if (rebind) reset |= BindAgain;
            }
            if (rebind) {
                steps.push_back({d.bind, d.copy, false, false, reset});
                reset = 0;
                for (unsigned k = Vertex; k < Slots; ++k) now.cmd[k] = 0;
            }
            for (unsigned k = 0; k < Slots; ++k) {
                const uint32_t want = d.state.cmd[k];       // none: a table or depth state the draw does not use
                if (!want || want == now.cmd[k]) continue;
                steps.push_back({want, d.copy, false, false, reset});
                reset = 0;
                now.cmd[k] = want;
            }
            steps.push_back({d.ci, d.copy, wait, d.once, reset});
            prev = &d;
        }
        if (stats.waits >= stats.fetches && stats.binds >= stats.binds_before) return refuse(NoGain);
        reason = Sorted;
        return true;
    }
};

} // namespace nm::pm4_a8xx
