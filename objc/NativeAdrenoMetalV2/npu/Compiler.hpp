// SPDX-License-Identifier: MIT
// Graph lowering, HMX weight packing, pad folding, liveness allocation and cascade
// selection adapted from X1EMpsGraphNpuCompiler.hpp at eaa3489.
// Copyright (c) 2026 sqlsec and the Snapdragon Hackintosh contributors.
#pragma once
#include "Graph.hpp"

namespace nm_npu {
static inline uint16_t f32_to_f16_bits(float v) {
    __fp16 h = (__fp16)v;
    uint16_t b = 0u;
    memcpy(&b, &h, 2u);
    return b;
}

static inline void pack_hmx_a_rm_f16(const uint16_t *src, uint32_t M, uint32_t K,
                                     uint32_t src_stride, std::vector<uint16_t> &dst) {
    const uint32_t n_mt = (M + 31u) >> 5;
    const uint32_t n_kt = (K + 31u) >> 5;
    const size_t base = dst.size();
    dst.resize(base + (size_t)n_mt * n_kt * 1024u, 0u);
    uint16_t *out = dst.data() + base;
    for (uint32_t r0 = 0u; r0 < M; r0 += 2u) {
        const uint32_t r_tile = r0 >> 5;
        const uint32_t r_vec  = (r0 >> 1) & 15u;
        const uint16_t *s0 = src + (size_t)r0 * src_stride;
        const uint16_t *s1 = (r0 + 1u < M) ? (src + (size_t)(r0 + 1u) * src_stride) : nullptr;
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            uint16_t *tile_vec = out + ((size_t)r_tile * n_kt + kt) * 1024u + r_vec * 64u;
            const uint32_t c0 = kt * 32u;
            const uint32_t rem = (c0 < K) ? std::min<uint32_t>(32u, K - c0) : 0u;
            for (uint32_t c = 0u; c < rem; ++c) {
                tile_vec[c * 2u + 0u] = s0[c0 + c];
                tile_vec[c * 2u + 1u] = s1 ? s1[c0 + c] : 0u;
            }
        }
    }
}

static inline bool try_a_prepack_ig3_conv(uint32_t Nb, uint32_t Ci, uint32_t Hi, uint32_t Wi,
                                          uint32_t Co, uint32_t KH, uint32_t KW,
                                          uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw,
                                          uint32_t Ho, uint32_t Wo, uint32_t groups,
                                          const std::vector<float> &wvals_oihw,
                                          std::vector<uint16_t> &out_packed) {
    if (KH != 3u || KW != 3u || sh != sw || sh != 1u || ph != 1u || pw != 1u) return false;
    if (Nb != 1u || Ho != (Hi + 2u * ph - 3u) / sh + 1u || Wo != (Wi + 2u * pw - 3u) / sw + 1u ||
        Wo == 0u || Wo > 512u || Ho == 0u || groups != 1u) return false;
    if (wvals_oihw.size() != (size_t)Co * Ci * 9u) return false;
    const uint32_t Co_blk = std::min<uint32_t>(Co, 512u);
    const uint32_t Wo_pad = (Wo + 31u) & ~31u;
    const size_t K_pad = ((size_t)Ci * 4u + 31u) & ~(size_t)31u;
    const size_t M_pad = ((size_t)Co_blk + 31u) & ~(size_t)31u;
    const uint32_t buf_len = (Wo_pad * sw + 256u) & ~63u;
    const size_t need_min = (3u * M_pad * K_pad + 3u * (size_t)Wo_pad * K_pad + M_pad * Wo_pad) * 2u +
                            4u * (size_t)buf_len * 2u + 8192u;
    if (need_min > 2600000u) return false;
    const uint32_t Kd = Ci * 4u;
    out_packed.clear();
    std::vector<uint16_t> stage;
    for (uint32_t co0 = 0u; co0 < Co; co0 += Co_blk) {
        const uint32_t co_cur = std::min<uint32_t>(Co_blk, Co - co0);
        for (uint32_t dy = 0u; dy < 3u; ++dy) {
            stage.assign((size_t)co_cur * Kd, 0u);
            for (uint32_t r = 0u; r < co_cur; ++r) {
                uint16_t *sr = stage.data() + (size_t)r * Kd;
                for (uint32_t ic = 0u; ic < Ci; ++ic) {
                    const float *w = wvals_oihw.data() + (((size_t)(co0 + r) * Ci + ic) * 3u + dy) * 3u;
                    for (uint32_t kw = 0u; kw < 3u; ++kw) sr[ic * 4u + kw] = f32_to_f16_bits(w[kw]);
                }
            }
            pack_hmx_a_rm_f16(stage.data(), co_cur, Kd, Kd, out_packed);
        }
    }
    return true;
}

static inline bool try_a_prepack_nchw_conv(uint32_t Nb, uint32_t Ci, uint32_t Hi, uint32_t Wi,
                                           uint32_t Co, uint32_t KH, uint32_t KW,
                                           uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw,
                                           uint32_t Ho, uint32_t Wo, uint32_t groups,
                                           const std::vector<float> &wvals_oihw,
                                           std::vector<uint16_t> &out_packed) {
    if (!Hi || groups != 1u || Wo == 0u || Ho == 0u || Nb != 1u) return false;
    if (KH == 1u && KW == 1u && sh == 1u && sw == 1u && ph == 0u && pw == 0u) {
        if (Co > 2048u || Ci > 2048u || (Ho * Wo == 1u && Co > 512u)) return false;
        const size_t n_mt = (Co + 31u) >> 5, n_kt = (Ci + 31u) >> 5;
        if ((n_mt * n_kt * 1024u) * 2u > 8u * 1024u * 1024u) return false;
        std::vector<uint16_t> raw(wvals_oihw.size());
        narrow(wvals_oihw.data(), raw.data(), wvals_oihw.size());
        out_packed.clear();
        pack_hmx_a_rm_f16(raw.data(), Co, Ci, Ci, out_packed);
        return true;
    }
    const uint32_t W_tile = (Wo > 512u) ? 512u : Wo;
    const uint32_t Wo_pad = (W_tile + 31u) & ~31u;
    if (Wo_pad > 512u || Wo_pad == 0u) return false;
    const uint32_t rowpack = ((sw == 1u || sw == 2u) && KW >= 2u) ? 1u : 0u;
    const uint32_t KW_e = rowpack ? (KW + (KW & 1u)) : KW;
    const uint32_t Kg_e = Ci * KH * KW_e;
    const uint32_t Kg_w = Ci * KH * KW;
    const uint32_t buf_len = rowpack ? ((Wo * sw + KW_e + 128u + pw + Wi + 63u) & ~63u) : 0u;
    const uint32_t Co_blk = (Co > 512u) ? 512u : Co;
    const size_t K_pad = ((size_t)Kg_e + 31u) & ~(size_t)31u;
    const size_t M_pad = ((size_t)Co_blk + 31u) & ~(size_t)31u;
    const size_t need_min = (M_pad * K_pad + (size_t)Wo_pad * K_pad + M_pad * Wo_pad) * 2u +
                            K_pad * 8u + 4u * (size_t)buf_len * 2u + 8192u;
    if (need_min > 2600000u) return false;
    std::vector<uint16_t> raw(wvals_oihw.size());
    narrow(wvals_oihw.data(), raw.data(), wvals_oihw.size());
    out_packed.clear();
    if (KW_e == KW) {
        for (uint32_t co0 = 0u; co0 < Co; co0 += Co_blk) {
            uint32_t co_cur = std::min<uint32_t>(Co_blk, Co - co0);
            pack_hmx_a_rm_f16(raw.data() + (size_t)co0 * Kg_w, co_cur, Kg_e, Kg_w, out_packed);
        }
        return true;
    }
    std::vector<uint16_t> stage;
    for (uint32_t co0 = 0u; co0 < Co; co0 += Co_blk) {
        const uint32_t co_cur = std::min<uint32_t>(Co_blk, Co - co0);
        stage.assign((size_t)co_cur * Kg_e, 0u);
        for (uint32_t r = 0u; r < co_cur; ++r) {
            const uint16_t *wr = raw.data() + (size_t)(co0 + r) * Kg_w;
            uint16_t *sr = stage.data() + (size_t)r * Kg_e;
            for (uint32_t t = 0u; t < Ci * KH; ++t) {
                memcpy(sr + (size_t)t * KW_e, wr + (size_t)t * KW, (size_t)KW * 2u);
            }
        }
        pack_hmx_a_rm_f16(stage.data(), co_cur, Kg_e, Kg_e, out_packed);
    }
    return true;
}


// All dimension products used by lowering must be bounded before packing.
static bool compile(Graph &rec, Plan &plan, bool allowFP32) {
    // Nodes are topologically ordered. Track provenance, not just the feed
    // type: a constant or any intermediate can introduce a narrowing.
    std::unordered_set<Key> narrowed;
    for (const auto &op : rec.ops) {
        if (op.out_dtype == fp32 && !allowFP32) {
            plan.reason = "fp32-needs-consent";
            return false;
        }
        bool fromFP32 = std::any_of(op.in_tensors.begin(),op.in_tensors.end(),
                                    [&](Key k) { return narrowed.count(k); });
        if (fromFP32 && (op.kind == Op::Compare || op.kind == Op::Select || op.out_dtype == i32 ||
                         (op.kind == Op::Reduce && op.mode == X1E_NPU_RED_ARGMAX))) {
            plan.reason = "fp32-discrete";
            return false;
        }
        if (op.out_dtype == fp32 || fromFP32) narrowed.insert(op.out_tensor);
    }
    std::unordered_map<Key, uint32_t> feed_slot_idx, result_slot_idx;
    for (auto &input : plan.inputs) {
        feed_slot_idx[input.key] = uint32_t(&input - plan.inputs.data());
        input.is_nchw_conv = input.shape.size() == 4 && input.shape[0] == 1 && input.type == fp32;
    }
    for (auto &out : plan.outputs)
        result_slot_idx[out.key] = uint32_t(&out - plan.outputs.data());
    if (rec.ops.size() > 2048) return false;
    for (auto &op : rec.ops) {
        if (auto it = feed_slot_idx.find(op.out_tensor); it != feed_slot_idx.end()) {
            if (op.kind != Op::Placeholder) return false;
            op.out_shape = plan.inputs[it->second].shape;
        } else if (auto it = result_slot_idx.find(op.out_tensor); it != result_slot_idx.end()) {
            op.out_shape = plan.outputs[it->second].shape;
        }
        if (op.kind == Op::ConstData || op.kind == Op::ConstScalar) {
            auto &c = *rec.consts.at(op.out_tensor);
            size_t n = count(c.shape);
            if (!n || (c.dataType != fp32 && c.dataType != fp16 && c.dataType != i32)) return false;
            if (c.is_scalar) {
                if (c.dataType == i32 || !std::isfinite(c.scalar_val) || std::abs(c.scalar_val) > 65504) {
                    plan.reason = "constant-range";
                    return false;
                }
            } else {
                if (c.bytes.size() != n * (c.dataType == fp16 ? 2 : 4)) return false;
                if (c.dataType == i32) continue;
                for (size_t i = 0; i < n; ++i) {
                    float v = c.dataType == fp32 ? ((const float *)c.bytes.data())[i] : ((const __fp16 *)c.bytes.data())[i];
                    if (!std::isfinite(v) || std::abs(v) > 65504) { plan.reason = "constant-range"; return false; }
                }
            }
        } else if (!count(op.out_shape) && op.kind != Op::Unary && op.kind != Op::ReLU &&
                   op.kind != Op::Tanh && op.kind != Op::SoftMax && op.kind != Op::Clamp) return false;
    }

    // Build producer map & consumer count for fusion
    std::unordered_map<Key, size_t> prod_idx;
    std::unordered_map<Key, uint32_t> cons_cnt;
    std::unordered_map<Key, std::vector<size_t>> cons_list;
    for (size_t i = 0; i < rec.ops.size(); ++i) {
        const auto & op = rec.ops[i];
        prod_idx[op.out_tensor] = i;
        for (Key in_t : op.in_tensors) {
            if (in_t) {
                cons_cnt[in_t]++;
                cons_list[in_t].push_back(i);
            }
        }
    }

    // Broadcasting follows the *use* shape, including a reshape of a
    // constant. Left padding with ones cannot turn a spatial axis into C.
    auto shapeOfKey = [&](Key k) -> const Shape & { return rec.ops[prod_idx.at(k)].out_shape; };
    auto channelOnly = [&](Key k, const Shape &out) {
        auto &shape = shapeOfKey(k);
        return !shape.empty() && shape.size() <= out.size() && shape.back() == out.back() &&
               std::all_of(shape.begin(),shape.end()-1,[](int64_t d) { return d == 1; });
    };

    // Helper: resolve constant tensor (follows Reshape aliases)
    auto resolve_const = [&](Key t) -> const Constant * {
        for (int depth = 0; depth < 8; ++depth) {
            auto cit = rec.consts.find(t);
            if (cit != rec.consts.end()) return cit->second.get();
            auto pit = prod_idx.find(t);
            if (pit == prod_idx.end()) return nullptr;
            const auto & pop = rec.ops[pit->second];
            if (pop.kind == Op::Reshape && !pop.in_tensors.empty()) {
                t = pop.in_tensors[0];
                continue;
            }
            return nullptr;
        }
        return nullptr;
    };

    auto const_to_f32_vec = [&](const Constant *rc, std::vector<float> &out) -> bool {
        if (!rc) return false;
        if (rc->is_scalar) {
            out.assign(count(rc->shape), (float)rc->scalar_val);
            return true;
        }
        if (rc->dataType == 0x10000020u && (rc->bytes.size() % 4u) == 0u) {
            const size_t n = rc->bytes.size() / 4u;
            out.resize(n);
            memcpy(out.data(), rc->bytes.data(), rc->bytes.size());
            return true;
        }
        if (rc->dataType == 0x10000010u && (rc->bytes.size() % 2u) == 0u) {
            const size_t n = rc->bytes.size() / 2u;
            out.resize(n);
            const uint16_t *h = reinterpret_cast<const uint16_t *>(rc->bytes.data());
            widen(h, out.data(), n);
            return true;
        }
        return false;
    };

    // Emit EXEC_GRAPH tensors & ops
    struct TensorMeta {
        uint16_t tid = 0xFFFFu;
        uint32_t dims[4] = {1u, 1u, 1u, 1u}; // NCHW [1,C,H,W] if is_nchw else original shape
        uint32_t raw_dims[4] = {1u, 1u, 1u, 1u};
        uint32_t rank = 4u;
        bool is_nchw = false;
        // Deferred zero pad (bottom/right only): tid still holds the unpadded NCHW tensor, dims[] are the
        // padded shape. Only produced for a Pad whose sole consumer is a DWConv2D; that consumer either
        // folds it (stride-2 3x3 VALID -> DWCONV3 pad=0 with explicit Ho/Wo; kernels zero-fill
        // out-of-range taps) or materializes the PAD op first.
        uint32_t vpad_b = 0u, vpad_r = 0u;
    };
    std::vector<x1e_npu_graph_tensor_t> g_tensors;
    std::vector<x1e_npu_graph_op_t> g_ops;
    std::vector<uint8_t> wt_data;
    std::unordered_map<Key, TensorMeta> tmap;
    std::unordered_set<size_t> consumed_ops;

    auto add_wt = [&](const void *data, uint32_t bytes, uint16_t dtype, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) -> uint16_t {
        if (wt_data.size()+bytes > maxBytes) throw std::length_error("weights");
        uint32_t off = (uint32_t)wt_data.size();
        uint32_t al = (bytes + 127u) & ~127u;
        wt_data.resize(off + al, 0u);
        if (bytes > 0u && data) memcpy(wt_data.data() + off, data, bytes);
        x1e_npu_graph_tensor_t t{};
        t.loc = X1E_NPU_TLOC_EXT_BUF;
        t.dtype = dtype;
        t.ext_idx = 1u; // wt_buf
        t.byte_offset = off;
        t.byte_size = bytes;
        t.dims[0] = d0; t.dims[1] = d1; t.dims[2] = d2; t.dims[3] = d3;
        uint16_t id = (uint16_t)g_tensors.size();
        g_tensors.push_back(t);
        return id;
    };

    auto add_interm = [&](uint32_t bytes, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) -> uint16_t {
        x1e_npu_graph_tensor_t t{};
        t.loc = X1E_NPU_TLOC_VTCM_ARENA;
        t.dtype = X1E_NPU_DTYPE_FP16;
        t.ext_idx = 0u;
        t.byte_offset = 0u;
        t.byte_size = bytes;
        t.dims[0] = d0; t.dims[1] = d1; t.dims[2] = d2; t.dims[3] = d3;
        uint16_t id = (uint16_t)g_tensors.size();
        g_tensors.push_back(t);
        return id;
    };

    auto add_ext_io = [&](uint32_t ext_idx, uint32_t bytes, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) -> uint16_t {
        x1e_npu_graph_tensor_t t{};
        t.loc = X1E_NPU_TLOC_EXT_BUF;
        t.dtype = X1E_NPU_DTYPE_FP16;
        t.ext_idx = ext_idx;
        t.byte_offset = 0u;
        t.byte_size = bytes;
        t.dims[0] = d0; t.dims[1] = d1; t.dims[2] = d2; t.dims[3] = d3;
        uint16_t id = (uint16_t)g_tensors.size();
        g_tensors.push_back(t);
        return id;
    };

    auto make_const_tensor = [&](Key ptr, uint32_t expected_elms) -> uint16_t {
        const Constant *rc = resolve_const(ptr);
        std::vector<float> fv;
        if (!const_to_f32_vec(rc, fv)) return 0xFFFFu;
        if (expected_elms > 0u && fv.size() == 1u && expected_elms > 1u) {
            fv.assign(expected_elms, fv[0]);
        }
        std::vector<uint16_t> f16(fv.size());
        narrow(fv.data(), f16.data(), fv.size());
        uint32_t d0 = 1, d1 = 1, d2 = 1, d3 = (uint32_t)f16.size();
        if (rc->shape.size() == 4u) {
            d0 = (uint32_t)rc->shape[0]; d1 = (uint32_t)rc->shape[1];
            d2 = (uint32_t)rc->shape[2]; d3 = (uint32_t)rc->shape[3];
        }
        return add_wt(f16.data(), (uint32_t)(f16.size() * 2u), X1E_NPU_DTYPE_FP16, d0, d1, d2, d3);
    };

    auto check_act_op = [&](size_t idx) -> uint16_t {
        const auto & op = rec.ops[idx];
        if (op.kind == Op::Unary) return (uint16_t)op.mode;
        if (op.kind == Op::ReLU) return X1E_NPU_ACT_RELU;
        if (op.kind == Op::Tanh) return X1E_NPU_ACT_TANH;
        if (op.kind == Op::Clamp && op.in_tensors.size() >= 3u) {
            const Constant *cmin = resolve_const(op.in_tensors[1]);
            const Constant *cmax = resolve_const(op.in_tensors[2]);
            if (cmin && cmax && cmin->is_scalar && cmax->is_scalar &&
                cmin->scalar_val == 0.0 && cmax->scalar_val == 6.0) {
                return X1E_NPU_ACT_RELU6;
            }
        }
        return X1E_NPU_ACT_NONE;
    };

    auto try_fuse_post_act = [&](Key cur_t, uint16_t & out_act) -> Key {
        out_act = X1E_NPU_ACT_NONE;
        if (result_slot_idx.count(cur_t)) return cur_t;
        if (cons_cnt[cur_t] != 1u) return cur_t;
        const auto & cl = cons_list[cur_t];
        if (cl.empty()) return cur_t;
        uint16_t act = check_act_op(cl[0]);
        if (act == X1E_NPU_ACT_RELU || act == X1E_NPU_ACT_RELU6 || act == X1E_NPU_ACT_TANH) {
            consumed_ops.insert(cl[0]);
            out_act = act;
            return rec.ops[cl[0]].out_tensor;
        }
        return cur_t;
    };

    auto ensure_flat = [&](const TensorMeta & tm) -> TensorMeta {
        if (!tm.is_nchw) return tm;
        const uint32_t N = tm.dims[0], C = tm.dims[1], H = tm.dims[2], W = tm.dims[3];
        uint16_t out_tid = add_interm(N * C * H * W * 2u, N, H, W, C);
        x1e_npu_graph_op_t top{};
        top.opcode = X1E_NPU_GOP_TRANSPOSE;
        top.n_inputs = 1u;
        top.in[0] = tm.tid;
        top.out = out_tid;
        top.p[0] = N; top.p[1] = C; top.p[2] = H; top.p[3] = W;
        top.p[4] = 0u; top.p[5] = 2u; top.p[6] = 3u; top.p[7] = 1u; // NCHW -> NHWC
        g_ops.push_back(top);
        TensorMeta r{};
        r.tid = out_tid;
        r.dims[0] = N; r.dims[1] = H; r.dims[2] = W; r.dims[3] = C;
        r.raw_dims[0] = N; r.raw_dims[1] = H; r.raw_dims[2] = W; r.raw_dims[3] = C;
        r.rank = 4u;
        r.is_nchw = false;
        return r;
    };

    auto ensure_nchw = [&](const TensorMeta & tm) -> TensorMeta {
        if (tm.is_nchw || tm.rank != 4u) return tm;
        const uint32_t N = tm.dims[0], H = tm.dims[1], W = tm.dims[2], C = tm.dims[3];
        if ((H == 1u && W == 1u) || C == 1u) {
            TensorMeta r = tm;
            r.dims[0] = N; r.dims[1] = C; r.dims[2] = H; r.dims[3] = W;
            r.is_nchw = true;
            return r;
        }
        uint16_t out_tid = add_interm(N * C * H * W * 2u, N, C, H, W);
        x1e_npu_graph_op_t top{};
        top.opcode = X1E_NPU_GOP_TRANSPOSE;
        top.n_inputs = 1u;
        top.in[0] = tm.tid;
        top.out = out_tid;
        top.p[0] = N; top.p[1] = H; top.p[2] = W; top.p[3] = C;
        top.p[4] = 0u; top.p[5] = 3u; top.p[6] = 1u; top.p[7] = 2u; // NHWC -> NCHW
        g_ops.push_back(top);
        TensorMeta r = tm;
        r.tid = out_tid;
        r.dims[0] = N; r.dims[1] = C; r.dims[2] = H; r.dims[3] = W;
        r.is_nchw = true;
        return r;
    };

    // Main compilation loop
    for (size_t oi = 0; oi < rec.ops.size(); ++oi) {
        if (consumed_ops.count(oi)) continue;
        const auto & op = rec.ops[oi];
        if (op.kind == Op::ConstData || op.kind == Op::ConstScalar) continue;

        if (op.kind == Op::Placeholder) {
            auto fit = feed_slot_idx.find(op.out_tensor);
            if (fit == feed_slot_idx.end()) return false;
            const auto & slot = plan.inputs[fit->second];
            const uint32_t ext_idx = 3u + fit->second;
            TensorMeta tm{};
            uint32_t dims[4] = {1,1,1,1};
            std::copy(slot.shape.begin(),slot.shape.end(),dims);
            if (slot.is_nchw_conv) {
                const uint32_t N = dims[0], H = dims[1], W = dims[2], C = dims[3];
                tm.tid = add_ext_io(ext_idx, (uint32_t)(slot.elements() * 2u), N, C, H, W);
                tm.dims[0] = N; tm.dims[1] = C; tm.dims[2] = H; tm.dims[3] = W;
                tm.raw_dims[0] = N; tm.raw_dims[1] = H; tm.raw_dims[2] = W; tm.raw_dims[3] = C;
                tm.rank = 4u;
                tm.is_nchw = true;
            } else {
                tm.tid = add_ext_io(ext_idx, (uint32_t)(slot.elements() * 2u), dims[0], dims[1], dims[2], dims[3]);
                for (int k = 0; k < 4; ++k) { tm.dims[k] = dims[k]; tm.raw_dims[k] = dims[k]; }
                tm.rank = (uint32_t)op.out_shape.size();
                tm.is_nchw = false;
            }
            if (slot.type == i32) {
                g_tensors[tm.tid].dtype = X1E_NPU_DTYPE_INT32;
                g_tensors[tm.tid].byte_size = slot.bytes();
            }
            tmap[op.out_tensor] = tm;
            continue;
        }

        if (op.kind == Op::Conv2D || op.kind == Op::DWConv2D) {
            if (!op.sy || !op.sx || op.padStyle > 2u || op.in_tensors.size() < 2u || op.dx < 1u || op.dy < 1u || op.dx > 8u || op.dy > 8u ||
                op.dataLayout != 1u || op.weightsLayout != 3u) {
                plan.reason = "conv bad params"; return false;
            }
            auto it_in = tmap.find(op.in_tensors[0]);
            if (it_in == tmap.end() || it_in->second.rank != 4u) {
                plan.reason = "conv bad input"; return false;
            }
            TensorMeta tin = ensure_nchw(it_in->second);
            const uint32_t Nb = tin.dims[0], Ci = tin.dims[1], Hi = tin.dims[2], Wi = tin.dims[3];
            if (op.out_shape.size() != 4u || op.out_shape[0] != 1) { plan.reason = "conv bad out_shape"; return false; }
            // Deferred bottom/right zero pad from a preceding Pad op (see TensorMeta::vpad_*)
            const bool vpad = (tin.vpad_b | tin.vpad_r) != 0u;
            const uint32_t Ho = (uint32_t)op.out_shape[1], Wo = (uint32_t)op.out_shape[2], Co = (uint32_t)op.out_shape[3];

            const Constant *wrc = resolve_const(op.in_tensors[1]);
            std::vector<float> w_raw;
            if (!const_to_f32_vec(wrc, w_raw)) { plan.reason = "conv non-const weight"; return false; }

            uint32_t KH_raw = 0, KW_raw = 0, ci_g = 0;
            if (op.kind == Op::Conv2D) {
                if (wrc->shape.size() != 4u || wrc->shape[3] != (int64_t)Co) { plan.reason = "conv2d wt shape mismatch"; return false; }
                KH_raw = (uint32_t)wrc->shape[0]; KW_raw = (uint32_t)wrc->shape[1]; ci_g = (uint32_t)wrc->shape[2];
                if (op.groups == 0u || Ci != ci_g * op.groups) { plan.reason = "conv2d groups mismatch"; return false; }
            } else {
                // DWConv2D: shape may be [KH,KW,C,1] or reshaped [1,KH,KW,C]
                if (wrc->shape.size() == 4u && wrc->shape[3] == 1) {
                    KH_raw = (uint32_t)wrc->shape[0]; KW_raw = (uint32_t)wrc->shape[1]; ci_g = (uint32_t)wrc->shape[2];
                } else if (wrc->shape.size() == 4u && wrc->shape[0] == 1) {
                    KH_raw = (uint32_t)wrc->shape[1]; KW_raw = (uint32_t)wrc->shape[2]; ci_g = (uint32_t)wrc->shape[3];
                } else {
                    { plan.reason = "dwconv wt shape unsupported"; return false; }
                }
                if (ci_g != Ci || Co != Ci) { plan.reason = "dwconv ch mismatch"; return false; }
            }

            // Dilated kernel zero-fill expansion (effective kernel size before padding calculation)
            const uint32_t KH = (op.dy > 1u) ? ((KH_raw - 1u) * op.dy + 1u) : KH_raw;
            const uint32_t KW = (op.dx > 1u) ? ((KW_raw - 1u) * op.dx + 1u) : KW_raw;

            if (uint64_t(KH)*KW*Ci*(op.kind == Op::DWConv2D ? 1 : Co/op.groups) > maxBytes/4)
                return false;
            // Compute padding
            uint32_t pL = op.pL, pR = op.pR, pT = op.pT, pB = op.pB;
            if (op.padStyle == 1u) { // TF_VALID
                pL = pR = pT = pB = 0u;
            } else if (op.padStyle == 2u) { // TF_SAME
                const int32_t need_h = std::max<int32_t>(0, (int32_t)(Ho - 1u) * (int32_t)op.sy + (int32_t)KH - (int32_t)Hi);
                const int32_t need_w = std::max<int32_t>(0, (int32_t)(Wo - 1u) * (int32_t)op.sx + (int32_t)KW - (int32_t)Wi);
                pT = (uint32_t)(need_h / 2); pB = (uint32_t)need_h - pT;
                pL = (uint32_t)(need_w / 2); pR = (uint32_t)need_w - pL;
            }

            uint16_t src_tid = tin.tid;
            uint32_t cur_Hi = Hi, cur_Wi = Wi;
            uint32_t ph = pT, pw = pL;
            bool vpad_folded = false;
            if (vpad) {
                const uint32_t uHi = Hi - tin.vpad_b, uWi = Wi - tin.vpad_r;
                const uint32_t Ho_c = (uint32_t)op.out_shape[1], Wo_c = (uint32_t)op.out_shape[2];
                if (op.kind == Op::DWConv2D && KH == 3u && KW == 3u && op.sx == 2u && op.sy == 2u &&
                    pT == 0u && pB == 0u && pL == 0u && pR == 0u && op.dx == 1u && op.dy == 1u &&
                    (Ho_c - 1u) * 2u + 3u <= Hi && (Wo_c - 1u) * 2u + 3u <= Wi && 2u * Wo_c <= uWi + 1u) {
                    cur_Hi = uHi; cur_Wi = uWi;   // taps past uHi/uWi read as zero == the elided pad
                    vpad_folded = true;
                } else {
                    // Materialize the deferred pad exactly as the Pad lowering would have
                    uint16_t ptid = add_interm(Nb * Ci * Hi * Wi * 2u, Nb, Ci, Hi, Wi);
                    x1e_npu_graph_op_t pop{};
                    pop.opcode = X1E_NPU_GOP_PAD;
                    pop.n_inputs = 1u;
                    pop.in[0] = src_tid; pop.out = ptid;
                    pop.p[0] = X1E_NPU_PAD_CONST; pop.p[1] = 0u;
                    pop.p[2] = Nb; pop.p[3] = Ci; pop.p[4] = uHi; pop.p[5] = uWi;
                    pop.p[6] = 0u; pop.p[7] = 0u; pop.p[8] = 0u; pop.p[9] = 0u;
                    g_ops.push_back(pop);
                    src_tid = ptid;
                }
            }
            if (pT != pB || pL != pR) {
                const uint32_t pHi = Hi + pT + pB, pWi = Wi + pL + pR;
                uint16_t ptid = add_interm(Nb * Ci * pHi * pWi * 2u, Nb, Ci, pHi, pWi);
                x1e_npu_graph_op_t pop{};
                pop.opcode = X1E_NPU_GOP_PAD;
                pop.n_inputs = 1u;
                pop.in[0] = src_tid;
                pop.out = ptid;
                pop.p[0] = X1E_NPU_PAD_CONST;
                pop.p[1] = 0u; // 0.0f
                pop.p[2] = Nb; pop.p[3] = Ci; pop.p[4] = Hi; pop.p[5] = Wi;
                pop.p[6] = 0u; pop.p[7] = 0u; pop.p[8] = pT; pop.p[9] = pL;
                g_ops.push_back(pop);
                src_tid = ptid;
                cur_Hi = pHi; cur_Wi = pWi;
                ph = 0u; pw = 0u;
            }

            // Fuse single-consumer Bias Add
            Key cur_t = op.out_tensor;
            uint16_t bias_tid = 0xFFFFu;
            if (!result_slot_idx.count(cur_t) && cons_cnt[cur_t] == 1u) {
                size_t bi = cons_list[cur_t][0];
                const auto & bop = rec.ops[bi];
                if (bop.kind == Op::Add && bop.in_tensors.size() == 2u) {
                    Key other = (bop.in_tensors[0] == cur_t) ? bop.in_tensors[1] : bop.in_tensors[0];
                    const Constant *brc = resolve_const(other);
                    std::vector<float> bv;
                    if (brc && bop.out_shape == op.out_shape && channelOnly(other,op.out_shape) &&
                        const_to_f32_vec(brc, bv) && bv.size() == Co) {
                        std::vector<uint16_t> bf16(Co);
                        for (uint32_t c = 0; c < Co; ++c) bf16[c] = f32_to_f16_bits(bv[c]);
                        bias_tid = add_wt(bf16.data(), Co * 2u, X1E_NPU_DTYPE_FP16, 1u, 1u, 1u, Co);
                        consumed_ops.insert(bi);
                        cur_t = bop.out_tensor;
                    }
                }
            }
            // Fuse single-consumer ReLU / ReLU6 / Tanh
            uint16_t act = X1E_NPU_ACT_NONE;
            cur_t = try_fuse_post_act(cur_t, act);

            uint16_t out_tid = add_interm(Nb * Co * Ho * Wo * 2u, Nb, Co, Ho, Wo);
            if (op.kind == Op::DWConv2D) {
                // Convert HWIO [KH_raw,KW_raw,C,1] -> OIHW [C,KH,KW] (with zero-filled dilation if dx/dy > 1)
                std::vector<uint16_t> dw16((size_t)Ci * KH * KW, 0u);
                for (uint32_t kh = 0u; kh < KH_raw; ++kh) {
                    for (uint32_t kw = 0u; kw < KW_raw; ++kw) {
                        const uint32_t ekh = kh * op.dy, ekw = kw * op.dx;
                        for (uint32_t c = 0u; c < Ci; ++c) {
                            dw16[((size_t)c * KH + ekh) * KW + ekw] = f32_to_f16_bits(w_raw[(kh * KW_raw + kw) * Ci + c]);
                        }
                    }
                }
                uint16_t w_tid = add_wt(dw16.data(), (uint32_t)(dw16.size() * 2u), X1E_NPU_DTYPE_FP16, Ci, 1u, KH, KW);
                x1e_npu_graph_op_t gop{};
                if (vpad_folded) gop.flags |= X1E_NPU_CONV_FLAG_EXPLICIT_HW;
                if (vpad_folded || (KH == 3u && KW == 3u && op.sx == op.sy && ph == pw)) {
                    gop.opcode = X1E_NPU_GOP_DWCONV3_F16;
                    gop.act = act;
                    gop.n_inputs = (bias_tid != 0xFFFFu) ? 3u : 2u;
                    gop.in[0] = src_tid; gop.in[1] = w_tid; gop.in[2] = bias_tid;
                    gop.out = out_tid;
                    gop.p[0] = Ci; gop.p[1] = cur_Hi; gop.p[2] = cur_Wi;
                    gop.p[3] = op.sx; gop.p[4] = ph;
                    gop.p[5] = Ho; gop.p[6] = Wo; gop.p[7] = Nb;
                } else {
                    gop.opcode = X1E_NPU_GOP_CONV2D_F16;
                    gop.flags = 0u;
                    gop.act = act;
                    gop.n_inputs = (bias_tid != 0xFFFFu) ? 3u : 2u;
                    gop.in[0] = src_tid; gop.in[1] = w_tid; gop.in[2] = bias_tid;
                    gop.out = out_tid;
                    gop.p[0] = Nb; gop.p[1] = Ci; gop.p[2] = cur_Hi; gop.p[3] = cur_Wi;
                    gop.p[4] = Co; gop.p[5] = KH; gop.p[6] = KW;
                    gop.p[7] = op.sy; gop.p[8] = op.sx; gop.p[9] = ph; gop.p[10] = pw; gop.p[11] = Ci;
                }
                g_ops.push_back(gop);
            } else {
                // Convert HWIO [KH_raw,KW_raw,ci_g,Co] -> OIHW [Co,ci_g,KH,KW] (with zero-filled dilation)
                std::vector<float> w_oihw((size_t)Co * ci_g * KH * KW, 0.0f);
                for (uint32_t co = 0u; co < Co; ++co) {
                    for (uint32_t ic = 0u; ic < ci_g; ++ic) {
                        for (uint32_t kh = 0u; kh < KH_raw; ++kh) {
                            for (uint32_t kw = 0u; kw < KW_raw; ++kw) {
                                const uint32_t ekh = kh * op.dy, ekw = kw * op.dx;
                                w_oihw[(((size_t)co * ci_g + ic) * KH + ekh) * KW + ekw] =
                                    w_raw[(((size_t)kh * KW_raw + kw) * ci_g + ic) * Co + co];
                            }
                        }
                    }
                }
                uint16_t cflags = 0u;
                uint16_t w_tid = 0xFFFFu;
                std::vector<uint16_t> packed;
                if (try_a_prepack_ig3_conv(Nb, Ci, cur_Hi, cur_Wi, Co, KH, KW, op.sy, op.sx, ph, pw, Ho, Wo, op.groups, w_oihw, packed)) {
                    cflags |= (uint16_t)(X1E_NPU_CONV_FLAG_A_PREPACKED | X1E_NPU_CONV_FLAG_IG3);
                    w_tid = add_wt(packed.data(), (uint32_t)(packed.size() * 2u), X1E_NPU_DTYPE_FP16, Co, ci_g, KH, KW);
                } else if (try_a_prepack_nchw_conv(Nb, Ci, cur_Hi, cur_Wi, Co, KH, KW, op.sy, op.sx, ph, pw, Ho, Wo, op.groups, w_oihw, packed)) {
                    cflags |= (uint16_t)X1E_NPU_CONV_FLAG_A_PREPACKED;
                    w_tid = add_wt(packed.data(), (uint32_t)(packed.size() * 2u), X1E_NPU_DTYPE_FP16, Co, ci_g, KH, KW);
                } else {
                    std::vector<uint16_t> w16(w_oihw.size());
                    narrow(w_oihw.data(), w16.data(), w_oihw.size());
                    w_tid = add_wt(w16.data(), (uint32_t)(w16.size() * 2u), X1E_NPU_DTYPE_FP16, Co, ci_g, KH, KW);
                }
                x1e_npu_graph_op_t gop{};
                gop.opcode = X1E_NPU_GOP_CONV2D_F16;
                gop.flags = cflags;
                gop.act = act;
                gop.n_inputs = (bias_tid != 0xFFFFu) ? 3u : 2u;
                gop.in[0] = src_tid; gop.in[1] = w_tid; gop.in[2] = bias_tid;
                gop.out = out_tid;
                gop.p[0] = Nb; gop.p[1] = Ci; gop.p[2] = cur_Hi; gop.p[3] = cur_Wi;
                gop.p[4] = Co; gop.p[5] = KH; gop.p[6] = KW;
                gop.p[7] = op.sy; gop.p[8] = op.sx; gop.p[9] = ph; gop.p[10] = pw; gop.p[11] = op.groups;
                g_ops.push_back(gop);
            }

            TensorMeta tm{};
            tm.tid = out_tid;
            tm.dims[0] = Nb; tm.dims[1] = Co; tm.dims[2] = Ho; tm.dims[3] = Wo;
            tm.raw_dims[0] = Nb; tm.raw_dims[1] = Ho; tm.raw_dims[2] = Wo; tm.raw_dims[3] = Co;
            tm.rank = 4u;
            tm.is_nchw = true;
            tmap[cur_t] = tm;
            continue;
        }

        if (op.kind == Op::Add || op.kind == Op::Sub ||
            op.kind == Op::Mul || op.kind == Op::Div || op.kind == Op::Min || op.kind == Op::Max) {
            if (op.in_tensors.size() != 2u) { plan.reason = "bin2 bad inputs"; return false; }
            auto ita = tmap.find(op.in_tensors[0]);
            auto itb = tmap.find(op.in_tensors[1]);
            bool a_is_t = (ita != tmap.end());
            bool b_is_t = (itb != tmap.end());
            if (!a_is_t && !b_is_t) { plan.reason = "bin2 neither input in tmap"; return false; }

            uint32_t bop = X1E_NPU_BIN_ADD;
            if (op.kind == Op::Sub) bop = X1E_NPU_BIN_SUB;
            else if (op.kind == Op::Mul) bop = X1E_NPU_BIN_MUL;
            else if (op.kind == Op::Div) bop = X1E_NPU_BIN_DIV;
            else if (op.kind == Op::Min) bop = X1E_NPU_BIN_MIN;
            else if (op.kind == Op::Max) bop = X1E_NPU_BIN_MAX;

            Key cur_t = op.out_tensor;
            uint16_t act = X1E_NPU_ACT_NONE;
            cur_t = try_fuse_post_act(cur_t, act);

            TensorMeta out_tm{};
            uint16_t tid_a = 0xFFFFu, tid_b = 0xFFFFu;
            uint32_t bmode = 0u, p2 = 0u, p3 = 0u;
            if (a_is_t && b_is_t) {
                TensorMeta ta = ita->second, tb = itb->second;
                if (ta.is_nchw != tb.is_nchw) { ta = ensure_flat(ta); tb = ensure_flat(tb); }
                tid_a = ta.tid; tid_b = tb.tid;
                out_tm = ta;
                if (shapeOfKey(op.in_tensors[0]) == op.out_shape && shapeOfKey(op.in_tensors[1]) == op.out_shape) {
                    bmode = 0u;
                } else if (ta.is_nchw && shapeOfKey(op.in_tensors[0]) == op.out_shape &&
                           channelOnly(op.in_tensors[1],op.out_shape)) {
                    bmode = 2u; p2 = ta.dims[1]; p3 = ta.dims[2] * ta.dims[3];
                } else {
                    bmode = 4u;
                }
            } else if (a_is_t) {
                const TensorMeta & ta = ita->second;
                tid_a = ta.tid;
                const Constant *rc = resolve_const(op.in_tensors[1]);
                std::vector<float> fv;
                if (!const_to_f32_vec(rc, fv)) { plan.reason = "bin2 non-const rhs"; return false; }
                out_tm = ta;
                bool sameShape = shapeOfKey(op.in_tensors[0]) == op.out_shape;
                bool byChannel = sameShape && channelOnly(op.in_tensors[1],op.out_shape);
                if (sameShape && fv.size() == 1u) {
                    tid_b = make_const_tensor(op.in_tensors[1], 1u);
                    bmode = 1u;
                } else if (byChannel && ta.is_nchw && fv.size() == ta.dims[1]) {
                    tid_b = make_const_tensor(op.in_tensors[1], 0u);
                    bmode = 2u; p2 = ta.dims[1]; p3 = ta.dims[2] * ta.dims[3];
                } else if (byChannel && !ta.is_nchw && fv.size() == ta.dims[3]) {
                    tid_b = make_const_tensor(op.in_tensors[1], 0u);
                    bmode = 3u; p2 = ta.dims[3];
                } else {
                    tid_b = make_const_tensor(op.in_tensors[1], 0u);
                    bmode = 4u;
                }
            } else {
                // left is const, right is tensor (e.g. 1.0 - x)
                const TensorMeta & tb = itb->second;
                tid_a = make_const_tensor(op.in_tensors[0], 0u);
                if (tid_a == 0xFFFFu) { plan.reason = "bin2 bad lhs const"; return false; }
                tid_b = tb.tid;
                out_tm = tb;
                bmode = 4u;
            }
            if (tid_a == 0xFFFFu || tid_b == 0xFFFFu) { plan.reason = "bin2 invalid tid"; return false; }
            if (bmode == 4u) {
                // Broadcast in logical order, not NCHW. Both sides must use
                // the output rank, right aligned within that rank.
                for (unsigned i = 0; i != 2; ++i) {
                    auto &tid = i ? tid_b : tid_a;
                    auto it = tmap.find(op.in_tensors[i]);
                    if (it != tmap.end()) tid = ensure_flat(it->second).tid;
                    auto &shape = rec.ops[prod_idx.at(op.in_tensors[i])].out_shape;
                    if (shape.size() > op.out_shape.size() || !count(shape)) return false;
                    uint32_t dims[4] = {1,1,1,1};
                    std::copy(shape.begin(),shape.end(),dims+op.out_shape.size()-shape.size());
                    if (memcmp(dims,g_tensors[tid].dims,sizeof dims)) {
                        auto copy = add_interm(uint32_t(count(shape)*2),dims[0],dims[1],dims[2],dims[3]);
                        x1e_npu_graph_op_t reshape{};
                        reshape.opcode = X1E_NPU_GOP_RESHAPE_CPY;
                        reshape.n_inputs = 1; reshape.in[0] = tid; reshape.out = copy;
                        g_ops.push_back(reshape); tid = copy;
                    }
                }
                out_tm = TensorMeta{};
                out_tm.rank = uint32_t(op.out_shape.size());
                std::copy(op.out_shape.begin(),op.out_shape.end(),out_tm.dims);
                std::copy(op.out_shape.begin(),op.out_shape.end(),out_tm.raw_dims);
            }
            const uint32_t out_elms = out_tm.dims[0] * out_tm.dims[1] * out_tm.dims[2] * out_tm.dims[3];
            if (count(op.out_shape) != out_elms) return false;
            out_tm.tid = add_interm(out_elms * 2u, out_tm.dims[0], out_tm.dims[1], out_tm.dims[2], out_tm.dims[3]);

            x1e_npu_graph_op_t gop{};
            gop.opcode = X1E_NPU_GOP_BINARY_EW;
            gop.act = act;
            gop.n_inputs = 2u;
            gop.in[0] = tid_a; gop.in[1] = tid_b;
            gop.out = out_tm.tid;
            gop.p[0] = bop; gop.p[1] = bmode; gop.p[2] = p2; gop.p[3] = p3;
            g_ops.push_back(gop);
            tmap[cur_t] = out_tm;
            continue;
        }

        if (op.kind == Op::Unary || op.kind == Op::ReLU || op.kind == Op::Tanh || op.kind == Op::Clamp) {
            if (op.in_tensors.empty()) { plan.reason = "unary empty inputs"; return false; }
            auto it = tmap.find(op.in_tensors[0]);
            if (it == tmap.end()) { plan.reason = "unary missing input"; return false; }
            uint16_t uact = check_act_op(oi);
            if (uact == X1E_NPU_ACT_NONE) { plan.reason = "unary unsupported act"; return false; }
            TensorMeta out_tm = it->second;
            const uint32_t elms = out_tm.dims[0] * out_tm.dims[1] * out_tm.dims[2] * out_tm.dims[3];
            out_tm.tid = add_interm(elms * 2u, out_tm.dims[0], out_tm.dims[1], out_tm.dims[2], out_tm.dims[3]);
            x1e_npu_graph_op_t gop{};
            gop.opcode = X1E_NPU_GOP_UNARY_ACT;
            gop.act = uact;
            gop.n_inputs = 1u;
            gop.in[0] = it->second.tid;
            gop.out = out_tm.tid;
            gop.p[0] = uact;
            g_ops.push_back(gop);
            tmap[op.out_tensor] = out_tm;
            continue;
        }

        if (op.kind == Op::Pad) {
            if (op.in_tensors.empty()) { plan.reason = "pad empty inputs"; return false; }
            auto it = tmap.find(op.in_tensors[0]);
            if (it == tmap.end() || it->second.rank != 4u) { plan.reason = "pad bad input"; return false; }
            TensorMeta tin = ensure_nchw(it->second);
            if (op.leftPad[0] != 0 || op.leftPad[3] != 0 || op.rightPad[0] != 0 || op.rightPad[3] != 0) { plan.reason = "pad non-spatial"; return false; }
            const uint32_t pT = (uint32_t)op.leftPad[1], pB = (uint32_t)op.rightPad[1];
            const uint32_t pL = (uint32_t)op.leftPad[2], pR = (uint32_t)op.rightPad[2];
            const uint32_t Nb = tin.dims[0], C = tin.dims[1], Hi = tin.dims[2], Wi = tin.dims[3];
            const uint32_t Ho = Hi + pT + pB, Wo = Wi + pL + pR;
            const bool zero_const = (op.padMode != 1 && op.padMode != 3 && op.padConstVal == 0.0);
            if (zero_const && pT == 0u && pL == 0u && pB <= 1u && pR <= 1u && (pB | pR) &&
                tin.vpad_b == 0u && tin.vpad_r == 0u &&
                !result_slot_idx.count(op.out_tensor) && cons_cnt[op.out_tensor] == 1u &&
                rec.ops[cons_list[op.out_tensor][0]].kind == Op::DWConv2D) {
                TensorMeta out_tm = tin;  // keep unpadded tid; defer to the DWConv consumer
                out_tm.dims[2] = Ho; out_tm.dims[3] = Wo;
                out_tm.raw_dims[1] = Ho; out_tm.raw_dims[2] = Wo;
                out_tm.vpad_b = pB; out_tm.vpad_r = pR;
                tmap[op.out_tensor] = out_tm;
                continue;
            }
            uint16_t out_tid = add_interm(Nb * C * Ho * Wo * 2u, Nb, C, Ho, Wo);
            float cval = (float)op.padConstVal;
            uint32_t cbits = 0u; memcpy(&cbits, &cval, 4u);
            x1e_npu_graph_op_t gop{};
            gop.opcode = X1E_NPU_GOP_PAD;
            gop.n_inputs = 1u;
            gop.in[0] = tin.tid; gop.out = out_tid;
            gop.p[0] = (op.padMode == 1) ? X1E_NPU_PAD_REFLECT : ((op.padMode == 3) ? X1E_NPU_PAD_REPLICATE : X1E_NPU_PAD_CONST);
            gop.p[1] = cbits;
            gop.p[2] = Nb; gop.p[3] = C; gop.p[4] = Hi; gop.p[5] = Wi;
            gop.p[6] = 0u; gop.p[7] = 0u; gop.p[8] = pT; gop.p[9] = pL;
            g_ops.push_back(gop);
            TensorMeta out_tm = tin;
            out_tm.tid = out_tid; out_tm.dims[2] = Ho; out_tm.dims[3] = Wo;
            out_tm.raw_dims[1] = Ho; out_tm.raw_dims[2] = Wo;
            tmap[op.out_tensor] = out_tm;
            continue;
        }

        if (op.kind == Op::Concat) {
            if (op.in_tensors.empty() || op.in_tensors.size() > 2048 || op.out_shape.size() > 4u) { plan.reason = "concat bad params"; return false; }
            std::vector<TensorMeta> ins;
            bool all_nchw = true;
            for (Key it_p : op.in_tensors) {
                auto it = tmap.find(it_p);
                if (it == tmap.end()) { plan.reason = "concat missing input"; return false; }
                if (!it->second.is_nchw) all_nchw = false;
                ins.push_back(it->second);
            }
            const int64_t rnk = (int64_t)op.out_shape.size();
            const int64_t norm_ax = (op.axis < 0) ? (rnk + op.axis) : op.axis;
            if (norm_ax < 0 || norm_ax >= rnk) return false;
            uint32_t outer = 1u, inner = 1u, nchw_ax = (uint32_t)norm_ax;
            TensorMeta out_tm{};
            out_tm.rank = (uint32_t)rnk;
            for (int i = 0; i < 4; ++i) out_tm.raw_dims[i] = (i < rnk) ? (uint32_t)op.out_shape[i] : 1u;
            if (all_nchw && rnk == 4 && norm_ax == 3) {
                out_tm.is_nchw = true;
                out_tm.dims[0] = (uint32_t)op.out_shape[0];
                out_tm.dims[1] = (uint32_t)op.out_shape[3];
                out_tm.dims[2] = (uint32_t)op.out_shape[1];
                out_tm.dims[3] = (uint32_t)op.out_shape[2];
                outer = out_tm.dims[0];
                inner = out_tm.dims[2] * out_tm.dims[3];
                nchw_ax = 1u;
            } else {
                for (auto & tm : ins) tm = ensure_flat(tm);
                out_tm.is_nchw = false;
                for (int i = 0; i < 4; ++i) out_tm.dims[i] = out_tm.raw_dims[i];
                for (int64_t i = 0; i < norm_ax; ++i) outer *= (uint32_t)op.out_shape[i];
                for (int64_t i = norm_ax + 1; i < rnk; ++i) inner *= (uint32_t)op.out_shape[i];
            }
            // Chain <= 4-way concats if needed
            uint16_t cur_tid = ins[0].tid;
            uint32_t cur_c = (ins[0].dims[0] * ins[0].dims[1] * ins[0].dims[2] * ins[0].dims[3]) / (outer * inner);
            size_t pos = 1u;
            if (ins.size() <= 4u) {
                uint32_t tot_elms = out_tm.dims[0] * out_tm.dims[1] * out_tm.dims[2] * out_tm.dims[3];
                out_tm.tid = add_interm(tot_elms * 2u, out_tm.dims[0], out_tm.dims[1], out_tm.dims[2], out_tm.dims[3]);
                x1e_npu_graph_op_t gop{};
                gop.opcode = X1E_NPU_GOP_CONCAT;
                gop.n_inputs = (uint16_t)ins.size();
                for (size_t k = 0; k < ins.size(); ++k) gop.in[k] = ins[k].tid;
                gop.out = out_tm.tid;
                gop.p[0] = nchw_ax; gop.p[1] = outer; gop.p[2] = inner;
                g_ops.push_back(gop);
            } else {
                // First batch of 4
                uint32_t c_acc = cur_c;
                for (size_t k = 1u; k < 4u; ++k) c_acc += (ins[k].dims[0] * ins[k].dims[1] * ins[k].dims[2] * ins[k].dims[3]) / (outer * inner);
                uint16_t tmp_tid = add_interm(outer * c_acc * inner * 2u, outer, c_acc, 1u, inner);
                x1e_npu_graph_op_t gop{};
                gop.opcode = X1E_NPU_GOP_CONCAT; gop.n_inputs = 4u;
                for (size_t k = 0; k < 4u; ++k) gop.in[k] = ins[k].tid;
                gop.out = tmp_tid; gop.p[0] = nchw_ax; gop.p[1] = outer; gop.p[2] = inner;
                g_ops.push_back(gop);
                pos = 4u;
                cur_tid = tmp_tid;
                while (pos < ins.size()) {
                    size_t take = std::min<size_t>(3u, ins.size() - pos);
                    bool last = (pos + take == ins.size());
                    for (size_t k = 0; k < take; ++k) c_acc += (ins[pos + k].dims[0] * ins[pos + k].dims[1] * ins[pos + k].dims[2] * ins[pos + k].dims[3]) / (outer * inner);
                    uint16_t nxt_tid = last ? add_interm(out_tm.dims[0] * out_tm.dims[1] * out_tm.dims[2] * out_tm.dims[3] * 2u,
                                                         out_tm.dims[0], out_tm.dims[1], out_tm.dims[2], out_tm.dims[3])
                                            : add_interm(outer * c_acc * inner * 2u, outer, c_acc, 1u, inner);
                    x1e_npu_graph_op_t gop2{};
                    gop2.opcode = X1E_NPU_GOP_CONCAT; gop2.n_inputs = (uint16_t)(1u + take);
                    gop2.in[0] = cur_tid;
                    for (size_t k = 0; k < take; ++k) gop2.in[1u + k] = ins[pos + k].tid;
                    gop2.out = nxt_tid; gop2.p[0] = nchw_ax; gop2.p[1] = outer; gop2.p[2] = inner;
                    g_ops.push_back(gop2);
                    cur_tid = nxt_tid;
                    pos += take;
                }
                out_tm.tid = cur_tid;
            }
            tmap[op.out_tensor] = out_tm;
            continue;
        }

        if (op.kind == Op::DepthToSpace2D) {
            if (op.in_tensors.empty() || op.blockSize < 2u) { plan.reason = "d2s bad params"; return false; }
            auto it = tmap.find(op.in_tensors[0]);
            if (it == tmap.end() || it->second.rank != 4u) { plan.reason = "d2s bad input"; return false; }
            TensorMeta tin = ensure_nchw(it->second);
            const uint32_t B = op.blockSize;
            const uint32_t N = tin.dims[0], Ci = tin.dims[1], H = tin.dims[2], W = tin.dims[3];
            if (B > 65535 || N != 1u || (Ci % (B * B)) != 0u) return false;
            const uint32_t Co = Ci / (B * B);

            uint16_t cur_tid = tin.tid;
            if (!op.usePixelShuffle) {
                // DCR: [B, B, Co, H*W] -> [Co, B, B, H*W]
                uint16_t dcr_tid = add_interm(Ci * H * W * 2u, Co, B, B, H * W);
                x1e_npu_graph_op_t t0{};
                t0.opcode = X1E_NPU_GOP_TRANSPOSE; t0.n_inputs = 1u; t0.in[0] = cur_tid; t0.out = dcr_tid;
                t0.p[0] = B; t0.p[1] = B; t0.p[2] = Co; t0.p[3] = H * W;
                t0.p[4] = 2u; t0.p[5] = 0u; t0.p[6] = 1u; t0.p[7] = 3u;
                g_ops.push_back(t0);
                cur_tid = dcr_tid;
            }
            // CRD: [Co*B, B, H, W] -> [Co*B, H, W, B]
            uint16_t t1_tid = add_interm(Ci * H * W * 2u, Co * B, H, W, B);
            x1e_npu_graph_op_t t1{};
            t1.opcode = X1E_NPU_GOP_TRANSPOSE; t1.n_inputs = 1u; t1.in[0] = cur_tid; t1.out = t1_tid;
            t1.p[0] = Co * B; t1.p[1] = B; t1.p[2] = H; t1.p[3] = W;
            t1.p[4] = 0u; t1.p[5] = 2u; t1.p[6] = 3u; t1.p[7] = 1u;
            g_ops.push_back(t1);

            // [Co, B, H, W*B] -> [Co, H, B, W*B] == [1, Co, H*B, W*B]
            uint16_t out_tid = add_interm(Ci * H * W * 2u, 1u, Co, H * B, W * B);
            x1e_npu_graph_op_t t2{};
            t2.opcode = X1E_NPU_GOP_TRANSPOSE; t2.n_inputs = 1u; t2.in[0] = t1_tid; t2.out = out_tid;
            t2.p[0] = Co; t2.p[1] = B; t2.p[2] = H; t2.p[3] = W * B;
            t2.p[4] = 0u; t2.p[5] = 2u; t2.p[6] = 1u; t2.p[7] = 3u;
            g_ops.push_back(t2);

            TensorMeta out_tm{};
            out_tm.tid = out_tid;
            out_tm.dims[0] = 1u; out_tm.dims[1] = Co; out_tm.dims[2] = H * B; out_tm.dims[3] = W * B;
            out_tm.raw_dims[0] = 1u; out_tm.raw_dims[1] = H * B; out_tm.raw_dims[2] = W * B; out_tm.raw_dims[3] = Co;
            out_tm.rank = 4u; out_tm.is_nchw = true;
            tmap[op.out_tensor] = out_tm;
            continue;
        }

        if (op.kind == Op::Reshape) {
            if (op.in_tensors.empty() || op.out_shape.size() > 4u) { plan.reason = "reshape bad shape"; return false; }
            if (resolve_const(op.in_tensors[0]) != nullptr) {
                continue; // Constant reshape alias; resolved on-demand via resolve_const()
            }
            auto it = tmap.find(op.in_tensors[0]);
            if (it == tmap.end()) { plan.reason = "reshape missing input"; return false; }
            TensorMeta tm = ensure_flat(it->second);
            tm.rank = (uint32_t)op.out_shape.size();
            for (int i = 0; i < 4; ++i) {
                uint32_t d = (i < (int)op.out_shape.size()) ? (uint32_t)op.out_shape[i] : 1u;
                tm.dims[i] = d;
                tm.raw_dims[i] = d;
            }
            tm.is_nchw = false;
            tmap[op.out_tensor] = tm;
            continue;
        }

        if (op.kind == Op::AvgPool2D || op.kind == Op::MaxPool2D) {
            if (op.in_tensors.empty() || !op.kW || !op.kH || !op.sx || !op.sy || op.dataLayout != 1u || op.out_shape.size() != 4u) { plan.reason = "pool bad params"; return false; }
            auto it = tmap.find(op.in_tensors[0]);
            if (it == tmap.end() || it->second.rank != 4u) { plan.reason = "pool bad input"; return false; }
            TensorMeta tin = ensure_nchw(it->second);
            const uint32_t Nb = tin.dims[0], C = tin.dims[1], Hi = tin.dims[2], Wi = tin.dims[3];
            const uint32_t Ho = (uint32_t)op.out_shape[1], Wo = (uint32_t)op.out_shape[2];
            uint32_t ptype = (op.kind == Op::MaxPool2D) ? X1E_NPU_POOL_MAX : X1E_NPU_POOL_AVG;
            if (ptype == X1E_NPU_POOL_AVG && op.kH == Hi && op.kW == Wi && Ho == 1u && Wo == 1u) {
                ptype = X1E_NPU_POOL_GLOBAL_AVG;
            }
            uint32_t ph = op.pT, pw = op.pL;
            if (op.padStyle == 1u) { ph = pw = 0u; }
            else if (op.padStyle == 2u) {
                ph = (uint32_t)(std::max<int32_t>(0, (int32_t)(Ho - 1u) * (int32_t)op.sy + (int32_t)op.kH - (int32_t)Hi) / 2);
                pw = (uint32_t)(std::max<int32_t>(0, (int32_t)(Wo - 1u) * (int32_t)op.sx + (int32_t)op.kW - (int32_t)Wi) / 2);
            }
            uint16_t out_tid = add_interm(Nb * C * Ho * Wo * 2u, Nb, C, Ho, Wo);
            x1e_npu_graph_op_t gop{};
            gop.opcode = X1E_NPU_GOP_POOL;
            gop.n_inputs = 1u; gop.in[0] = tin.tid; gop.out = out_tid;
            gop.p[0] = ptype; gop.p[1] = Nb; gop.p[2] = C; gop.p[3] = Hi; gop.p[4] = Wi;
            gop.p[5] = op.kH; gop.p[6] = op.kW; gop.p[7] = op.sy; gop.p[8] = op.sx; gop.p[9] = ph; gop.p[10] = pw;
            g_ops.push_back(gop);
            TensorMeta out_tm = tin;
            out_tm.tid = out_tid; out_tm.dims[2] = Ho; out_tm.dims[3] = Wo;
            out_tm.raw_dims[1] = Ho; out_tm.raw_dims[2] = Wo;
            tmap[op.out_tensor] = out_tm;
            continue;
        }

        if (op.kind == Op::Resize) {
            if (op.in_tensors.empty() || op.dataLayout != 1u || op.out_shape.size() != 4u) { plan.reason = "resize bad params"; return false; }
            auto it = tmap.find(op.in_tensors[0]);
            if (it == tmap.end() || it->second.rank != 4u) { plan.reason = "resize bad input"; return false; }
            TensorMeta tin = ensure_nchw(it->second);
            const uint32_t Nb = tin.dims[0], C = tin.dims[1], Hi = tin.dims[2], Wi = tin.dims[3];
            const uint32_t Ho = (uint32_t)op.out_shape[1], Wo = (uint32_t)op.out_shape[2];
            if (op.resizeMode > 1 || (op.resizeMode == 1 && !op.centerResult && !op.alignCorners)) return false;
            // The wire nearest mode floors an unshifted coordinate. MPS
            // rounds nearest (ties up). Centered integer expansion is the
            // case where these pick the same source pixel at every index.
            if (op.resizeMode == 0 && (Hi != Ho || Wi != Wo) &&
                (!op.centerResult || op.alignCorners || Ho%Hi || Wo%Wi)) {
                plan.reason = "nearest-coordinates";
                return false;
            }
            uint16_t out_tid = add_interm(Nb * C * Ho * Wo * 2u, Nb, C, Ho, Wo);
            x1e_npu_graph_op_t gop{};
            gop.opcode = X1E_NPU_GOP_RESIZE;
            gop.n_inputs = 1u; gop.in[0] = tin.tid; gop.out = out_tid;
            gop.p[0] = (op.resizeMode == 0u) ? 1u : 0u; // 1=nearest, 0=bilinear
            gop.p[1] = Nb; gop.p[2] = C; gop.p[3] = Hi; gop.p[4] = Wi;
            gop.p[5] = Ho; gop.p[6] = Wo; gop.p[7] = op.alignCorners ? 1u : 0u;
            g_ops.push_back(gop);
            TensorMeta out_tm = tin;
            out_tm.tid = out_tid; out_tm.dims[2] = Ho; out_tm.dims[3] = Wo;
            out_tm.raw_dims[1] = Ho; out_tm.raw_dims[2] = Wo;
            tmap[op.out_tensor] = out_tm;
            continue;
        }

        if (op.kind == Op::SoftMax) {
            if (op.in_tensors.empty()) { plan.reason = "softmax empty inputs"; return false; }
            auto it = tmap.find(op.in_tensors[0]);
            if (it == tmap.end()) { plan.reason = "softmax missing input"; return false; }
            const TensorMeta & tin = it->second;
            const int64_t rnk = (int64_t)tin.rank;
            const int64_t norm_ax = (op.axis < 0) ? (rnk + op.axis) : op.axis;
            if (norm_ax < 0 || norm_ax >= rnk) return false;
            uint32_t D = 1u, outer = 1u, inner = 1u;
            if (tin.is_nchw && rnk == 4 && norm_ax == 3) {
                D = tin.dims[1]; outer = tin.dims[0]; inner = tin.dims[2] * tin.dims[3];
            } else if (!tin.is_nchw) {
                for (int64_t i = 0; i < norm_ax; ++i) outer *= tin.dims[i];
                D = tin.dims[norm_ax];
                for (int64_t i = norm_ax + 1; i < rnk; ++i) inner *= tin.dims[i];
            } else {
                { plan.reason = "softmax axis"; return false; }
            }
            uint16_t out_tid = add_interm(outer * D * inner * 2u, tin.dims[0], tin.dims[1], tin.dims[2], tin.dims[3]);
            x1e_npu_graph_op_t gop{};
            gop.opcode = X1E_NPU_GOP_SOFTMAX;
            gop.n_inputs = 1u; gop.in[0] = tin.tid; gop.out = out_tid;
            gop.p[0] = D; gop.p[1] = outer; gop.p[2] = inner;
            g_ops.push_back(gop);
            TensorMeta out_tm = tin;
            out_tm.tid = out_tid;
            tmap[op.out_tensor] = out_tm;
            continue;
        }

        if (op.kind == Op::MatMul || op.kind == Op::Reduce || op.kind == Op::Slice ||
            op.kind == Op::Transpose || op.kind == Op::Tile || op.kind == Op::Gather ||
            op.kind == Op::Compare || op.kind == Op::Select || op.kind == Op::BatchNorm) {
            x1e_npu_graph_op_t g{};
            TensorMeta out{};
            out.rank = uint32_t(op.out_shape.size());
            std::copy(op.out_shape.begin(), op.out_shape.end(), out.dims);
            std::copy(op.out_shape.begin(), op.out_shape.end(), out.raw_dims);
            const auto &shape = rec.ops[prod_idx.at(op.in_tensors[0])].out_shape;
            if (!count(shape)) return false;
            int axis = int(op.axis < 0 ? op.axis + int64_t(shape.size()) : op.axis);
            uint32_t inner = 1, outer = 1;
            if (op.kind == Op::Slice || op.kind == Op::Reduce || op.kind == Op::Gather) {
                if (axis < 0 || size_t(axis) >= shape.size()) return false;
                for (int i = 0; i < axis; ++i) outer *= uint32_t(shape[i]);
                for (size_t i = axis+1; i < shape.size(); ++i) inner *= uint32_t(shape[i]);
            }
            for (Key k : op.in_tensors) {
                if (op.kind == Op::BatchNorm && g.n_inputs == 1) break;
                if (g.n_inputs == 4) return false;
                auto in = tmap.find(k);
                uint16_t tid;
                if (in != tmap.end()) {
                    TensorMeta t = ensure_flat(in->second);
                    tid = t.tid;
                    if (op.kind == Op::Slice || op.kind == Op::Tile) {
                        if (memcmp(t.dims, g_tensors[tid].dims, sizeof t.dims)) return false;
                    }
                } else if (auto c = resolve_const(k); c && c->dataType == i32) {
                    tid = add_wt(c->bytes.data(),uint32_t(c->bytes.size()),X1E_NPU_DTYPE_INT32,1,1,1,uint32_t(count(c->shape)));
                } else {
                    tid = make_const_tensor(k,0);
                    if (tid == 0xFFFFu) return false;
                }
                g.in[g.n_inputs++] = tid;
            }
            switch (op.kind) {
            case Op::MatMul: {
                auto &b = rec.ops[prod_idx.at(op.in_tensors[1])].out_shape;
                size_t rank = shape.size();
                if (rank < 2 || b.size() != rank || !count(b) || shape.back() != b[rank-2] ||
                    !std::equal(shape.begin(), shape.end()-2, b.begin())) return false;
                uint32_t m = uint32_t(shape[rank-2]), n = uint32_t(b.back()), k = uint32_t(shape.back());
                unsigned batch = uint32_t(count(shape) / m / k);
                g.opcode = batch == 1 ? X1E_NPU_GOP_GEMM_F16 : X1E_NPU_GOP_MATMUL_BATCH;
                unsigned p = 0;
                if (batch != 1) g.p[p++] = batch;
                g.p[p++] = m; g.p[p++] = n; g.p[p] = k;
                break;
            }
            case Op::Compare: case Op::Select:
                g.opcode = X1E_NPU_GOP_CMP_SELECT;
                g.p[0] = op.mode;
                break;
            case Op::Reduce:
                g.opcode = X1E_NPU_GOP_REDUCE;
                g.p[0] = op.mode; g.p[1] = outer; g.p[2] = uint32_t(shape[axis]); g.p[3] = inner;
                break;
            case Op::Gather:
                g.opcode = X1E_NPU_GOP_GATHER;
                g.p[0] = outer; g.p[1] = uint32_t(shape[axis]); g.p[2] = inner;
                g.p[3] = g_tensors[g.in[1]].byte_size / 4;
                break;
            case Op::BatchNorm: {
                if (shape.size() != 4 || op.in_tensors.size() != 5) return false;
                uint32_t c = uint32_t(shape[3]);
                std::vector<float> params[4];
                for (unsigned i = 0; i < 4; ++i) {
                    if (!const_to_f32_vec(resolve_const(op.in_tensors[1+i]),params[i]) || params[i].size() != c) return false;
                }
                std::vector<uint16_t> scale(c), bias(c);
                for (size_t i = 0; i < c; ++i) {
                    float a = params[2][i] / std::sqrt(params[1][i]+op.epsilon);
                    float b = params[3][i] - a*params[0][i];
                    if (!(std::abs(a) <= 65504 && std::abs(b) <= 65504)) return false;
                    scale[i] = f32_to_f16_bits(a); bias[i] = f32_to_f16_bits(b);
                }
                g.in[1] = add_wt(scale.data(), c*2, X1E_NPU_DTYPE_FP16,1,1,1,c);
                g.in[2] = add_wt(bias.data(), c*2, X1E_NPU_DTYPE_FP16,1,1,1,c);
                g.n_inputs = 3; g.opcode = X1E_NPU_GOP_NORM; g.flags = X1E_NPU_FLAG_NHWC;
                g.p[0] = X1E_NPU_NORM_BATCH; g.p[2] = uint32_t(shape[0]); g.p[3] = c; g.p[4] = uint32_t(shape[1]*shape[2]);
                break;
            }
            default:
                for (unsigned i = 0; i < 4; ++i) g.p[i] = i < shape.size() ? uint32_t(shape[i]) : 1;
                if (op.kind == Op::Slice) {
                    g.opcode = X1E_NPU_GOP_SLICE;
                    g.p[4+axis] = uint32_t(op.sliceStart < 0 ? shape[axis]+op.sliceStart : op.sliceStart);
                } else if (op.kind == Op::Transpose) {
                    g.opcode = X1E_NPU_GOP_TRANSPOSE;
                    if (op.permutation.size() != shape.size()) return false;
                    for (unsigned i = 0; i < 4; ++i) g.p[4+i] = i < shape.size() ? uint32_t(op.permutation[i]) : i;
                } else g.opcode = X1E_NPU_GOP_TILE;
                break;
            }
            uint32_t bytes = uint32_t(count(op.out_shape)) * (op.out_dtype == i32 ? 4 : 2);
            g.out = out.tid = add_interm(bytes,out.dims[0],out.dims[1],out.dims[2],out.dims[3]);
            if (op.out_dtype == i32) g_tensors[out.tid].dtype = X1E_NPU_DTYPE_INT32;
            g_ops.push_back(g);
            tmap[op.out_tensor] = out;
            continue;
        }
        plan.reason = "unsupported op";
        return false;
    }

    // Finish layout conversions first: a later target can introduce a
    // transpose that reads an earlier one. Reshapes can share a wire ID.
    std::vector<TensorMeta> targets;
    for (auto &slot : plan.outputs) {
        auto it = tmap.find(slot.key);
        if (it == tmap.end()) return false;
        auto tm = it->second;
        // The host planar converter has one plane stride, not a batch
        // stride. Emit NHWC on the DSP for multiple independent images.
        if (tm.is_nchw && (slot.type != fp32 || tm.dims[0] != 1)) tm = ensure_flat(tm);
        slot.is_nchw_conv = tm.is_nchw;
        targets.push_back(tm);
    }
    struct Uses { unsigned writers = 0, readers = 0; };
    std::vector<Uses> uses(g_tensors.size());
    for (const auto &op : g_ops) {
        ++uses[op.out].writers;
        for (unsigned i = 0; i < op.n_inputs; ++i) ++uses[op.in[i]].readers;
    }
    for (const auto &tm : targets) ++uses[tm.tid].readers;

    for (size_t oi = 0; oi < targets.size(); ++oi) {
        const auto &tm = targets[oi];
        const uint32_t ext_idx = 3u + (uint32_t)plan.inputs.size() + (uint32_t)oi;
        const uint32_t bytes = plan.outputs[oi].bytes();
        auto &src = g_tensors[tm.tid];
        if (src.byte_size != bytes || (plan.outputs[oi].type == i32) != (src.dtype == X1E_NPU_DTYPE_INT32)) return false;

        // Bind a plain, terminal intermediate to its own DSP OUT span before
        // allocating scratch. The host still validates every result privately.
        if (src.loc == X1E_NPU_TLOC_VTCM_ARENA && src.dtype == X1E_NPU_DTYPE_FP16 &&
            uses[tm.tid].writers == 1 && uses[tm.tid].readers == 1 &&
            !memcmp(src.dims,tm.dims,sizeof tm.dims)) {
            src.loc = X1E_NPU_TLOC_EXT_BUF;
            src.ext_idx = ext_idx;
            continue;
        }
        uint16_t out_ext = add_ext_io(ext_idx, bytes, tm.dims[0], tm.dims[1], tm.dims[2], tm.dims[3]);
        g_tensors[out_ext].dtype = g_tensors[tm.tid].dtype;
        x1e_npu_graph_op_t cpy{};
        cpy.opcode = X1E_NPU_GOP_RESHAPE_CPY;
        cpy.n_inputs = 1u;
        cpy.in[0] = tm.tid;
        cpy.out = out_ext;
        g_ops.push_back(cpy);
    }

    if (g_tensors.size() > 2048u || g_ops.size() > 2048u) { plan.reason = "too large"; return false; }

    // Liveness-based VTCM Arena + EXT_SCRATCH allocation
    const uint32_t nT = (uint32_t)g_tensors.size();
    std::vector<int> first_use(nT, INT32_MAX), last_use(nT, -1);
    for (int oi = 0; oi < (int)g_ops.size(); ++oi) {
        const auto & gop = g_ops[(size_t)oi];
        if (gop.out < nT) {
            first_use[gop.out] = std::min(first_use[gop.out], oi);
            last_use[gop.out] = std::max(last_use[gop.out], oi);
        }
        for (uint16_t k = 0; k < gop.n_inputs; ++k) {
            if (gop.in[k] < nT) {
                first_use[gop.in[k]] = std::min(first_use[gop.in[k]], oi);
                last_use[gop.in[k]] = std::max(last_use[gop.in[k]], oi);
            }
        }
    }

    const uint32_t vtcm_limit = 5632u * 1024u;
    struct FreeBlk { uint32_t off; uint32_t sz; };
    std::vector<FreeBlk> vtcm_free, ext_free;
    uint32_t vtcm_cursor = 0u, ext_cursor = 0u;
    struct Active { bool in_vtcm; uint32_t off; uint32_t sz; int last; };
    std::vector<Active> actives;

    auto release_expired = [&](int cur_oi) {
        for (size_t i = 0; i < actives.size();) {
            if (actives[i].last < cur_oi) {
                auto & fl = actives[i].in_vtcm ? vtcm_free : ext_free;
                fl.push_back({ actives[i].off, actives[i].sz });
                actives[i] = actives.back();
                actives.pop_back();
            } else {
                ++i;
            }
        }
    };
    auto alloc_pool = [&](std::vector<FreeBlk> & fl, uint32_t & cursor, uint32_t sz) -> uint32_t {
        for (size_t i = 0; i < fl.size(); ++i) {
            if (fl[i].sz >= sz) {
                uint32_t off = fl[i].off;
                if (fl[i].sz > sz) { fl[i].off += sz; fl[i].sz -= sz; }
                else { fl[i] = fl.back(); fl.pop_back(); }
                return off;
            }
        }
        uint32_t off = cursor;
        cursor += sz;
        return off;
    };

    for (int oi = 0; oi < (int)g_ops.size(); ++oi) {
        release_expired(oi);
        const uint16_t tid = g_ops[(size_t)oi].out;
        if (tid >= nT || g_tensors[tid].loc != X1E_NPU_TLOC_VTCM_ARENA) continue;
        const uint32_t sz = (g_tensors[tid].byte_size + 127u) & ~127u;
        bool use_vtcm = false;
        for (const auto & b : vtcm_free) { if (b.sz >= sz) { use_vtcm = true; break; } }
        if (!use_vtcm && vtcm_cursor + sz <= vtcm_limit) use_vtcm = true;
        if (use_vtcm) {
            uint32_t off = alloc_pool(vtcm_free, vtcm_cursor, sz);
            g_tensors[tid].loc = X1E_NPU_TLOC_VTCM_ARENA;
            g_tensors[tid].byte_offset = off;
            actives.push_back({ true, off, sz, last_use[tid] });
        } else {
            uint32_t off = alloc_pool(ext_free, ext_cursor, sz);
            if (ext_cursor > maxBytes) return false;
            g_tensors[tid].loc = X1E_NPU_TLOC_EXT_BUF;
            g_tensors[tid].ext_idx = 2u; // scratch_buf
            g_tensors[tid].byte_offset = off;
            actives.push_back({ false, off, sz, last_use[tid] });
        }
    }


    {
        std::vector<uint32_t> ncons(nT, 0u);
        for (const auto & gop : g_ops)
            for (uint16_t k = 0; k < gop.n_inputs && k < 4u; ++k)
                if (gop.in[k] < nT) ncons[gop.in[k]]++;
        auto fp16_plain = [&](uint16_t t) { return t < nT && g_tensors[t].dtype == X1E_NPU_DTYPE_FP16; };
        auto is_pw = [&](const x1e_npu_graph_op_t & o) {
            if (o.opcode != X1E_NPU_GOP_CONV2D_F16 || o.n_inputs < 2u || o.out >= nT || o.in[1] >= nT) return false;
            if (o.p[0] != 1u || o.p[5] != 1u || o.p[6] != 1u || o.p[7] > 1u || o.p[8] > 1u || o.p[9] || o.p[10] || o.p[11] > 1u) return false;
            if (((uint32_t)o.flags & ~(uint32_t)X1E_NPU_CONV_FLAG_A_PREPACKED) != 0u) return false;
            if (!fp16_plain(o.in[0]) || !fp16_plain(o.out)) return false;
            const uint32_t wdt = g_tensors[o.in[1]].dtype;
            if (wdt == X1E_NPU_DTYPE_HMX_F16_PREPACK || wdt == X1E_NPU_DTYPE_HMX_TILE_NC) return false;
            return o.p[1] >= 1u && o.p[1] <= 2048u;
        };
        auto is_dw = [&](const x1e_npu_graph_op_t & o) {
            if (o.opcode != X1E_NPU_GOP_DWCONV3_F16 || o.n_inputs < 2u || (o.flags & X1E_NPU_FLAG_NHWC)) return false;
            const uint32_t s = o.p[3] ? o.p[3] : 1u, pad = o.p[4], W = o.p[2], Wo = o.p[6];
            if (o.p[7] > 1u || o.p[0] < 4u || (s != 1u && s != 2u) || pad > 1u || !Wo || !o.p[5]) return false;
            if ((Wo - 1u) * s + 2u > W + pad + 1u) return false;
            return fp16_plain(o.in[0]) && fp16_plain(o.out);
        };
        auto in_ddr = [&](uint16_t t) { return t < nT && g_tensors[t].loc == X1E_NPU_TLOC_EXT_BUF; };
        std::vector<uint8_t> claimed(g_ops.size(), 0u);
        for (size_t i = 0; i < g_ops.size(); ++i) {
            const auto & dw = g_ops[i];
            if (claimed[i] || !is_dw(dw)) continue;
            const uint32_t C = dw.p[0], H = dw.p[1], W = dw.p[2], Ho = dw.p[5], Wo = dw.p[6];
            bool pre = false, post = false;
            if (i > 0 && !claimed[i - 1]) {
                const auto & a = g_ops[i - 1];
                pre = is_pw(a) && a.out == dw.in[0] && ncons[dw.in[0]] == 1u && a.p[4] == C && a.p[2] == H && a.p[3] == W;
            }
            if (i + 1 < g_ops.size()) {
                const auto & b = g_ops[i + 1];
                post = is_pw(b) && b.in[0] == dw.out && ncons[dw.out] == 1u && b.p[1] == C && b.p[2] == Ho && b.p[3] == Wo;
            }
            pre = pre && in_ddr(dw.in[0]);
            post = post && in_ddr(dw.out);
            if (!pre && post && !in_ddr(dw.in[0])) post = false;
            if (pre && !post && (dw.p[3] ? dw.p[3] : 1u) != 1u) pre = false;
            if (!pre && !post) continue;
            const size_t first = pre ? i - 1 : i;
            g_ops[first].resv = (uint16_t)(0xC000u | (pre ? 1u : 0u) | (post ? 2u : 0u));
            if (pre) claimed[i - 1] = 1u;
            claimed[i] = 1u;
            if (post) claimed[i + 1] = 1u;


        }
    }

    // Drop unused optional spans, then compact the external one-based indices.
    for (auto &t : g_tensors) {
        if (t.loc != X1E_NPU_TLOC_EXT_BUF) continue;
        uint32_t old = t.ext_idx;
        if (old > 1 && wt_data.empty()) --t.ext_idx;
        if (old > 2 && !ext_cursor) --t.ext_idx;
    }
    if (plan.inputs.size()+plan.outputs.size()+!wt_data.empty()+!!ext_cursor > 15) return false;
    plan.ops = uint32_t(g_ops.size());
    for (auto &op : g_ops) {
        if (!plan.opcodes.empty()) plan.opcodes += ",";
        plan.opcodes += std::to_string(op.opcode);
    }
    plan.vtcm = vtcm_cursor;
    plan.scratch = ext_cursor;
    plan.weights = std::move(wt_data);
    plan.layout();
    x1e_npu_graph_hdr_t header{X1E_NPU_GRAPH_MAGIC, 1u, nT, plan.ops, vtcm_cursor, 0, {}};
    auto append = [&](const void *p, size_t n) {
        auto bytes = static_cast<const uint8_t *>(p);
        plan.wire.insert(plan.wire.end(), bytes, bytes+n);
    };
    append(&header,sizeof header);
    append(g_tensors.data(),g_tensors.size()*sizeof(g_tensors[0]));
    append(g_ops.data(),g_ops.size()*sizeof(g_ops[0]));
    return true;
}
} // namespace nm_npu
