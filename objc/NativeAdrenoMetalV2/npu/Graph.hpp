// SPDX-License-Identifier: MIT
// Node attributes adapted from X1ENpuOffload.hpp at eaa3489.
// Copyright (c) 2026 sqlsec and the Snapdragon Hackintosh contributors.
#pragma once
#include "Convert.hpp"
#include "opd_npu_ops.h"
#include "opd_npu_client.h"
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace nm_npu {
using Shape = std::vector<int64_t>;
using Key = uint64_t;
constexpr size_t maxBytes = 61u * 1024 * 1024;
constexpr uint32_t fp32 = 0x10000020u, fp16 = 0x10000010u, i32 = 0x20000020u;
inline size_t count(const Shape &shape) {
    size_t n = 1;
    if (shape.size() > 4) return 0;
    for (auto d : shape) {
        if (d <= 0 || size_t(d) > maxBytes / 4 / n) return 0;
        n *= d;
    }
    return n;
}

enum class Op {
    Placeholder, ConstData, ConstScalar, Conv2D, DWConv2D, Add, Sub, Mul, Div, Min, Max,
    ReLU, Tanh, Clamp, Unary, Compare, Select, BatchNorm, AvgPool2D, MaxPool2D, Pad,
    Concat, Slice, Reshape, Resize, DepthToSpace2D, SoftMax, MatMul, Reduce, Transpose, Tile, Gather
};
struct Constant {
    Shape shape;
    uint32_t dataType = 0;
    bool is_scalar = false;
    double scalar_val = 0;
    std::vector<uint8_t> bytes;
};
struct Operation {
    Op kind;
    Key out_tensor;
    std::vector<Key> in_tensors;
    Shape out_shape;
    uint32_t out_dtype;
    uint32_t mode = 0;
    uint32_t kW = 0, kH = 0, sx = 1, sy = 1, dx = 1, dy = 1, groups = 1;
    uint32_t pL = 0, pR = 0, pT = 0, pB = 0;
    uint32_t padStyle = 0, dataLayout = 0, weightsLayout = 0;
    int64_t padMode = 0, leftPad[4] = {}, rightPad[4] = {};
    double padConstVal = 0;
    int64_t axis = 0, sliceStart = 0;
    uint32_t resizeMode = 0;
    bool centerResult = false, alignCorners = false;
    uint32_t blockSize = 0;
    bool usePixelShuffle = false;
    float epsilon = 0;
    Shape permutation;
};
struct Node {
    Operation op{};
    std::shared_ptr<Constant> constant;
    std::vector<std::shared_ptr<const Node>> inputs;
};
struct Graph {
    std::vector<Operation> ops;
    std::unordered_map<Key, std::shared_ptr<Constant>> consts;
};
struct Slot {
    Key key;
    Shape shape;
    uint32_t type;
    bool is_nchw_conv = false;
    size_t elements() const { return count(shape); }
    uint32_t bytes() const { return uint32_t(elements() * (type == i32 ? 4 : 2)); }
    uint32_t offset = 0;
};
struct Plan {
    std::vector<Slot> inputs, outputs;
    std::vector<uint8_t> wire, weights;
    uint32_t scratch = 0, ops = 0, arena = 0, vtcm = 0, nin = 0;
    std::vector<opd_npu_span> spans;
    void layout() {
        auto add = [&](uint32_t bytes, uint32_t use) {
            uint32_t offset = arena;
            spans.push_back({0,offset,bytes,use});
            arena += (bytes+127u)&~127u;
            return offset;
        };
        if (!weights.empty()) add(uint32_t(weights.size()),OPD_NPU_SPAN_CONST);
        if (scratch) add(scratch,OPD_NPU_SPAN_SCRATCH);
        for (auto &s : inputs) s.offset = add(s.bytes(),OPD_NPU_SPAN_IN);
        nin = uint32_t(spans.size());
        for (auto &s : outputs) s.offset = add(s.bytes(),OPD_NPU_SPAN_OUT);
    }
    std::string reason, opcodes;
};
} // namespace nm_npu
