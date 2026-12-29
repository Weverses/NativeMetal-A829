// SPDX-License-Identifier: BSD-2-Clause-Patent
// Part of NativeAdrenoMetalV2.mm: see NMV2IndirectCommands.h.

// ---- Objects behind the numbers a command holds

// Every live buffer, to find the one a GPU address in a command belongs to, and every pipeline and depth-stencil state whose
// identifier was given out. Kept only while the feature is on.
namespace nm_v2_icb {
struct WeakBuffer {
    __weak NMV2Buffer *buffer;
};
static std::mutex gLock;
static std::unordered_map<const void *, WeakBuffer> gBuffers;
static bool gIndexStale = true;
static NmVaIndex gIndex;
static std::vector<WeakBuffer> gIndexed;
static NSMapTable<NSNumber *, id> *gStates;  // weak

struct Place {
    NMV2Buffer *buffer = nil;
    NSUInteger offset = 0;
};
static Place find(uint64_t address) {
    if (address == 0u) return {};
    std::vector<NMV2Buffer *> held;  // let go behind the lock: the last reference of a buffer takes the lock again
    std::lock_guard<std::mutex> lk(gLock);
    if (gIndexStale) {
        std::vector<NmVaRange> ranges;
        gIndexed.clear();
        for (const auto &entry : gBuffers) {
            held.push_back(entry.second.buffer);
            __unsafe_unretained NMV2Buffer *b = held.back();
            if (!b || b->_length == 0u) continue;
            const uint64_t va = b.gpuAddress;
            if (va == 0u) continue;
            ranges.push_back({va, b->_length, (uint32_t)gIndexed.size()});
            gIndexed.push_back(entry.second);
        }
        gIndex.assign(std::move(ranges));
        gIndexStale = false;
    }
    const NmVaRange *hit = gIndex.find(address);
    if (!hit) return {};
    held.push_back(gIndexed[hit->id].buffer);
    NMV2Buffer *b = held.back();
    if (!b || b.gpuAddress != hit->start) return {};
    return {b, (NSUInteger)(address - hit->start)};
}
static id state(uint64_t identifier) {
    if (identifier == 0u) return nil;
    std::lock_guard<std::mutex> lk(gLock);
    return [gStates objectForKey:@(identifier)];
}
}  // namespace nm_v2_icb

static void nm_v2_icb_buffer_made(NMV2Buffer *buffer) {
    if (__builtin_expect(!nm_v2_icb_on(), 1) || !buffer) return;
    std::lock_guard<std::mutex> lk(nm_v2_icb::gLock);
    nm_v2_icb::gBuffers[(__bridge const void *)buffer] = {buffer};
    nm_v2_icb::gIndexStale = true;
}
static void nm_v2_icb_buffer_gone(__unsafe_unretained NMV2Buffer *buffer) {
    if (__builtin_expect(!nm_v2_icb_on(), 1)) return;
    std::lock_guard<std::mutex> lk(nm_v2_icb::gLock);
    nm_v2_icb::gBuffers.erase((__bridge const void *)buffer);
    nm_v2_icb::gIndexStale = true;
}
static uint64_t nm_v2_icb_state_id(id state) {
    if (![state isKindOfClass:[NMV2Object class]]) return 0u;
    const uint64_t identifier = ((NMV2Object *)state)->_globalTraceObjectID;
    std::lock_guard<std::mutex> lk(nm_v2_icb::gLock);
    if (!nm_v2_icb::gStates) nm_v2_icb::gStates = [NSMapTable strongToWeakObjectsMapTable];
    [nm_v2_icb::gStates setObject:state forKey:@(identifier)];
    return identifier;
}

// ---- Commands encoded by the CPU

// One command. Only what was encoded last counts, as in Metal; nothing is checked against the descriptor except the slots.
@interface NMV2IndirectCommand : NMV2Object {
@public
    NMV2IndirectCommandBuffer *_icb;
    NmIcbView _view;
}
@end
@implementation NMV2IndirectCommand
- (instancetype)initWithBuffer:(NMV2IndirectCommandBuffer *)icb index:(NSUInteger)index {
    if (!(self = [super init])) return nil;
    _icb = icb;
    _view = nm_icb_view(icb->_store->_res.cpu_ptr, icb->_header, index);
    return self;
}
- (void)reset { memset(_view.base, 0, _icb->_header.stride); }
- (void)setBarrier { _view.command()->barrier = 1u; }
- (void)clearBarrier { _view.command()->barrier = 0u; }
- (void)_bind:(id<MTLBuffer>)buffer offset:(NSUInteger)offset stride:(NSUInteger)stride to:(NmIcbBinding *)slot {
    const uint64_t address = buffer.gpuAddress;
    slot->address = address ? address + offset : 0u;
    slot->stride = (stride == kNMV2BufferLayoutStrideDynamic) ? 0u : stride;
}
- (void)_set:(NmIcbOp)op args:(std::initializer_list<NSUInteger>)args {
    NmIcbCommand *c = _view.command();
    c->op = op;
    std::transform(args.begin(), args.end(), c->args, [](NSUInteger a) { return (uint32_t)a; });
}
@end

@interface NMV2IndirectRenderCommand : NMV2IndirectCommand <MTLIndirectRenderCommand>
@end
@implementation NMV2IndirectRenderCommand
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalIndirectRenderCommand"; }
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    _view.command()->pipeline = nm_v2_icb_state_id(pipelineState);
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < _icb->_header.vertex_slots) [self _bind:buffer offset:offset stride:0u to:_view.vertex((uint32_t)index)];
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    if (index < _icb->_header.vertex_slots) [self _bind:buffer offset:offset stride:stride to:_view.vertex((uint32_t)index)];
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < _icb->_header.fragment_slots) [self _bind:buffer offset:offset stride:0u to:_view.fragment((uint32_t)index)];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    _view.command()->primitive = (uint32_t)primitiveType;
    [self _set:NM_ICB_OP_DRAW args:{vertexStart, vertexCount, instanceCount, baseInstance}];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    NmIcbCommand *c = _view.command();
    c->primitive = (uint32_t)primitiveType;
    c->index_type = (uint32_t)indexType;
    c->index_buffer = indexBuffer.gpuAddress + indexBufferOffset;
    [self _set:NM_ICB_OP_DRAW_INDEXED args:{indexCount, instanceCount, (NSUInteger)baseVertex, baseInstance}];
}
static constexpr uint32_t kFactorScaleOne = 0x3f800000u;  // 1.0f; only a shader can give another scale
- (void)_patches:(NSUInteger)controlPoints
           index:(id<MTLBuffer>)index
          offset:(NSUInteger)indexOffset
         factors:(id<MTLBuffer>)factors
          offset:(NSUInteger)factorOffset {
    _icb->_gpuWrites.store(true, std::memory_order_relaxed);
    NmIcbCommand *c = _view.command();
    c->primitive = (uint32_t)controlPoints;
    c->index_buffer = index ? index.gpuAddress + indexOffset : 0u;
    c->factor_buffer = factors.gpuAddress + factorOffset;
}
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
                          patchStart:(NSUInteger)patchStart
                          patchCount:(NSUInteger)patchCount
                    patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
              patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
                       instanceCount:(NSUInteger)instanceCount
                        baseInstance:(NSUInteger)baseInstance
            tessellationFactorBuffer:(id<MTLBuffer>)buffer
      tessellationFactorBufferOffset:(NSUInteger)offset
tessellationFactorBufferInstanceStride:(NSUInteger)instanceStride {
    [self _patches:numberOfPatchControlPoints index:patchIndexBuffer offset:patchIndexBufferOffset factors:buffer offset:offset];
    [self _set:NM_ICB_OP_DRAW_PATCHES
          args:{patchStart, patchCount, instanceCount, baseInstance, instanceStride, kFactorScaleOne}];
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
                            patchStart:(NSUInteger)patchStart
                            patchCount:(NSUInteger)patchCount
                      patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
                patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
               controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
         controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
                         instanceCount:(NSUInteger)instanceCount
                          baseInstance:(NSUInteger)baseInstance
              tessellationFactorBuffer:(id<MTLBuffer>)buffer
        tessellationFactorBufferOffset:(NSUInteger)offset
tessellationFactorBufferInstanceStride:(NSUInteger)instanceStride {
    [self _patches:numberOfPatchControlPoints index:patchIndexBuffer offset:patchIndexBufferOffset factors:buffer offset:offset];
    _view.command()->control_point_index_buffer = controlPointIndexBuffer.gpuAddress + controlPointIndexBufferOffset;
    [self _set:NM_ICB_OP_DRAW_INDEXED_PATCHES
          args:{patchStart, patchCount, instanceCount, baseInstance, instanceStride, kFactorScaleOne}];
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState {
    _view.command()->depth_stencil = nm_v2_icb_state_id(depthStencilState);
    _view.command()->state_mask |= NM_ICB_STATE_DEPTH_STENCIL;
}
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    NmIcbCommand *c = _view.command();
    c->depth_bias[0] = depthBias;
    c->depth_bias[1] = slopeScale;
    c->depth_bias[2] = clamp;
    c->state_mask |= NM_ICB_STATE_DEPTH_BIAS;
}
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    _view.command()->clip_mode = (uint32_t)depthClipMode;
    _view.command()->state_mask |= NM_ICB_STATE_CLIP;
}
- (void)setCullMode:(MTLCullMode)cullMode {
    _view.command()->cull_mode = (uint32_t)cullMode;
    _view.command()->state_mask |= NM_ICB_STATE_CULL;
}
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    _view.command()->winding = (uint32_t)frontFacingWinding;
    _view.command()->state_mask |= NM_ICB_STATE_WINDING;
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode {
    _view.command()->fill_mode = (uint32_t)fillMode;
    _view.command()->state_mask |= NM_ICB_STATE_FILL;
}
// Mesh shaders are not supported, so no pipeline can use these.
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index { (void)length; (void)index; }
- (void)setObjectBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    (void)buffer; (void)offset; (void)index;
}
- (void)setMeshBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    (void)buffer; (void)offset; (void)index;
}
- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid
 threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
   threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    (void)threadgroupsPerGrid; (void)threadsPerObjectThreadgroup; (void)threadsPerMeshThreadgroup;
    NM_V2_NOTE_UNSUPPORTED("mesh draw in an indirect command buffer");
}
- (void)drawMeshThreads:(MTLSize)threadsPerGrid
threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
  threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    (void)threadsPerGrid; (void)threadsPerObjectThreadgroup; (void)threadsPerMeshThreadgroup;
    NM_V2_NOTE_UNSUPPORTED("mesh draw in an indirect command buffer");
}
@end

@interface NMV2IndirectComputeCommand : NMV2IndirectCommand <MTLIndirectComputeCommand>
@end
@implementation NMV2IndirectComputeCommand
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalIndirectComputeCommand"; }
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipelineState {
    _view.command()->pipeline = nm_v2_icb_state_id(pipelineState);
}
- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < _icb->_header.vertex_slots) [self _bind:buffer offset:offset stride:0u to:_view.vertex((uint32_t)index)];
}
- (void)setKernelBuffer:(id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    if (index < _icb->_header.vertex_slots) [self _bind:buffer offset:offset stride:stride to:_view.vertex((uint32_t)index)];
}
- (void)_dispatch:(NmIcbOp)op grid:(MTLSize)grid threadgroup:(MTLSize)threadgroup {
    [self _set:op args:{grid.width, grid.height, grid.depth, threadgroup.width, threadgroup.height, threadgroup.depth}];
}
- (void)concurrentDispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    [self _dispatch:NM_ICB_OP_DISPATCH_GROUPS grid:threadgroupsPerGrid threadgroup:threadsPerThreadgroup];
}
- (void)concurrentDispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    [self _dispatch:NM_ICB_OP_DISPATCH_THREADS grid:threadsPerGrid threadgroup:threadsPerThreadgroup];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index < _icb->_header.threadgroup_slots) *_view.threadgroupLength((uint32_t)index) = (uint32_t)length;
}
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height { (void)width; (void)height; }  // as in the encoder
- (void)setStageInRegion:(MTLRegion)region { (void)region; }                                          // as in the encoder
@end

@implementation NMV2IndirectCommandBuffer
@synthesize label = _label;
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalIndirectCommandBuffer"; }
- (void)dealloc {
    if (_draws && _store) g_nmv2RecordPasses.fetch_sub(1u, std::memory_order_relaxed);
}
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)size { return _header.command_count; }
- (MTLResourceID)gpuResourceID { return MTLResourceID{nm_v2_icb_handle(self)}; }
- (void)resetWithRange:(NSRange)range {
    const NmIcbRange r = nm_icb_clip_range(range.location, range.length, _header.command_count);
    if (r.count) memset(nm_icb_view(_store->_res.cpu_ptr, _header, r.first).base, 0, (size_t)r.count * _header.stride);
}
- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)commandIndex {
    if (!_draws || commandIndex >= _header.command_count) return nil;
    return [[NMV2IndirectRenderCommand alloc] initWithBuffer:self index:commandIndex];
}
- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)commandIndex {
    if (_draws || commandIndex >= _header.command_count) return nil;
    return [[NMV2IndirectComputeCommand alloc] initWithBuffer:self index:commandIndex];
}
- (MTLResourceOptions)resourceOptions { return _options; }
- (MTLStorageMode)storageMode { return (MTLStorageMode)((_options & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift); }
- (MTLCPUCacheMode)cpuCacheMode {
    return (MTLCPUCacheMode)((_options & MTLResourceCPUCacheModeMask) >> MTLResourceCPUCacheModeShift);
}
- (MTLHazardTrackingMode)hazardTrackingMode {
    return (MTLHazardTrackingMode)((_options & MTLResourceHazardTrackingModeMask) >> MTLResourceHazardTrackingModeShift);
}
- (NSUInteger)allocatedSize { return _store.allocatedSize; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    (void)state;
    return MTLPurgeableStateNonVolatile;
}
- (void)makeAliasable {}
- (BOOL)isAliasable { return NO; }
- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)task_id_token { return [_store setOwnerWithIdentity:task_id_token]; }
@end

static NMV2IndirectCommandBuffer *nm_v2_icb_create(id<MTLDevice> device, MTLIndirectCommandBufferDescriptor *desc,
                                                   NSUInteger count, MTLResourceOptions options) {
    if (!nm_v2_icb_on() || !desc) return nil;
    const BOOL compute = (desc.commandTypes & (MTLIndirectCommandTypeConcurrentDispatch |
                                               MTLIndirectCommandTypeConcurrentDispatchThreads)) != 0u;
    if (compute && !nm_v2_compute_icb_on(device)) return nil;
    NSUInteger vertexOrKernel = 0u, fragment = 0u, threadgroup = 0u;
    if (compute) threadgroup = std::min<NSUInteger>(desc.maxKernelThreadgroupMemoryBindCount, NM_ICB_MAX_BUFFER_SLOTS);
    if (!desc.inheritBuffers) {
        vertexOrKernel = compute ? desc.maxKernelBufferBindCount : desc.maxVertexBufferBindCount;
        fragment = compute ? 0u : desc.maxFragmentBufferBindCount;
    }
    NmIcbHeader header;
    uint64_t bytes = 0;
    if (!nm_icb_make_header(count, vertexOrKernel, fragment, threadgroup, &header, &bytes)) {
        nm_v2_oslog_err("indirect command buffer: %lu commands with these limits are not possible", (unsigned long)count);
        return nil;
    }
    id<MTLBuffer> store = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (![store isKindOfClass:[NMV2Buffer class]] || !((NMV2Buffer *)store)->_res.cpu_ptr) return nil;
    NMV2IndirectCommandBuffer *icb = [[NMV2IndirectCommandBuffer alloc] init];
    icb->_device = device;
    icb->_store = (NMV2Buffer *)store;
    icb->_header = header;
    icb->_options = options;
    icb->_draws = !compute;
    icb->_inheritPipeline = desc.inheritPipelineState;
    icb->_inheritBuffers = desc.inheritBuffers;
    memset(icb->_store->_res.cpu_ptr, 0, bytes);
    memcpy(icb->_store->_res.cpu_ptr, &header, sizeof(header));
    if (icb->_draws) g_nmv2RecordPasses.fetch_add(1u, std::memory_order_relaxed);
    return icb;
}
static uint64_t nm_v2_icb_handle(NMV2IndirectCommandBuffer *icb) {
    if (!icb) return 0u;
    icb->_gpuWrites.store(true, std::memory_order_relaxed);
    return icb->_store.gpuAddress;
}
static BOOL nm_v2_icb_waits_for_gpu(id obj, id indirectRangeBuffer) {
    NMV2IndirectCommandBuffer *icb = nm_v2_as_icb(obj);
    return icb && (indirectRangeBuffer || icb->_gpuWrites.load(std::memory_order_relaxed));
}

// ---- Blit

static void nm_v2_icb_error(NMV2CommandBuffer *cb, NSString *text) {
    nm_v2_oslog_err("indirect command buffer: %s", text.UTF8String);
    if (!cb) return;
    NMV2_LOCK(cb) {
        if (!cb->_error) cb->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, text);
    }
}

// The class itself has none of these: without the feature no program can have a buffer to call them with.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wobjc-protocol-method-implementation"
@interface NMV2BlitCommandEncoder (IndirectCommands)
@end
@implementation NMV2BlitCommandEncoder (IndirectCommands)
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    NMV2IndirectCommandBuffer *icb = nm_v2_as_icb(buffer);
    if (!icb) return;
    const NmIcbRange r = nm_icb_clip_range(range.location, range.length, icb->_header.command_count);
    if (r.count == 0u) return;
    icb->_gpuWrites.store(true, std::memory_order_relaxed);
    [self fillBuffer:icb->_store
               range:NSMakeRange(nm_icb_command_offset(icb->_header, r.first), (NSUInteger)r.count * icb->_header.stride)
               value:0];
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source
                      sourceRange:(NSRange)sourceRange
                      destination:(id<MTLIndirectCommandBuffer>)destination
                 destinationIndex:(NSUInteger)destinationIndex {
    NMV2IndirectCommandBuffer *src = nm_v2_as_icb(source), *dst = nm_v2_as_icb(destination);
    if (!src || !dst) return;
    const NmIcbHeader &a = src->_header, &b = dst->_header;
    if (a.vertex_slots != b.vertex_slots || a.fragment_slots != b.fragment_slots || a.threadgroup_slots != b.threadgroup_slots ||
        src->_draws != dst->_draws) {
        nm_v2_icb_error(_cmdBuf, @"copy between buffers whose commands have different limits");
        return;
    }
    const NmIcbRange from = nm_icb_clip_range(sourceRange.location, sourceRange.length, a.command_count);
    const NmIcbRange to = nm_icb_clip_range(destinationIndex, from.count, b.command_count);
    if (to.count == 0u) return;
    dst->_gpuWrites.store(true, std::memory_order_relaxed);
    [self copyFromBuffer:src->_store sourceOffset:nm_icb_command_offset(a, from.first) toBuffer:dst->_store
        destinationOffset:nm_icb_command_offset(b, to.first) size:(NSUInteger)to.count * a.stride];
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)range {
    (void)indirectCommandBuffer; (void)range;  // nothing to gain: the commands are read once, by the CPU
}
@end
#pragma clang diagnostic pop

// ---- Executing

static void nm_v2_icb_report(NMV2CommandBuffer *cb, uint32_t broken, uint32_t count) {
    if (broken == 0u) return;
    nm_v2_icb_error(cb, [NSString stringWithFormat:@"%u of %u commands left out: unknown buffer, pipeline or kind of command",
                                                   broken, count]);
}

// The commands to execute: an indirect range is read here, as the commands are, so the GPU has to be done with both.
static BOOL nm_v2_icb_begin(NMV2CommandBuffer *cb, NMV2IndirectCommandBuffer *icb, BOOL draws, const NMV2IcbRange &range,
                            NmIcbRange *out) {
    NMV2DeviceState *st = cb ? cb->_deviceState : nil;
    if (!st) return NO;
    if (!icb || icb->_draws != draws) {
        nm_v2_icb_error(cb, draws ? @"no buffer of render commands" : @"no buffer of compute commands");
        return NO;
    }
    NMV2Buffer *where = nil;
    if (range.buffer) {
        where = nm_v2_as_buffer(range.buffer);
        if (!where || !where->_res.cpu_ptr || (range.offset & 3u) || range.offset > where->_length ||
            where->_length - range.offset < sizeof(MTLIndirectCommandBufferExecutionRange)) {
            nm_v2_icb_error(cb, @"no execution range at this place of the indirect buffer");
            return NO;
        }
    }
    for (NMV2Buffer *b : {icb->_store, where}) {
        if (!b) continue;
        const NmV2ResourceInfo &res = b->_res;
        if (nm_v2_resource_is_gpu_dirty(st->_dev, res.token_id, res.token_generation, res.token_kind, res.token_flags))
            (void)nm_v2_resource_prepare_cpu_read(st->_dev, res.token_id, res.token_generation, res.token_kind, res.token_flags);
    }
    if (where) {
        MTLIndirectCommandBufferExecutionRange r;
        memcpy(&r, (const uint8_t *)where->_res.cpu_ptr + range.offset, sizeof(r));
        *out = nm_icb_clip_range(r.location, r.length, icb->_header.command_count);
    } else {
        *out = nm_icb_clip_range(range.range.location, range.range.length, icb->_header.command_count);
    }
    nm_v2_cb_retain_fast(cb, icb);
    return YES;
}

// The object behind each buffer slot, looked up again only when the command names another address.
struct NMV2IcbSlots {
    uint64_t address[NM_ICB_MAX_BUFFER_SLOTS] = {};
    nm_v2_icb::Place place[NM_ICB_MAX_BUFFER_SLOTS];
    bool known[NM_ICB_MAX_BUFFER_SLOTS] = {};
    // NO: the address belongs to no buffer.
    BOOL lookUp(uint32_t slot, uint64_t a) {
        if (known[slot] && address[slot] == a) return YES;
        place[slot] = nm_v2_icb::find(a);
        address[slot] = a;
        known[slot] = place[slot].buffer != nil || a == 0u;
        return known[slot];
    }
};

// A vertex buffer slot of an encoder, to be given back after a draw that needed it.
struct NMV2SavedSlot {
    __unsafe_unretained NMV2Buffer *buffer;
    __unsafe_unretained NMV2TransientBO *transient;
    uint64_t offset, size;
    uint32_t stride;
};
static NMV2SavedSlot nm_v2_vertex_slot(NMV2RenderCommandEncoder *enc, uint32_t i) {
    const NMV2RenderSlotTable *t = enc->_slots;
    return {t->vertexBuffers[i], t->vertexTransientBuffers[i], t->vertexOffsets[i], t->vertexSizes[i], t->vertexAttributeStrides[i]};
}
static void nm_v2_set_vertex_slot(NMV2RenderCommandEncoder *enc, uint32_t i, const NMV2SavedSlot &s) {
    NMV2RenderSlotTable *t = enc->_slots;
    t->vertexBuffers[i] = s.buffer;
    t->vertexTransientBuffers[i] = s.transient;
    t->vertexOffsets[i] = s.offset;
    t->vertexSizes[i] = s.size;
    t->vertexAttributeStrides[i] = s.stride;
    const uint32_t bit = 1u << i;
    enc->_vsBufMask = (s.buffer || s.transient) ? (enc->_vsBufMask | bit) : (enc->_vsBufMask & ~bit);
    enc->_vsStrideMask = s.stride ? (enc->_vsStrideMask | bit) : (enc->_vsStrideMask & ~bit);
    enc->_vsDirtyBufMask |= bit;
    enc->_vertexBuffersDirty = YES;
}

@interface NMV2RenderCommandEncoder (IndirectCommands)
@end
@implementation NMV2RenderCommandEncoder (IndirectCommands)
- (BOOL)_icbDraw:(const NmIcbCommand &)c {
    const uint32_t *a = c.args;
    switch (c.op) {
        case NM_ICB_OP_DRAW:
            if (a[1] == 0u || a[2] == 0u) return YES;
            [self drawPrimitives:(MTLPrimitiveType)c.primitive
                     vertexStart:a[0]
                     vertexCount:a[1]
                   instanceCount:a[2]
                    baseInstance:a[3]];
            return YES;
        case NM_ICB_OP_DRAW_INDEXED: {
            if (a[0] == 0u || a[1] == 0u) return YES;
            const nm_v2_icb::Place at = nm_v2_icb::find(c.index_buffer);
            if (!at.buffer) return NO;
            [self drawIndexedPrimitives:(MTLPrimitiveType)c.primitive
                             indexCount:a[0]
                              indexType:(MTLIndexType)c.index_type
                            indexBuffer:at.buffer
                      indexBufferOffset:at.offset
                          instanceCount:a[1]
                             baseVertex:(int32_t)a[2]
                           baseInstance:a[3]];
            return YES;
        }
        case NM_ICB_OP_DRAW_PATCHES:
        case NM_ICB_OP_DRAW_INDEXED_PATCHES: {
            if (a[1] == 0u || a[2] == 0u) return YES;
            const BOOL indexed = c.op == NM_ICB_OP_DRAW_INDEXED_PATCHES;
            const nm_v2_icb::Place factors = nm_v2_icb::find(c.factor_buffer), patches = nm_v2_icb::find(c.index_buffer),
                                   points = nm_v2_icb::find(indexed ? c.control_point_index_buffer : 0u);
            if (!factors.buffer || (c.index_buffer && !patches.buffer) || (indexed && !points.buffer)) return NO;
            NMV2PatchFactors f = {factors.buffer, factors.offset, a[4], 0.0f};
            memcpy(&f.scale, &a[5], sizeof(f.scale));
            NMV2PatchDraw d{};
            d.control_points = c.primitive;
            d.patch_indices = patches.buffer;
            d.patch_indices_offset = patches.offset;
            d.indexed = indexed;
            d.control_point_indices = points.buffer;
            d.control_point_indices_offset = points.offset;
            d.arguments = {a[1], a[2], a[0], a[3]};
            nm_v2_draw_patches(self, f, d);
            return YES;
        }
        default: return NO;
    }
}
- (void)_icbApplyState:(const NmIcbCommand &)c {
    if (c.state_mask & NM_ICB_STATE_CULL) [self setCullMode:(MTLCullMode)c.cull_mode];
    if (c.state_mask & NM_ICB_STATE_WINDING) [self setFrontFacingWinding:(MTLWinding)c.winding];
    if (c.state_mask & NM_ICB_STATE_FILL) [self setTriangleFillMode:(MTLTriangleFillMode)c.fill_mode];
    if (c.state_mask & NM_ICB_STATE_CLIP) [self setDepthClipMode:(MTLDepthClipMode)c.clip_mode];
    if (c.state_mask & NM_ICB_STATE_DEPTH_BIAS)
        [self setDepthBias:c.depth_bias[0] slopeScale:c.depth_bias[1] clamp:c.depth_bias[2]];
    if (c.state_mask & NM_ICB_STATE_DEPTH_STENCIL) [self setDepthStencilState:nm_v2_icb::state(c.depth_stencil)];
}
@end

static void nm_v2_icb_execute_render(NMV2RenderCommandEncoder *enc, id obj, NMV2IcbRange range) {
    NMV2IndirectCommandBuffer *icb = nm_v2_as_icb(obj);
    if (enc->_ended || !enc->_slots) return;
    NMV2CommandBuffer *cb = enc->_cmdBuf;
    if (nm_v2_icb_waits_for_gpu(icb, range.buffer) && !cb->_encodesLate) {
        // Only an encoder made before the first indirect command buffer of the process gets here.
        nm_v2_icb_error(cb, @"commands that the GPU writes, in a render pass begun before the indirect command buffer was made");
        return;
    }
    NmIcbRange run;
    if (!nm_v2_icb_begin(cb, icb, YES, range, &run)) return;

    // What the commands change is the encoder's again afterwards.
    NMV2RenderPipelineState *const pipeline = enc->_pipeline;
    NMV2DepthStencilState *const depthStencil = enc->_depthStencil;
    const uint32_t cull = enc->_cullMode, frontCw = enc->_frontFacingCw, fill = enc->_fillMode, clip = enc->_depthClipClamp;
    const float bias[3] = {enc->_depthBias, enc->_depthSlopeScale, enc->_depthBiasClamp};
    NMV2RenderSlotTable *const t = enc->_slots;
    const uint32_t vertexSlots = icb->_header.vertex_slots, fragmentSlots = icb->_header.fragment_slots;
    NMV2SavedSlot savedVertex[NM_ICB_MAX_BUFFER_SLOTS], savedFragment[NM_ICB_MAX_BUFFER_SLOTS];
    for (uint32_t i = 0; i < vertexSlots; ++i) savedVertex[i] = nm_v2_vertex_slot(enc, i);
    for (uint32_t i = 0; i < fragmentSlots; ++i)
        savedFragment[i] = {t->fragmentBuffers[i], t->fragmentTransientBuffers[i], t->fragmentOffsets[i], t->fragmentSizes[i],
                            0u};

    auto restoreState = [&](uint32_t mask) {
        if (mask == 0u) return;
        if (mask & NM_ICB_STATE_CULL) enc->_cullMode = cull;
        if (mask & NM_ICB_STATE_WINDING) enc->_frontFacingCw = frontCw;
        if (mask & NM_ICB_STATE_FILL) enc->_fillMode = fill;
        if (mask & NM_ICB_STATE_CLIP) enc->_depthClipClamp = clip;
        if (mask & NM_ICB_STATE_DEPTH_BIAS) [enc setDepthBias:bias[0] slopeScale:bias[1] clamp:bias[2]];
        if (mask & NM_ICB_STATE_DEPTH_STENCIL) enc->_depthStencil = depthStencil;
        enc->_pipelineStateDirty = enc->_vertexBuffersDirty = enc->_depthBiasDirty = enc->_depthStencilDirty = YES;
    };

    NMV2IcbSlots vertex, fragment;
    uint32_t applied = 0u, broken = 0u;  // applied: the state_mask of the command before
    uint64_t pipelineId = 0u;
    BOOL pipelineOk = YES;
    for (uint32_t n = 0; n < run.count; ++n) {
        const NmIcbView view = nm_icb_view(icb->_store->_res.cpu_ptr, icb->_header, (uint64_t)run.first + n);
        const NmIcbCommand &c = *view.command();
        if (c.op == NM_ICB_OP_NONE) continue;
        if (!icb->_inheritPipeline && (c.pipeline != pipelineId || pipelineId == 0u)) {
            NMV2RenderPipelineState *p = nm_v2_as_render_pso(nm_v2_icb::state(c.pipeline));
            pipelineId = c.pipeline;
            pipelineOk = p != nil;
            if (p) [enc setRenderPipelineState:p];
        }
        BOOL ok = pipelineOk;
        for (uint32_t i = 0; ok && i < vertexSlots; ++i) {
            const NmIcbBinding &b = *view.vertex(i);
            ok = vertex.lookUp(i, b.address);
            if (!ok) break;
            [enc setVertexBuffer:vertex.place[i].buffer offset:vertex.place[i].offset atIndex:i];
            [enc _setVertexAttributeStride:(b.stride ? (NSUInteger)b.stride : kNMV2BufferLayoutStrideDynamic) atIndex:i];
        }
        for (uint32_t i = 0; ok && i < fragmentSlots; ++i) {
            ok = fragment.lookUp(i, view.fragment(i)->address);
            if (ok) [enc setFragmentBuffer:fragment.place[i].buffer offset:fragment.place[i].offset atIndex:i];
        }
        if (ok) {
            restoreState(applied & ~c.state_mask);
            [enc _icbApplyState:c];
            applied = c.state_mask;
        }
        if (ok && c.barrier)
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers
                            afterStages:MTLRenderStageVertex
                           beforeStages:MTLRenderStageVertex];
        if (!ok || ![enc _icbDraw:c]) ++broken;
    }
    nm_v2_icb_report(cb, broken, run.count);

    if (enc->_pendingIndexedDrawCount > 0u) (void)[enc _flushPendingIndexedDraws];
    if (!icb->_inheritPipeline) {
        if (pipeline) [enc setRenderPipelineState:pipeline];
        else enc->_pipeline = nil;
    }
    for (uint32_t i = 0; i < vertexSlots; ++i) nm_v2_set_vertex_slot(enc, i, savedVertex[i]);
    for (uint32_t i = 0; i < fragmentSlots; ++i) {
        const NMV2SavedSlot &s = savedFragment[i];
        t->fragmentBuffers[i] = s.buffer;
        t->fragmentTransientBuffers[i] = s.transient;
        t->fragmentOffsets[i] = s.offset;
        t->fragmentSizes[i] = s.size;
        const uint32_t bit = 1u << i;
        enc->_fsBufMask = (s.buffer || s.transient) ? (enc->_fsBufMask | bit) : (enc->_fsBufMask & ~bit);
        enc->_fsDirtyBufMask |= bit;
    }
    restoreState(applied);
}

// ---- Compute

// A second encoder with the bindings of `from`, to go on in another command buffer. The objects stay retained by the first one.
static NMV2ComputeCommandEncoder *nm_v2_compute_encoder_copy(NMV2ComputeCommandEncoder *from) {
    NMV2ComputeCommandEncoder *to = [[NMV2ComputeCommandEncoder alloc] init];
    to->_dispatchType = from->_dispatchType;
    to->_pipeline = from->_pipeline;
    to->_computePipelineDirty = from->_pipeline != nil;
    to->_csBindlessDirty = YES;
    memcpy(to->_threadgroupMemLengths, from->_threadgroupMemLengths, sizeof(to->_threadgroupMemLengths));
    to->_csBufMask = to->_csDirtyBufMask = from->_csBufMask;
    to->_csTexMaskLo = from->_csTexMaskLo;
    to->_csTexMaskHi = from->_csTexMaskHi;
    to->_csSampMask = from->_csSampMask;
    to->_csVftMask = from->_csVftMask;
    for (uint32_t i = 0; i < kNMV2MaxComputeBufferSlots; ++i) {
        to->_boundBuffers[i] = from->_boundBuffers[i];
        to->_boundTransientBuffers[i] = from->_boundTransientBuffers[i];
        to->_boundOffsets[i] = from->_boundOffsets[i];
        to->_boundSizes[i] = from->_boundSizes[i];
        to->_boundVFTs[i] = from->_boundVFTs[i];
        to->_boundInlineBytes[i] = from->_boundInlineBytes[i];
    }
    for (uint32_t i = 0; i < kNMV2MaxTextureSlots; ++i) to->_boundTextures[i] = from->_boundTextures[i];
    for (uint32_t i = 0; i < kNMV2MaxSamplerSlots; ++i) to->_boundSamplers[i] = from->_boundSamplers[i];
    to->_declaredResources = [from->_declaredResources mutableCopy];
    to->_declaredHeaps = [from->_declaredHeaps mutableCopy];
    to->_rtStores = [from->_rtStores mutableCopy];
    return to;
}

static void nm_v2_late_append(NMV2CommandBuffer *cb, void (^encode)(NMV2CommandBuffer *into));

static void nm_v2_icb_execute_compute(NMV2ComputeCommandEncoder *enc, id obj, NMV2IcbRange range) {
    NMV2IndirectCommandBuffer *icb = nm_v2_as_icb(obj);
    NMV2CommandBuffer *cb = enc->_cmdBuf;
    if (!cb || !cb->_batch) return;
    if (nm_v2_icb_waits_for_gpu(icb, range.buffer) && !cb->_encodesLate) {
        NMV2ComputeCommandEncoder *later = nm_v2_compute_encoder_copy(enc);
        nm_v2_late_append(cb, ^(NMV2CommandBuffer *into) {
            later->_cmdBuf = into;
            [later _replayDeclaredResourcesToCurrentBatch];
            nm_v2_icb_execute_compute(later, icb, range);
            later->_cmdBuf = nil;
        });
        // This encoder goes on behind that segment, in a new batch.
        [enc _resetComputeBatchStateOnSplit];
        [enc _replayDeclaredResourcesToCurrentBatch];
        return;
    }
    NmIcbRange run;
    if (!nm_v2_icb_begin(cb, icb, NO, range, &run)) return;

    NMV2ComputePipelineState *const pipeline = enc->_pipeline;
    NMV2ComputeCommandEncoder *const saved = nm_v2_compute_encoder_copy(enc);
    const uint32_t slots = icb->_header.vertex_slots;
    NMV2IcbSlots kernel;
    uint32_t broken = 0u;
    for (uint32_t n = 0; n < run.count; ++n) {
        const NmIcbView view = nm_icb_view(icb->_store->_res.cpu_ptr, icb->_header, (uint64_t)run.first + n);
        const NmIcbCommand &c = *view.command();
        if (c.op == NM_ICB_OP_NONE) continue;
        BOOL ok = c.op == NM_ICB_OP_DISPATCH_GROUPS || c.op == NM_ICB_OP_DISPATCH_THREADS;
        if (ok && !icb->_inheritPipeline) {
            id p = nm_v2_icb::state(c.pipeline);
            ok = [p isKindOfClass:[NMV2ComputePipelineState class]];
            if (ok) [enc setComputePipelineState:(id<MTLComputePipelineState>)p];
        }
        for (uint32_t i = 0; ok && i < slots; ++i) {
            ok = kernel.lookUp(i, view.vertex(i)->address);
            if (ok) [enc setBuffer:kernel.place[i].buffer offset:kernel.place[i].offset atIndex:i];
        }
        if (!ok) {
            ++broken;
            continue;
        }
        for (uint32_t i = 0; i < icb->_header.threadgroup_slots; ++i) {
            if (const uint32_t length = *view.threadgroupLength(i)) [enc setThreadgroupMemoryLength:length atIndex:i];
        }
        if (c.barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
        const uint32_t *a = c.args;
        const MTLSize grid = MTLSizeMake(a[0], a[1], a[2]), group = MTLSizeMake(a[3], a[4], a[5]);
        if (!grid.width || !grid.height || !grid.depth || !group.width || !group.height || !group.depth) continue;
        if (c.op == NM_ICB_OP_DISPATCH_THREADS) [enc dispatchThreads:grid threadsPerThreadgroup:group];
        else [enc dispatchThreadgroups:grid threadsPerThreadgroup:group];
    }
    nm_v2_icb_report(cb, broken, run.count);

    if (!icb->_inheritPipeline && enc->_pipeline != pipeline) {
        enc->_pipeline = pipeline;
        enc->_computePipelineDirty = pipeline != nil;
        enc->_csBindlessDirty = YES;
    }
    for (uint32_t i = 0; i < slots; ++i) {
        enc->_boundBuffers[i] = saved->_boundBuffers[i];
        enc->_boundTransientBuffers[i] = saved->_boundTransientBuffers[i];
        enc->_boundOffsets[i] = saved->_boundOffsets[i];
        enc->_boundSizes[i] = saved->_boundSizes[i];
        enc->_boundInlineBytes[i] = saved->_boundInlineBytes[i];
        const uint32_t bit = 1u << i;
        enc->_csBufMask = (enc->_csBufMask & ~bit) | (saved->_csBufMask & bit);
        enc->_csDirtyBufMask |= bit;
    }
    if (memcmp(enc->_threadgroupMemLengths, saved->_threadgroupMemLengths, sizeof(saved->_threadgroupMemLengths)) != 0) {
        memcpy(enc->_threadgroupMemLengths, saved->_threadgroupMemLengths, sizeof(saved->_threadgroupMemLengths));
        if (enc->_pipeline) enc->_computePipelineDirty = YES;
        enc->_csBindlessDirty = YES;
    }
}

// ---- Encoding late

// A command buffer that only collects: it takes no place in the queue and is never committed.
static NMV2CommandBuffer *nm_v2_collecting_command_buffer(NMV2CommandBuffer *outer, NMV2DeviceState *st) {
    NMV2CommandBuffer *cb = [[NMV2CommandBuffer alloc] init];
    cb->_device = outer->_device;
    cb->_deviceState = st;
    cb->_backendBox = st->_backendBox;
    cb->_queue = outer->_queue;
    cb->_status = MTLCommandBufferStatusNotEnqueued;
    cb->_retainedReferences = YES;
    cb->_retainedObjects = [[NSMutableArray alloc] initWithCapacity:32];
    for (size_t &index : cb->_lastDirectAccIdx) index = SIZE_MAX;
    cb->_waitCond = [[NSCondition alloc] init];
    cb->_ycbcrId = outer->_ycbcrId;
    cb->_oqScratchBo = outer->_oqScratchBo;
    cb->_encodesLate = YES;
    return nm_v2_batch_create(st->_dev, &cb->_batch) == NM_V2_OK ? cb : nil;
}

@implementation NMV2LateEncode
// On the submit thread, when the GPU has finished everything before this segment. What is encoded now becomes segments of `cb`.
- (BOOL)_runFor:(NMV2CommandBuffer *)cb state:(NMV2DeviceState *)st error:(NSError **)outErr {
    NMV2CommandBuffer *into = nm_v2_collecting_command_buffer(cb, st);
    if (!into) {
        if (outErr) *outErr = nm_make_error(NM_V2_ERR_BACKEND, @"no command batch for work that is encoded late");
        return NO;
    }
    void (^encode)(NMV2CommandBuffer *) = _encode;
    _encode = nil;
    @autoreleasepool {
        encode(into);
        encode = nil;
        if (into->_hasGpuCommands || into->_curBatchShadowSyncs.count > 0 || !into->_curBatchDirectAccesses.empty())
            (void)[into _sealCurrentBatchSegment];
        [into _runCommitTimeUboCopies];
    }
    if (into->_error) {
        if (outErr) *outErr = into->_error;
        return NO;
    }
    for (NSArray<id<MTLAllocation>> *allocations in cb->_residencySnapshots) {  // the sets of `cb` and of its queue
        for (NMV2CmdSegment *seg in into->_segments) {
            if (seg->_batch) nm_v2_apply_residency_allocs_to_batch(seg->_batch, allocations);
        }
    }
    if (!into->_sharedArenaDirtyBos.empty()) {
        nm_v2_resources_mark_cpu_written_batch(st->_dev, into->_sharedArenaDirtyBos.data(), into->_sharedArenaDirtyBos.size());
    }
    if (nm_v2_usecount_on()) {
        for (const NmUcEntry &e : into->_ucEntries) [cb _ucCollectSurface:(IOSurfaceRef)e.surface];
    }
    _segments = [into->_segments copy];
    NMV2_LOCK(cb) {
        [cb->_retainedObjects addObjectsFromArray:into->_retainedObjects];
        cb->_oqScratchBo = into->_oqScratchBo;
        cb->_wroteSurface = cb->_wroteSurface || into->_wroteSurface;
        cb->_hasDirectCaptureWrite = cb->_hasDirectCaptureWrite || into->_hasDirectCaptureWrite;
        cb->_diagDrawCount += into->_diagDrawCount;
        cb->_diagDispatchCount += into->_diagDispatchCount;
    }
    return YES;
}
@end

static void nm_v2_late_append(NMV2CommandBuffer *cb, void (^encode)(NMV2CommandBuffer *into)) {
    NMV2LateEncode *late = [[NMV2LateEncode alloc] init];
    late->_encode = [encode copy];
    __unsafe_unretained NMV2CommandBuffer *owner = cb;  // runs only while `cb` is being submitted
    if (![cb _appendDeferredCpuBlit:^BOOL(NMV2DeviceState *st, uint64_t selfLeaseId, NSError **outErr) {
            (void)selfLeaseId;
            return [late _runFor:owner state:st error:outErr];
        }]) return;
    NMV2_LOCK(cb) {
        cb->_segments.lastObject->_late = late;
    }
}

static NSArray<NMV2CmdSegment *> *nm_v2_insert_late_segments(NSArray<NMV2CmdSegment *> *all, NSUInteger behind,
                                                             NMV2LateEncode *late) {
    if (late->_segments.count == 0u) return all;
    NSMutableArray<NMV2CmdSegment *> *more = [all mutableCopy];
    [more insertObjects:late->_segments
              atIndexes:[NSIndexSet indexSetWithIndexesInRange:NSMakeRange(behind + 1u, late->_segments.count)]];
    late->_segments = nil;
    return more;
}

// ---- Recorded render passes

static void nm_v2_encode_recorded_pass(NMV2CommandBuffer *cb, MTLRenderPassDescriptor *desc,
                                       NSArray<NMV2DeferredRenderCommandEncoder *> *encoders) {
    BOOL late = NO;
    for (NMV2DeferredRenderCommandEncoder *e in encoders) late = late || e->_waitsForGpu;
    void (^encode)(NMV2CommandBuffer *) = ^(NMV2CommandBuffer *into) {
        id made = [into _nmv2EncodeRenderPass:desc];
        if (![made isKindOfClass:[NMV2RenderCommandEncoder class]]) {
            nm_v2_icb_error(into, @"a recorded render pass could not be encoded");
            return;
        }
        NMV2RenderCommandEncoder *enc = (NMV2RenderCommandEncoder *)made;
        BOOL first = YES;
        for (NMV2DeferredRenderCommandEncoder *e in encoders) {
            if (!first) [enc _resetSubEncoderState];
            first = NO;
            [e _replayInto:enc];
        }
        [enc endEncoding];
    };
    if (late && !cb->_encodesLate) nm_v2_late_append(cb, encode);
    else encode(cb);
}

static id<MTLRenderCommandEncoder> nm_v2_recording_render_encoder(NMV2CommandBuffer *cb, MTLRenderPassDescriptor *desc) {
    NMV2RecordingRenderCommandEncoder *enc = [[NMV2RecordingRenderCommandEncoder alloc] init];
    enc->_device = cb->_device;
    enc->_ops = [[NSMutableArray alloc] init];
    enc->_cmdBuf = cb;
    enc->_descriptor = [desc copy];
    if (nm_v2_commit_wait_on()) [cb _t1EncoderBegan:YES];
    return (id<MTLRenderCommandEncoder>)enc;
}

@implementation NMV2RecordingRenderCommandEncoder
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)index {
    if (!_ended && index < 8u) _descriptor.colorAttachments[index].storeAction = storeAction;
}
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions atIndex:(NSUInteger)index {
    if (!_ended && index < 8u) _descriptor.colorAttachments[index].storeActionOptions = storeActionOptions;
}
- (void)setDepthStoreAction:(MTLStoreAction)storeAction {
    if (!_ended) _descriptor.depthAttachment.storeAction = storeAction;
}
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions {
    if (!_ended) _descriptor.depthAttachment.storeActionOptions = storeActionOptions;
}
- (void)setStencilStoreAction:(MTLStoreAction)storeAction {
    if (!_ended) _descriptor.stencilAttachment.storeAction = storeAction;
}
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions {
    if (!_ended) _descriptor.stencilAttachment.storeActionOptions = storeActionOptions;
}
- (void)setVertexAmplificationCount:(NSUInteger)count viewMappings:(const MTLVertexAmplificationViewMapping *)viewMappings {
    NSData *mappings = viewMappings ? [NSData dataWithBytes:viewMappings length:count * sizeof(*viewMappings)] : nil;
    [self _push:^(NMV2RenderCommandEncoder *e) {
        [e setVertexAmplificationCount:count viewMappings:(const MTLVertexAmplificationViewMapping *)mappings.bytes];
    }];
}
- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    NMV2CommandBuffer *cb = _cmdBuf;
    const NMV2T1EncoderEnd t1End{nm_v2_commit_wait_on() ? cb : nil, YES};
    // Not `self`: this may be the encoder's dealloc, and the pass may be encoded after it.
    NMV2DeferredRenderCommandEncoder *calls = [[NMV2DeferredRenderCommandEncoder alloc] init];
    calls->_device = _device;
    calls->_ops = _ops;
    calls->_waitsForGpu = _waitsForGpu;
    _ops = nil;
    nm_v2_encode_recorded_pass(cb, _descriptor, @[calls]);
}
- (void)dealloc {
    [self endEncoding];
}
@end
