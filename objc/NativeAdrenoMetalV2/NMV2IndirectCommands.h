// SPDX-License-Identifier: BSD-2-Clause-Patent
// Indirect command buffers, and work that is encoded when the GPU has finished what comes before it. Part of
// NativeAdrenoMetalV2.mm, included behind the encoder classes; the other half is NMV2IndirectCommands.inc.
//
// The commands lie in a shared buffer (native_metal/icb_layout.h). Executing them means reading that memory on the CPU and
// encoding ordinary draws and dispatches: the hardware takes a pipeline and its descriptors from a command stream, and only the
// CPU can write one. If a shader or a blit may have written the commands, or the range is in a buffer, they are known only when
// the GPU gets there. Then the pass (or the dispatches) becomes a segment of the command buffer of its own, which the submit
// thread encodes after waiting for everything before it. That costs one round trip between CPU and GPU.
//
// What the CPU has encoded is read when the executing encoder ends, not when the command buffer is committed. A program that
// fills a buffer in between would need the late way, too.
//
// Explicit process overrides take precedence over the WindowServer and
// boot defaults. NATIVE_METAL_ENABLE_ICB=1 opts into compute ICB on A829.
static NmIcbPolicy nm_v2_icb_policy(void) {
    static const NmIcbPolicy policy = [] {
        const char *e = getenv("NATIVE_METAL_ENABLE_ICB");
        if (e && e[0]) return e[0] == '1' ? NmIcbPolicy::Enabled : NmIcbPolicy::Off;
        if (nm_v2_is_window_server_proc() || nm_v2_boot_word_present("nm-icb=0")) return NmIcbPolicy::Off;
        return NmIcbPolicy::Automatic;
    }();
    return policy;
}

static bool nm_v2_icb_on(void) {
    return nm_v2_icb_policy() != NmIcbPolicy::Off;
}

static bool nm_v2_compute_icb_on(id device) {
    return nm_icb_compute_enabled(nm_v2_icb_policy(), nm_v2_device_chip_id(device));
}

@interface NMV2IndirectCommandBuffer : NMV2Object <MTLIndirectCommandBuffer> {
@public
    __weak id<MTLDevice> _device;
    NMV2Buffer *_store;
    NmIcbHeader _header;
    MTLResourceOptions _options;
    BOOL _draws;            // render commands, not compute commands
    BOOL _inheritPipeline;
    BOOL _inheritBuffers;
    // A shader or a blit may write the commands, or the tessellation factors that one of them names: what to do is known only when
    // the GPU has got there.
    std::atomic<bool> _gpuWrites;
}
@end

// Render passes are recorded and encoded at their end while a buffer of render commands or a pipeline for tessellation lives: any
// of them may have to wait.
static std::atomic<uint32_t> g_nmv2RecordPasses{0};
static inline bool nm_v2_records_passes(void) { return g_nmv2RecordPasses.load(std::memory_order_relaxed) != 0u; }

// What a segment of a command buffer encodes when its turn comes (NMV2CmdSegment._late), and the segments that gave.
@interface NMV2LateEncode : NSObject {
@public
    void (^_encode)(NMV2CommandBuffer *into);
    NSArray<NMV2CmdSegment *> *_segments;
}
- (BOOL)_runFor:(NMV2CommandBuffer *)cb state:(NMV2DeviceState *)st error:(NSError **)outErr;
@end

// A render encoder that keeps its calls and encodes the pass at its end, in the command buffer or in a late segment.
@interface NMV2RecordingRenderCommandEncoder : NMV2DeferredRenderCommandEncoder {
@public
    NMV2CommandBuffer *_cmdBuf;
    MTLRenderPassDescriptor *_descriptor;
}
@end

static NMV2IndirectCommandBuffer *nm_v2_as_icb(id obj) {
    return [obj isKindOfClass:[NMV2IndirectCommandBuffer class]] ? (NMV2IndirectCommandBuffer *)obj : nil;
}
// An indirect command buffer in a list of resources stands for the memory of its commands (and an acceleration structure for its own).
static id nm_v2_icb_memory(id resource) {
    if (__builtin_expect(nm_v2_rt_on(), 0)) resource = nm_v2_rt_memory(resource);
    if (__builtin_expect(!nm_v2_icb_on(), 1)) return resource;
    NMV2IndirectCommandBuffer *icb = nm_v2_as_icb(resource);
    return icb ? (id)icb->_store : resource;
}

static NMV2IndirectCommandBuffer *nm_v2_icb_create(id<MTLDevice> device, MTLIndirectCommandBufferDescriptor *desc,
                                                   NSUInteger count, MTLResourceOptions options);
// Handle for an argument buffer; from now on a shader may write the commands.
static uint64_t nm_v2_icb_handle(NMV2IndirectCommandBuffer *icb);
// Which commands to execute: a range, or the place in a buffer where the GPU finds one.
struct NMV2IcbRange {
    NSRange range;
    id<MTLBuffer> buffer;
    NSUInteger offset;
};
static BOOL nm_v2_icb_waits_for_gpu(id icb, id indirectRangeBuffer);
static void nm_v2_icb_buffer_made(NMV2Buffer *buffer);
static void nm_v2_icb_buffer_gone(__unsafe_unretained NMV2Buffer *buffer);
// The number by which a command names this pipeline or depth-stencil state.
static uint64_t nm_v2_icb_state_id(id state);
static void nm_v2_icb_execute_render(NMV2RenderCommandEncoder *enc, id icb, NMV2IcbRange range);
static void nm_v2_icb_execute_compute(NMV2ComputeCommandEncoder *enc, id icb, NMV2IcbRange range);
static id<MTLRenderCommandEncoder> nm_v2_recording_render_encoder(NMV2CommandBuffer *cb, MTLRenderPassDescriptor *desc);
static void nm_v2_encode_recorded_pass(NMV2CommandBuffer *cb, MTLRenderPassDescriptor *desc,
                                       NSArray<NMV2DeferredRenderCommandEncoder *> *encoders);
static NSArray<NMV2CmdSegment *> *nm_v2_insert_late_segments(NSArray<NMV2CmdSegment *> *all, NSUInteger behind,
                                                             NMV2LateEncode *late);
