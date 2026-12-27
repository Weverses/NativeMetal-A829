// SPDX-License-Identifier: MIT
// Compile on the Mac with build_alias.sh. Run on the OPD2515 with the system Metal plugin.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#include <time.h>

static constexpr unsigned n = 1u << 18;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static const char *source = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void increment(device uint *a [[buffer(0)]], device uint *b [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    b[i] = a[i] + 1u;
}
// The input starts at byte 0, the output at byte 256. Each lane touches
// the same element through both bindings; no inter-lane race.
kernel void shifted(device uint *a [[buffer(0)]], device uint *b [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    b[i] = a[i+64u] + 1u;
}
kernel void bounded(device uint *a [[buffer(0)]], device uint *b [[buffer(1)]]) {
    b[0] = a[1] + 1u;
}
kernel void three(device uint *a [[buffer(0)]], device uint *b [[buffer(1)]],
                  device uint *c [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    c[i] = a[i] + 3u * b[i];
}
)MSL";
static Buffer buffer(size_t count) {
    return [device newBufferWithLength:count*4 options:MTLResourceStorageModeShared];
}
static Pipeline pipeline(NSString *name) {
    NSError *error = nil;
    auto fn = [library newFunctionWithName:name];
    auto p = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
    if (!p) fprintf(stderr,"%s: %s\n",name.UTF8String,error.localizedDescription.UTF8String ?: "missing");
    return p;
}
static double now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6; }
template<class Body> static bool check(const char *name, Body body) {
    std::vector<double> times;
    bool ok=true;
    for(int r=-2;r<9;r++) @autoreleasepool {
        double dt=0;
        if(!body(r+3,dt)){ok=false;break;}
        if(r>=0)times.push_back(dt);
    }
    std::sort(times.begin(),times.end());
    printf("%s %-27s median %.4f ms (submit + wait)\n",ok?"PASS":"FAIL",name,times.empty()?0:times[times.size()/2]);
    fflush(stdout);
    return ok;
}
template<class Encode> static bool run(Encode encode, double &dt) {
    auto cb=[queue commandBuffer];auto e=[cb computeCommandEncoder];
    if(!e)return false;
    encode(e);[e endEncoding];
    double t=now();[cb commit];[cb waitUntilCompleted];dt=now()-t;
    if(cb.status!=MTLCommandBufferStatusCompleted) {
        fprintf(stderr,"command failed: %s\n",cb.error.localizedDescription.UTF8String);return false;
    }
    return true;
}
static void launch(id<MTLComputeCommandEncoder> e, unsigned count=n) {
    [e dispatchThreadgroups:MTLSizeMake(count==1?1:count/128,1,1)
      threadsPerThreadgroup:MTLSizeMake(count==1?1:128,1,1)];
}
static bool buffers() {
    auto inc=pipeline(@"increment"), shift=pipeline(@"shifted"), fixed=pipeline(@"bounded"), three=pipeline(@"three");
    auto a=buffer(2*n+64), b=buffer(n), c=buffer(n);
    if(!a||!b||!c||!inc||!shift||!fixed||!three)return false;
    auto x=(uint32_t*)a.contents,y=(uint32_t*)b.contents,z=(uint32_t*)c.contents;
    bool ok=true;
    for(int k=0;k<3;k++) {
        const char *names[]={"same-slot-storage","overlapping-offsets","disjoint-unknown-extent"};
        ok &= check(names[k],[&](unsigned seed,double &dt) {
            unsigned base=k==0?0:k==1?64:n;
            for(unsigned i=0;i<2*n+64;i++) x[i]=i*7+seed;
            if(!run([&](auto e) {
                [e setComputePipelineState:k==1?shift:inc];
                [e setBuffer:a offset:0 atIndex:0];[e setBuffer:a offset:4*base atIndex:1];launch(e);
            },dt))return false;
            for(unsigned i=0;i<2*n+64;i++) {
                unsigned expected=i*7+seed;
                if(i>=base&&i<base+n)expected=(i-base+(k==1?64:0))*7+seed+1;
                if(x[i]!=expected)return false;
            }
            return true;
        });
    }
    ok &= check("disjoint-known-extent",[&](unsigned seed,double &dt) {
        x[1]=seed;x[128]=x[64]=x[0]=0;
        if(!run([&](auto e){
            [e setComputePipelineState:fixed];[e setBuffer:a offset:0 atIndex:0];
            [e setBuffer:a offset:256 atIndex:1];launch(e,1);
            [e setBufferOffset:0 atIndex:1];launch(e,1); // ranges now overlap
            [e setBufferOffset:512 atIndex:1];launch(e,1);
        },dt))return false;
        return x[0]==seed+1&&x[64]==seed+1&&x[128]==seed+1;
    });
    ok &= check("ping-pong-50",[&](unsigned seed,double &dt) {
        for(unsigned i=0;i<n;i++){x[i]=i+seed;y[i]=~0u;}
        if(!run([&](auto e){
            [e setComputePipelineState:inc];
            for(unsigned j=0;j<50;j++){
                [e setBuffer:j&1?b:a offset:0 atIndex:0];[e setBuffer:j&1?a:b offset:0 atIndex:1];launch(e);
            }
        },dt))return false;
        for(unsigned i=0;i<n;i++)if(x[i]!=i+seed+50||y[i]!=i+seed+49)return false;
        return true;
    });
    ok &= check("buffer-array-rebind",[&](unsigned seed,double &dt) {
        for(unsigned i=0;i<n;i++){x[i]=i+seed;y[i]=i+2;z[i]=~0u;}
        if(!run([&](auto e){
            [e setComputePipelineState:three];
            Buffer bindings[]={a,b,c};NSUInteger offsets[]={0,0,0};
            [e setBuffers:bindings offsets:offsets withRange:NSMakeRange(0,3)];launch(e);
            [e setBuffer:b offset:0 atIndex:2];launch(e);
            [e setBuffer:c offset:0 atIndex:2];launch(e);
        },dt))return false;
        for(unsigned i=0;i<n;i++)if(y[i]!=x[i]+3*(i+2)||z[i]!=x[i]+3*y[i])return false;
        return true;
    });
    return ok;
}
// Exercise the framework's actual array_ref<device void*> kernel, not just -setBuffers:.
static bool graph() {
    constexpr unsigned w=48,c=64,count=w*w*c;
    auto in=buffer(count),out=buffer(count);
    if(!in||!out)return false;
    std::vector<float> weight(9*c*c);
    for(unsigned k=0;k<c;k++)weight[(4*c+k)*c+k]=1;
    auto g=[MPSGraph new];NSArray *shape=@[@1,@48,@48,@64];
    auto x=[g placeholderWithShape:shape dataType:MPSDataTypeFloat32 name:nil];
    auto wt=[g constantWithData:[NSData dataWithBytes:weight.data() length:weight.size()*4]
                          shape:@[@3,@3,@64,@64] dataType:MPSDataTypeFloat32];
    auto desc=[MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1
        dilationRateInY:1 groups:1 paddingStyle:MPSGraphPaddingStyleTF_SAME dataLayout:MPSGraphTensorNamedDataLayoutNHWC
        weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
    auto result=[g reLUWithTensor:[g convolution2DWithSourceTensor:x weightsTensor:wt descriptor:desc name:nil] name:nil];
    auto feeds=@{x:[[MPSGraphTensorData alloc] initWithMTLBuffer:in shape:shape dataType:MPSDataTypeFloat32]};
    auto outputs=@{result:[[MPSGraphTensorData alloc] initWithMTLBuffer:out shape:shape dataType:MPSDataTypeFloat32]};
    return check("MPSGraph-array-convolution",[&](unsigned seed,double &dt){
        auto a=(float*)in.contents,b=(float*)out.contents;
        for(unsigned i=0;i<count;i++)a[i]=float(int((i+seed)%257)-128);
        memset(b,0xff,count*4);
        double t=now();[g runWithMTLCommandQueue:queue feeds:feeds targetOperations:nil resultsDictionary:outputs];dt=now()-t;
        for(unsigned i=0;i<count;i++)if(b[i]!=std::max(a[i],0.f))return false;
        return true;
    });
}
int main() { @autoreleasepool {
    device=MTLCreateSystemDefaultDevice();queue=[device newCommandQueue];
    NSError *error=nil;library=[device newLibraryWithSource:@(source) options:nil error:&error];
    if(!library||!queue){fprintf(stderr,"FAIL setup: %s\n",error.localizedDescription.UTF8String ?: "no Metal device");return 2;}
    printf("device=%s NM_AIR_ALIAS_VARIANTS=%s\n",device.name.UTF8String,getenv("NM_AIR_ALIAS_VARIANTS")?:"default");
    bool ok=buffers();ok &= graph();
    return ok?0:1;
}}
