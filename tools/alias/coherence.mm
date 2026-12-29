// SPDX-License-Identifier: MIT
// clang++ -isysroot "$(xcrun --show-sdk-path)" -arch arm64e -std=c++20 -O3 -fobjc-arc -framework Foundation -framework Metal coherence.mm -o coherence && codesign -f -s - --pagesize 4096 coherence
// Run once per driver / cache policy. PASS requires every checked word of every round to agree.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdint>
using U=uint32_t;
using B=id<MTLBuffer>; using CB=id<MTLCommandBuffer>; using C=id<MTLComputeCommandEncoder>;
using F=id<MTLFence>; using E=id<MTLCommandEncoder>; using T=id<MTLTexture>;
using PS=id<MTLComputePipelineState>; using RP=id<MTLRenderPipelineState>;
using Clock=std::chrono::steady_clock;
constexpr U batch=20, rounds=200, tail=256, poison=0xcdcdcdcdu;
static id<MTLDevice> dev;
static id<MTLCommandQueue> q[2];
static id<MTLLibrary> lib;
static id<MTLSharedEvent> event;
static uint64_t serial=0,totalBad=0,compared=0;
static U errors=0,skipped=0;
enum Writer { Store,Atomic,Shared,Managed,Copy,Fill,Texture,Frag,Vert,ArgW,NW };
enum Reader { Device,Constant,ArgR,Vertex,Fragment,Indirect,Blit,NR };
enum Order { Next,Serial,Scope,Resources,NextCB,Event,Fence,Heap,Alias,Offset,Reverse,Chain };
static const char *writers[]={"store","atomic","cpu","managed","copy","fill","tex2buf","fragment","vertex","arg"};
static const char *readers[]={"device","constant","arg","vertex","fragment","indirect","blit"};
static const char *orders[]={"encoder","serial","scope","resources","command","event","fence","heap","alias","offset","reverse","chain50"};
static PS store,atom,readDev,readCon,readArg,writeArg,indirect,noise,step,offsetRead;
static RP vertexPipe,fragmentPipe;
static id<MTLArgumentEncoder> argW,argR;
static NSString *source=@R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void wr(device const uint4 *s [[buffer(0)]], device uint4 *d [[buffer(1)]], uint i [[thread_position_in_grid]]) { d[i]=s[i]; }
kernel void atomwr(device const uint *s [[buffer(0)]], device atomic_uint *d [[buffer(1)]], uint i [[thread_position_in_grid]]) { atomic_store_explicit(d+i,s[i],memory_order_relaxed); }
kernel void rd(device const uint4 *s [[buffer(0)]], device uint4 *d [[buffer(1)]], uint i [[thread_position_in_grid]]) { d[i]=s[i]; }
kernel void crd(constant uint4 *s [[buffer(0)]], device uint4 *d [[buffer(1)]], uint i [[thread_position_in_grid]]) { d[i]=s[i]; }
struct In { device const uint4 *p [[id(0)]]; };
struct Out { device uint4 *p [[id(0)]]; };
kernel void ard(constant In &a [[buffer(0)]], device uint4 *d [[buffer(1)]], uint i [[thread_position_in_grid]]) { d[i]=a.p[i]; }
kernel void awr(constant Out &a [[buffer(0)]], device const uint4 *s [[buffer(1)]], uint i [[thread_position_in_grid]]) { a.p[i]=s[i]; }
kernel void ind(device const uint *s [[buffer(0)]], device uint *d [[buffer(1)]], constant uint &n [[buffer(2)]],
                uint i [[thread_position_in_grid]], uint g [[threadgroup_position_in_grid]],
                uint l [[thread_position_in_threadgroup]], uint count [[threadgroups_per_grid]]) {
    if (!l && g<256) d[n+g]=g;
    for (uint j=i; j<n; j+=64*max(1u,count)) d[j]=s[j];
}
kernel void churn(device const uint4 *s [[buffer(0)]], device uint4 *d [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    d[i]=s[i]^s[i+65536u]^s[i+131072u]^s[i+196608u];
}
kernel void plusone(device const uint4 *s [[buffer(0)]], device uint4 *d [[buffer(1)]], uint i [[thread_position_in_grid]]) { d[i]=s[i]+1u; }
kernel void shifted(device const uint4 *s [[buffer(0)]], device uint4 *d [[buffer(1)]], uint i [[thread_position_in_grid]]) { d[i]=s[i+16u]; }
// One point per 256 bytes for vertex side effects. A single triangle covers
// the whole target for fragment side effects. No interpolation of test data.
struct P { float4 p [[position]]; float size [[point_size]]; };
vertex P vsCopy(uint i [[vertex_id]], device const uint4 *s [[buffer(0)]], device uint4 *d [[buffer(1)]]) {
    for (uint j=0;j<16;j++) d[i*16+j]=s[i*16+j];
    return {float4(0,0,0,1),1.0f};
}
fragment float4 dummy() { return float4(1); }
vertex float4 tri(uint i [[vertex_id]]) {
    return float4(i==1?3.0f:-1.0f,i==2?3.0f:-1.0f,0.0f,1.0f);
}
fragment float4 fsCopy(float4 p [[position]], device const uint4 *s [[buffer(0)]], device uint4 *d [[buffer(1)]]) {
    uint i=uint(p.y)*64u+uint(p.x);
    for (uint j=0;j<16;j++) d[i*16+j]=s[i*16+j];
    return float4(1);
}
)MSL";
static void need(bool ok,NSString *s) {
    if (!ok) @throw [NSException exceptionWithName:@"coherence" reason:s userInfo:nil];
}
static B buffer(U bytes,MTLResourceOptions opts=MTLResourceStorageModeShared) {
    B b=[dev newBufferWithLength:bytes options:opts]; need(b!=nil,@"buffer allocation"); return b;
}
static void done(CB cb) {
    [cb waitUntilCompleted];
    need(cb.status==MTLCommandBufferStatusCompleted,cb.error.description?:@"command failed");
}
static PS pso(NSString *n) {
    NSError *e=nil; auto f=[lib newFunctionWithName:n]; need(f!=nil,n);
    auto p=[dev newComputePipelineStateWithFunction:f error:&e]; need(p!=nil,e.description?:n); return p;
}
static RP raster(NSString *v,NSString *f) {
    auto d=[MTLRenderPipelineDescriptor new]; d.vertexFunction=[lib newFunctionWithName:v];
    d.fragmentFunction=[lib newFunctionWithName:f]; d.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    d.inputPrimitiveTopology=[v isEqualToString:@"vsCopy"]?MTLPrimitiveTopologyClassPoint:MTLPrimitiveTopologyClassTriangle;
    NSError *e=nil; auto p=[dev newRenderPipelineStateWithDescriptor:d error:&e]; need(p!=nil,e.description?:v); return p;
}
static void dispatch(C c,U count) {
    U width=std::min(count,128u);
    [c dispatchThreadgroups:MTLSizeMake(count/width,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
}
static void run(C c,PS p,B s,U so,B d,U off,U count) {
    [c setComputePipelineState:p]; [c setBuffer:s offset:so atIndex:0]; [c setBuffer:d offset:off atIndex:1]; dispatch(c,count);
}
static U randomWord(U x) {
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16);
}
struct Check {
    uint64_t bad=0; U n; const char *w,*r;
    void miss(Order order,U round,U i,U got,U want) {
        if (!bad++) printf("FIRST %s->%s size=%u order=%s round=%u word=%u got=%08x want=%08x\n",
                            w,r,n*4,orders[order],round,i,got,want);
    }
    void finish() {
        totalBad+=bad;
        printf("%s %s->%s size=%u rounds=%u bad=%llu\n",bad?"FAIL":"PASS",w,r,n*4,rounds,(unsigned long long)bad);
        fflush(stdout);
    }
};
struct Table {
    B b; U stride;
    void make(id<MTLArgumentEncoder> a,B data,U bytes) {
        stride=U((a.encodedLength+255)&~255ull); need(stride>0,@"empty argument encoder");
        b=buffer(stride*batch);
        for (U j=0;j<batch;j++) {
            [a setArgumentBuffer:b offset:j*stride]; [a setBuffer:data offset:j*bytes atIndex:0];
        }
    }
};
struct Suite {
    U bytes,n,outStep,tw,th;
    B src,fillData,mid,untracked,cpu,managed,out,pressure,sink;
    T tex,rt;
    Table argRead[4],argWrite,fencedWrite;
    F fences[batch];
    Suite(U size):bytes(size),n(size/4),outStep(size+tail*4),tw(std::min(1024u,n)),th(n/tw) {
        src=buffer(bytes*batch); fillData=buffer(bytes*batch); mid=buffer(bytes*batch+256);
        untracked=buffer(bytes*batch,MTLResourceStorageModeShared|MTLResourceHazardTrackingModeUntracked);
        cpu=buffer(bytes*batch); managed=buffer(bytes*batch,MTLResourceStorageModeManaged);
        out=buffer(outStep*batch); pressure=buffer(4<<20); sink=buffer(1<<20);
        for(U i=0;i<(1u<<20);i++) ((U*)pressure.contents)[i]=randomWord(i+7283);
        for(U i=0;i<batch;i++) {
            auto p=(U*)mid.contents+i*n; p[0]=p[1]=p[2]=1;
            auto u=(U*)untracked.contents+i*n; u[0]=u[1]=u[2]=1;
            fences[i]=[dev newFence]; need(fences[i]!=nil,@"no fence");
        }
        argWrite.make(argW,mid,bytes); argRead[0].make(argR,mid,bytes);
        argRead[1].make(argR,cpu,bytes); argRead[2].make(argR,managed,bytes);
        fencedWrite.make(argW,untracked,bytes); argRead[3].make(argR,untracked,bytes);
        auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                         width:tw height:th*batch mipmapped:NO];
        d.storageMode=MTLStorageModeShared; d.usage=MTLTextureUsageShaderRead;
        tex=[dev newTextureWithDescriptor:d]; need(tex!=nil,@"source texture");
        d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
              width:std::min(n/64,64u) height:std::max(n/4096,1u) mipmapped:NO];
        d.storageMode=MTLStorageModePrivate; d.usage=MTLTextureUsageRenderTarget;
        rt=[dev newTextureWithDescriptor:d]; need(rt!=nil,@"render target");
        fprintf(stderr,"bytes=%u managed_mode=%lu\n",bytes,(unsigned long)managed.storageMode);
    }
    void prepare(U base) {
        for(U j=0;j<batch;j++) {
            U r=base+j, x=2+(137*r+19)%200;
            auto p=(U*)src.contents+j*n, f=(U*)fillData.contents+j*n;
            for(U i=0;i<n;i++) p[i]=randomWord(r*n+i+391);
            memset(f,x,bytes); f[0]=p[0]=x; f[1]=f[2]=p[1]=p[2]=1;
        }
        [tex replaceRegion:MTLRegionMake2D(0,0,tw,th*batch) mipmapLevel:0 withBytes:src.contents bytesPerRow:tw*4];
    }
    void churn(CB cb) {
        auto c=[cb computeCommandEncoder]; run(c,noise,pressure,0,sink,0,65536); [c endEncoding];
    }
    void render(CB cb,bool vertex,B s,U so,B d,U off,F wait,F signal) {
        auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
        auto a=pass.colorAttachments[0]; a.texture=rt; a.loadAction=MTLLoadActionDontCare; a.storeAction=MTLStoreActionDontCare;
        auto e=[cb renderCommandEncoderWithDescriptor:pass]; need(e!=nil,@"render encoder");
        auto stage=vertex?MTLRenderStageVertex:MTLRenderStageFragment;
        if(wait) [e waitForFence:wait beforeStages:stage];
        [e setRenderPipelineState:vertex?vertexPipe:fragmentPipe];
        if(vertex) {
            [e setVertexBuffer:s offset:so atIndex:0]; [e setVertexBuffer:d offset:off atIndex:1];
            [e drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:n/64];
        } else {
            [e setFragmentBuffer:s offset:so atIndex:0]; [e setFragmentBuffer:d offset:off atIndex:1];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        if(signal) [e updateFence:signal afterStages:stage];
        [e endEncoding];
    }
    void write(CB cb,C same,Writer w,U j,U k,F signal) {
        B data=signal?untracked:mid;
        Table &args=signal?fencedWrite:argWrite;
        U so=j*bytes, mo=k*bytes;
        if(w==Vert||w==Frag) {render(cb,w==Vert,src,so,data,mo,nil,signal);return;}
        if(w==Copy||w==Fill||w==Texture) {
            auto b=[cb blitCommandEncoder];
            if(w==Copy) [b copyFromBuffer:src sourceOffset:so toBuffer:data destinationOffset:mo size:bytes];
            if(w==Fill) {
                // Keep y,z=1 and the high bytes of x zero even for old cache lines.
                U value=((U*)src.contents)[j*n];
                [b fillBuffer:data range:NSMakeRange(mo+12,bytes-12) value:(uint8_t)value];
                [b fillBuffer:data range:NSMakeRange(mo,1) value:(uint8_t)value];
            }
            if(w==Texture) [b copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,j*th,0)
                 sourceSize:MTLSizeMake(tw,th,1) toBuffer:data destinationOffset:mo destinationBytesPerRow:tw*4 destinationBytesPerImage:bytes];
            if(signal) [b updateFence:signal]; [b endEncoding]; return;
        }
        C c=same?:[cb computeCommandEncoder];
        if(w==ArgW) {
            [c useResource:data usage:MTLResourceUsageWrite]; run(c,writeArg,args.b,k*args.stride,src,so,n/4);
        } else run(c,w==Atomic?atom:store,src,so,data,mo,w==Atomic?n:n/4);
        if(signal) [c updateFence:signal]; if(!same) [c endEncoding];
    }
    void read(CB cb,C same,Reader r,B data,U j,U k,F wait) {
        U mo=k*bytes, off=j*outStep;
        if(r==Vertex||r==Fragment) {render(cb,r==Vertex,data,mo,out,off,wait,nil);return;}
        if(r==Blit) {
            auto b=[cb blitCommandEncoder]; if(wait) [b waitForFence:wait];
            [b copyFromBuffer:data sourceOffset:mo toBuffer:out destinationOffset:off size:bytes]; [b endEncoding]; return;
        }
        C c=same?:[cb computeCommandEncoder];
        if(wait) [c waitForFence:wait];
        if(r==ArgR) {
            auto &a=argRead[data==cpu?1:data==managed?2:data==untracked?3:0];
            [c useResource:data usage:MTLResourceUsageRead]; run(c,readArg,a.b,k*a.stride,out,off,n/4);
        } else if(r==Indirect) {
            [c setComputePipelineState:indirect]; [c setBuffer:data offset:mo atIndex:0]; [c setBuffer:out offset:off atIndex:1];
            [c setBytes:&n length:4 atIndex:2];
            [c dispatchThreadgroupsWithIndirectBuffer:data indirectBufferOffset:mo threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        } else run(c,r==Constant?readCon:readDev,data,mo,out,off,n/4);
        if(!same) [c endEncoding];
    }
    void verify(Check &check,Order order,U base,U shift,bool fill,bool ind,U plus=0) {
        for(U j=0;j<batch;j++) {
            U row=(j+shift)%batch;
            const U *p=(U*)out.contents+j*(outStep/4), *ref=(U*)(fill?fillData:src).contents+row*n;
            compared+=n;
            if(plus||memcmp(p,ref,bytes)) {
                for(U i=0;i<n;i++) if(p[i]!=ref[i]+plus) check.miss(order,base+j,i,p[i],ref[i]+plus);
            }
            if(ind) {
                compared+=tail;
                for(U i=0;i<tail;i++) {
                    U want=i<ref[0]?i:poison;
                    if(p[n+i]!=want) check.miss(order,base+j,n+i,p[n+i],want);
                }
            }
        }
    }
    void pair(Writer w,Reader r,U base,Check &check) {
        bool host=w==Shared||w==Managed;
        bool cs=(w==Store||w==Atomic||w==ArgW)&&(r==Device||r==Constant||r==ArgR||r==Indirect);
        const Order all[]={Next,NextCB,Event,Fence,Next,NextCB,Event,Fence,Next,NextCB};
        const Order compute[]={Serial,Scope,Resources,Next,NextCB,Event,Fence,Serial,Scope,Resources};
        Order mode=host?Next:(cs?compute:all)[base/batch];
        bool split=mode==NextCB||mode==Event||mode==Fence;
        bool together=mode==Serial||mode==Scope||mode==Resources;
        U shift=(U(w)*7+U(r))%batch;
        B data=w==Shared?cpu:w==Managed?managed:mode==Fence?untracked:mid;
        memset(out.contents,0xcd,out.length);
        if(host) {
            for(U j=0;j<batch;j++) memcpy((char*)data.contents+j*bytes,(char*)src.contents+(j+shift)%batch*bytes,bytes);
            if(w==Managed) [data didModifyRange:NSMakeRange(0,bytes*batch)];
        }
        CB a=[q[0] commandBuffer]; churn(a);
        C c=together?[a computeCommandEncoderWithDispatchType:mode==Serial?MTLDispatchTypeSerial:MTLDispatchTypeConcurrent]:nil;
        for(U j=0;j<batch;j++) {
            U k=split||host?j:0;
            if(!host) write(a,c,w,(j+shift)%batch,k,mode==Fence?fences[j]:nil);
            if(split) continue;
            if(mode==Scope) [c memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if(mode==Resources) { id<MTLResource> b[]={mid}; [c memoryBarrierWithResources:b count:1]; }
            read(a,c,r,data,j,k,nil);
            if(j+1<batch && mode==Scope) [c memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if(j+1<batch && mode==Resources) { id<MTLResource> b[]={mid}; [c memoryBarrierWithResources:b count:1]; }
        }
        if(c) [c endEncoding];
        if(mode==Event) [a encodeSignalEvent:event value:++serial];
        [a commit];
        if(split) {
            CB b=[q[mode==Event?1:0] commandBuffer];
            if(mode==Event) [b encodeWaitForEvent:event value:serial];
            for(U j=0;j<batch;j++) read(b,nil,r,data,j,j,mode==Fence?fences[j]:nil);
            [b commit]; done(b);
        }
        done(a);
        verify(check,mode,base,shift,w==Fill,r==Indirect);
    }
    void extras(Order mode) {
        Check check{0,n,"store",orders[mode]};
        B a,b;
        id<MTLHeap> heap=nil;
        if(mode==Heap||mode==Alias) {
            auto h=[MTLHeapDescriptor new];
            h.type=MTLHeapTypePlacement; h.storageMode=MTLStorageModePrivate;
            h.hazardTrackingMode=MTLHazardTrackingModeUntracked;
            MTLResourceOptions opts=MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeUntracked;
            auto needSize=[dev heapBufferSizeAndAlignWithLength:bytes options:opts];
            h.size=std::max<NSUInteger>(needSize.size,65536u);
            heap=[dev newHeapWithDescriptor:h];
            a=[heap newBufferWithLength:bytes options:opts offset:0];
            b=mode==Alias?[heap newBufferWithLength:bytes options:opts offset:0]:a;
            need(a&&b&&heap,@"untracked placement heap");
            fprintf(stderr,"%s reported tracking=%lu/%lu heap offset=%lu/%lu\n",orders[mode],
                    (unsigned long)a.hazardTrackingMode,(unsigned long)b.hazardTrackingMode,
                    (unsigned long)a.heapOffset,(unsigned long)b.heapOffset);
        } else {
            a=buffer(bytes+256); b=buffer(bytes);
        }
        for(U base=0;base<rounds;base+=batch) @autoreleasepool {
            prepare(base); memset(out.contents,0xcd,out.length);
            CB cb=[q[0] commandBuffer]; churn(cb);
            if(mode==Alias||mode==Heap) {
                for(U j=0;j<batch;j++) {
                    auto w=[cb computeCommandEncoder];
                    if(j) [w waitForFence:fences[1]];
                    run(w,store,src,j*bytes,a,0,n/4); [w updateFence:fences[0]]; [w endEncoding];
                    auto r=[cb computeCommandEncoder]; [r waitForFence:fences[0]];
                    run(r,readDev,b,0,out,j*outStep,n/4); [r updateFence:fences[1]]; [r endEncoding];
                }
            } else {
                C c=[cb computeCommandEncoder];
                if(mode==Reverse) run(c,store,src,0,a,0,n/4);
                for(U j=0;j<batch;j++) {
                    if(mode==Reverse) {
                        run(c,readDev,a,0,out,j*outStep,n/4);
                        run(c,store,src,(j+1)%batch*bytes,a,0,n/4);
                    } else if(mode==Offset) {
                        run(c,store,src,j*bytes,a,256,n/4); run(c,offsetRead,a,0,out,j*outStep,n/4);
                    } else {
                        run(c,store,src,j*bytes,a,0,n/4);
                        for(U k=0;k<50;k++) run(c,step,k%2?b:a,0,k%2?a:b,0,n/4);
                        run(c,readDev,a,0,out,j*outStep,n/4);
                    }
                }
                [c endEncoding];
            }
            [cb commit]; done(cb); verify(check,mode,base,0,false,false,mode==Chain?50:0);
        }
        check.finish();
    }
    void matrix() {
        Check checks[NW][NR]={};
        for(U w=0;w<NW;w++) for(U r=0;r<NR;r++) checks[w][r]={0,n,writers[w],readers[r]};
        for(U base=0;base<rounds;base+=batch) @autoreleasepool {
            prepare(base);
            for (U w=0;w<NW;w++) for(U r=0;r<NR;r++) @autoreleasepool {
                @try { pair(Writer(w),Reader(r),base,checks[w][r]); }
                @catch(NSException *e) {
                    ++errors; printf("ERROR %s->%s size=%u base=%u %s\n",writers[w],readers[r],bytes,base,e.reason.UTF8String);
                    fflush(stdout);
                }
            }
        }
        for(auto &line:checks) for(auto &c:line) c.finish();
        for(Order mode:{Heap,Alias,Offset,Reverse,Chain}) @autoreleasepool {
            @try { extras(mode); } @catch(NSException *e) {
                ++errors; printf("ERROR %s size=%u %s\n",orders[mode],bytes,e.reason.UTF8String);
            }
        }
    }
};
int main() {
    @autoreleasepool {
        auto t=Clock::now();
        @try {
            dev=MTLCreateSystemDefaultDevice(); need(dev!=nil,@"no Metal device");
            q[0]=[dev newCommandQueue]; q[1]=[dev newCommandQueue]; event=[dev newSharedEvent];
            need(q[0]&&q[1]&&event,@"queues or event missing");
            NSError *err=nil; lib=[dev newLibraryWithSource:source options:nil error:&err]; need(lib!=nil,err.description?:@"library");
            store=pso(@"wr"); atom=pso(@"atomwr"); readDev=pso(@"rd"); readCon=pso(@"crd");
            readArg=pso(@"ard"); writeArg=pso(@"awr"); indirect=pso(@"ind"); noise=pso(@"churn");
            step=pso(@"plusone"); offsetRead=pso(@"shifted");
            vertexPipe=raster(@"vsCopy",@"dummy"); fragmentPipe=raster(@"tri",@"fsCopy");
            argW=[[lib newFunctionWithName:@"awr"] newArgumentEncoderWithBufferIndex:0];
            argR=[[lib newFunctionWithName:@"ard"] newArgumentEncoderWithBufferIndex:0];
            need(argW&&argR,@"argument encoder");
            printf("device=%s rounds=%u batch=%u\n",dev.name.UTF8String,rounds,batch); fflush(stdout);
            for(U bytes:{256u,16384u,1048576u}) @autoreleasepool {
                Suite suite(bytes); suite.matrix();
                fprintf(stderr,"size=%u elapsed=%.3fs\n",bytes,std::chrono::duration<double>(Clock::now()-t).count());
            }
        } @catch(NSException *e) {
            ++errors; fprintf(stderr,"ERROR %s\n",e.reason.UTF8String);
        }
        bool ok=!errors&&!skipped&&!totalBad;
        printf("%s words=%llu wrong=%llu errors=%u skipped=%u seconds=%.3f\n",ok?"PASS":"FAIL",
            (unsigned long long)compared,(unsigned long long)totalBad,errors,skipped,
            std::chrono::duration<double>(Clock::now()-t).count());
        return ok?0:1;
    }
}
