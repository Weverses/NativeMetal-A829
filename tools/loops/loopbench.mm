// SPDX-License-Identifier: MIT
// Compile with build_loopbench.sh. Run in a new process for each variant.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
struct Params { uint32_t n, stride, start, length; };
enum Kind { Contiguous, Clamped, Strided, Step4, Pretest, TwoIV, BestTwo, ShortIf, Stop, Wrap4, Branch, Stride128, BoundedMul, SignedStep, TailBreak };
static const char *names[] = {"contiguous","clamped","strided","step4","pretest","twoiv","besttwo","shortif","stop","wrap4","branch","stride128","boundedmul","signedstep","tailbreak"};
static float reference(Kind kind, const float *x, const float *w, Params p, unsigned g, unsigned trips) {
    float a=-10,b=-10,s=0;
    uint32_t j=p.start;
    if(kind==Stride128) {
        for(unsigned i=g&127u;i<p.n;i+=128)if(i!=g)s+=x[i];
        return s;
    }
    for(unsigned i=0;i<trips;i++) {
        switch(kind) {
        case Contiguous: case Pretest:s+=x[g+i];break;
        case Clamped:s=std::fma(x[std::clamp(int(g+i)-int(trips/2),0,int(p.length)-1)],w[i],s);break;
        case Strided:s=std::fma(x[g+i*p.stride],w[i],s);break;
        case Step4:s+=x[g+p.start+4*i];break;
        case TwoIV:s=std::fma(x[g+p.start+i*p.stride],w[i],s);break;
        case BestTwo:{float z=x[g+i*p.stride]; b=std::max(b,std::min(a,z));a=std::max(a,z);break;}
        case ShortIf:if(x[g+i]>0)s=std::fma(x[g+i],w[i],s);break;
        case Stop:if(x[g+i]>0.98f)return s;s+=x[g+i];break;
        case Wrap4:s+=x[g+((p.start+4*i)&255)];break;
        case Branch:if(x[g+i]>0)s+=x[g+i];break;
        case Stride128:break;
        case BoundedMul:s+=x[g+((i&255u)*(p.stride&255u))];break;
        case SignedStep:s+=x[g+4*i];break;
        case TailBreak:if(x[g+j]>0.75f)return s+float(j);s+=x[g+j];j+=p.stride;break;
        }
    }
    if(kind==TailBreak)return s+float(j);
    return kind==BestTwo?a+b:s;
}
static constexpr unsigned large=2048*128, small=9*128;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLBuffer> X,W,Y;
static bool run(Kind kind,id<MTLComputePipelineState> pipe,unsigned grid,unsigned trips,bool timed) {
    Params p{trips,17,4,grid};
    if(kind==Pretest) p.n=trips-1;
    if(kind==Stride128) p.n=trips?128*trips-13:0;
    if(kind==SignedStep) p.n=4*trips-16;
    if(kind==Wrap4) p.start=0xfffffff0u;
    if(kind==Step4||kind==Wrap4)p.n=p.start+4*trips;
    unsigned reps=timed?(grid==small?32:3):1;
    memset(Y.contents,0xff,grid*4);
    std::vector<double> times;
    for(int r=0;r<(timed?9:1);r++) @autoreleasepool {
        auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        [enc setBuffer:X offset:0 atIndex:0];[enc setBuffer:W offset:0 atIndex:1];[enc setBuffer:Y offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        for(unsigned j=0;j<reps;j++)[enc dispatchThreadgroups:MTLSizeMake(grid/128,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted){
            fprintf(stderr,"FAIL %s: %s\n",names[kind],cb.error.localizedDescription.UTF8String);return false;
        }
        if(timed&&r>0) {
            double us=(cb.GPUEndTime-cb.GPUStartTime)*1e6/reps;
            if(!(us>0)){fprintf(stderr,"FAIL %s: no GPU timestamps\n",names[kind]);return false;}
            times.push_back(us);
        }
    }
    const auto *x=(const float*)X.contents,*w=(const float*)W.contents,*y=(const float*)Y.contents;
    for(unsigned i=0;i<grid;i++){
        float ref=reference(kind,x,w,p,i,trips);
        if(memcmp(&ref,y+i,sizeof(ref))){
            fprintf(stderr,"FAIL %s grid=%u n=%u lane=%u GPU=%a CPU=%a\n",names[kind],grid,trips,i,y[i],ref);
            return false;
        }
    }
    if(timed){
        std::sort(times.begin(),times.end());
        printf("PASS %-11s groups=%4u trips=%3u %9.3f us GPU\n",names[kind],grid/128,trips,(times[3]+times[4])/2);
        fflush(stdout);
    }
    return true;
}
int main(int argc,char **argv){ @autoreleasepool {
    dev=MTLCreateSystemDefaultDevice();queue=[dev newCommandQueue];NSError *error=nil;
    NSString *src=[NSString stringWithContentsOfFile:@(argc>1?argv[1]:"loops.metal") encoding:NSUTF8StringEncoding error:&error];
    auto opts=[MTLCompileOptions new]; opts.mathMode=MTLMathModeSafe;
    auto lib=src?[dev newLibraryWithSource:src options:opts error:&error]:nil;
    if(!queue||!lib){NSLog(@"FAIL setup: %@",error);return 2;}
    auto alloc=[](unsigned n){return [dev newBufferWithLength:n*4 options:MTLResourceStorageModeShared];};
    X=alloc(large+4096);W=alloc(256);Y=alloc(large);
    if(!X||!W||!Y)return 2;
    uint32_t u=17;
    for(id<MTLBuffer> buf in @[X,W]){
        auto *p=(float*)buf.contents;
        for(size_t i=0;i<buf.length/4;i++){u=u*1664525u+1013904223u;p[i]=(int(u>>9)-4194304)*0x1p-22f;}
    }
    printf("%s NM_AIR_LOOPS=%s, exact CPU reference, FP32 safe\n",dev.name.UTF8String,getenv("NM_AIR_LOOPS")?:"default");
    int bad=0;
    for(unsigned k=0;k<sizeof(names)/sizeof(names[0]);k++) @autoreleasepool {
        Kind kind=Kind(k);
        auto fn=[lib newFunctionWithName:@(names[k])];
        auto pipe=fn?[dev newComputePipelineStateWithFunction:fn error:&error]:nil;
        if(!pipe){fprintf(stderr,"FAIL %s: %s\n",names[k],error.localizedDescription.UTF8String?:"no function");++bad;continue;}
        bool ok=true;
        for(unsigned n:{0u,1u,2u,3u,4u,5u,7u,8u,9u,15u,32u,33u}){
            if(!n && (kind==Contiguous||kind==Clamped||kind==Step4||kind==Pretest||kind==TwoIV||kind==Wrap4))continue;
            if(!run(kind,pipe,128,n,false)){ok=false;break;}
        }
        if(ok)for(unsigned grid:{small,large}) if(!run(kind,pipe,grid,67,true))ok=false;
        if(!ok)++bad;
    }
    printf("%s: %d failing kernels\n",bad?"FAIL":"PASS",bad);return bad?1:0;
}}
