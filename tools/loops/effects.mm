// SPDX-License-Identifier: MIT
// Integer reference for address, write and atomic tests; no dependency on FMA rounding.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

enum Case { Affine, Clamp, ClampMul, ClampHi, Step3, Down, Heavy, Wide, Scaled, Adjacent,
            Stores, Scatter, Used, FloatCount, Shared, Row, Column, Bias, Taps };
static const char *names[] = {"affine","clamped","clamp_mul","clamp_hi","step3","stepdown","heavy","wide5",
    "scaled","adjacent","stores","scatter","atomic_return","floatcount","shared_hist","row","column","mulbias","taps"};
using U = uint32_t;
struct Params { U n, stride, start, length; };
using Buffer = id<MTLBuffer>;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static Buffer X, Y, Bins;
constexpr U maxGrid=512*128, maxTrips=67;

static bool check(Case k, Params p, U grid, U reps) {
    auto x=(const U *)X.contents, y=(const U *)Y.contents, bins=(const U *)Bins.contents;
    auto mismatch=[&](const char *where,U i,U got,U want) {
        fprintf(stderr,"FAIL %s grid=%u n=%u %s[%u]=%08x want %08x\n",names[k],grid,p.n,where,i,got,want);
        return false;
    };
    std::vector<U> expected(std::max(grid,256u));
    for(U g=0;g<grid;++g) {
        U s=0;
        if(k==Heavy) s=g;
        if(k==Shared) {
            s=(g&127)+3;
            for(U i=g&127;i<p.n;i+=128)expected[i&255]+=(i+3)*reps;
        }
        if(k==Used)expected[g]=reps*p.n;
        const U iters=k==Shared?0:k==Step3?43:k==Down?53:(k==Heavy||k==Wide)?128:p.n;
        for(U i=0;i<iters;i++) {
            switch(k) {
            case Affine: s+=x[g*p.stride+i];break;
            case Clamp: s+=x[std::clamp(int(g+i)-int(p.n/2),0,int(p.length)-1)];break;
            case ClampMul: s+=x[std::min(g+i,p.length-1)*p.stride];break;
            case ClampHi: s+=x[std::min(g*p.stride+i,p.length-1)];break;
            case Step3: s+=x[g+3*i]*((3*i)^17u);break;
            case Down: s+=x[g+260-5*i]*((260-5*i)^19u);break;
            case Heavy: {
                U z=x[g+i];
                for(int j=0;j<11;j++)z=(z*0x314159u)^(z>>7)^(z<<9);
                s+=z;break;
            }
            case Wide: s+=x[g+i]+x[g+i+1536]*x[g+i+768]+x[g+i+2048]*x[g+i+512];break;
            case Scaled: s+=x[g+i*p.stride];break;
            case Adjacent: for(U j=0;j<4;j++)s+=x[g+i*p.stride+j];break;
            case Stores: case Scatter: case FloatCount: {
                U pos=g*p.n+i, z=x[g+i];
                U want=k==Stores?z+i:k==Scatter?z:(p.start+i)*7+g;
                if(y[pos]!=want)return mismatch("output",pos,y[pos],want);
                if(k==Scatter)expected[z&255]+=reps;
                if(k==FloatCount)expected[(g+i)&255]+=reps;
                break;
            }
            case Used:s+=(reps-1)*p.n+i;break;
            case Shared:break;
            case Row: case Column: {
                U j=std::clamp(int((g%p.length)+i)-int(p.start),0,int(p.length)-1);
                s+=x[j*(k==Row?1:p.stride)]+x[i];break;
            }
            case Bias: s+=x[(g%p.length+i)*p.stride];break;
            case Taps: s+=x[std::clamp(g*p.stride+i,p.start,p.length-1)];break;
            }
        }
        if(k!=Stores&&k!=Scatter&&k!=FloatCount&&y[g]!=s)return mismatch("output",g,y[g],s);
    }
    for(U i=0;i<expected.size();i++)
        if(bins[i]!=expected[i])return mismatch("bins",i,bins[i],expected[i]);
    return true;
}

static bool run(Case k,id<MTLComputePipelineState> pipe,U grid,U n,bool timed) {
    Params p{n,3,n/2,grid};
    if(k==Shared){p.n=timed?513:129;p.stride=128;}
    if(k==Taps||k==ClampHi)p.length=grid*p.stride;
    U reps=timed?(grid==128*9?16:2):1;
    const U words=grid*((k==Stores||k==Scatter||k==FloatCount)?p.n:1);
    std::vector<double> samples;
    for(unsigned r=0;r<(timed?7u:1u);r++) @autoreleasepool {
        memset(Y.contents,0x5a,words*4);
        memset(Bins.contents,0,Bins.length);
        auto cb=[queue commandBuffer];auto en=[cb computeCommandEncoder];
        [en setComputePipelineState:pipe];
        [en setBuffer:X offset:0 atIndex:0];[en setBuffer:Y offset:0 atIndex:1];
        [en setBytes:&p length:sizeof p atIndex:2];[en setBuffer:Bins offset:0 atIndex:3];
        for(U j=0;j<reps;j++)
            [en dispatchThreadgroups:MTLSizeMake(grid/128,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [en endEncoding];[cb commit];[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted){NSLog(@"FAIL command: %@",cb.error);return false;}
        if(timed&&r){
            double us=(cb.GPUEndTime-cb.GPUStartTime)*1e6/reps;
            if(!(us>0)){fprintf(stderr,"FAIL timestamps\n");return false;}
            samples.push_back(us);
        }
    }
    if(!check(k,p,grid,reps))return false;
    if(timed){
        std::sort(samples.begin(),samples.end());
        printf("PASS %-14s groups=%3u %9.3f us GPU\n",names[k],grid/128,(samples[2]+samples[3])/2);
        fflush(stdout);
    }
    return true;
}

int main(int argc,char **argv) { @autoreleasepool {
    dev=MTLCreateSystemDefaultDevice(); queue=[dev newCommandQueue]; NSError *err=nil;
    NSString *source=[NSString stringWithContentsOfFile:@(argc>1?argv[1]:"effects.metal") encoding:NSUTF8StringEncoding error:&err];
    auto opts=[MTLCompileOptions new]; opts.mathMode=MTLMathModeSafe;
    auto lib=source?[dev newLibraryWithSource:source options:opts error:&err]:nil;
    if(!queue||!lib){NSLog(@"FAIL setup: %@",err);return 2;}
    auto alloc=[](U count){return [dev newBufferWithLength:count*4 options:MTLResourceStorageModeShared];};
    X=alloc(3*maxGrid+4096); Y=alloc(maxGrid*maxTrips); Bins=alloc(maxGrid);
    if(!X||!Y||!Bins)return 2;
    U v=11;for(U i=0;i<X.length/4;i++){v=v*1664525+1013904223;((U*)X.contents)[i]=v;}
    printf("%s NM_AIR_LOOPS3=%s\n",dev.name.UTF8String,getenv("NM_AIR_LOOPS3")?:"default");
    int failures=0;
    for(U j=0;j<sizeof(names)/sizeof(names[0]);j++) @autoreleasepool {
        auto fn=[lib newFunctionWithName:@(names[j])];
        auto pipe=fn?[dev newComputePipelineStateWithFunction:fn error:&err]:nil;
        if(!pipe){NSLog(@"FAIL %s: %@",names[j],err);++failures;continue;}
        Case k=Case(j);bool ok=true;
        for(U n:{1u,2u,3u,4u,5u,8u,9u,16u,17u}){
            if(!run(k,pipe,128,n,false)){ok=false;break;}
            if(k==Shared||k==Heavy||k==Wide||k==Down||k==Step3)break;
        }
        if(ok)for(U g:{9u*128,maxGrid})if(!run(k,pipe,g,maxTrips,true))ok=false;
        if(!ok)++failures;
    }
    printf("%s: %d failing kernels\n",failures?"FAIL":"PASS",failures);
    return failures?1:0;
}}
