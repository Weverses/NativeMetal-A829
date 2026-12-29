// SPDX-License-Identifier: MIT
// Exact word references, including skipped taps, row padding and active lanes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <vector>

using U = uint32_t;
struct Params { U width, height, pitch, bias; };
enum Case { Filter, Nested, Bits, Single, Mutable, Image, Shuffle, Quad, Active, Dependent };
static const char *names[] = {"filter36","nested36","bits","single_guard","mutable_taps",
                              "image_taps","shuffle4","quad_lanes","active4","dependent"};
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;

static U reference(Case k, Params p, U x, U y, const U *a, const U *b) {
    const U n=y*p.width+x;
    if(k>=Shuffle) {
        const U lane=x&31;
        U i=n-lane+((lane*5+7)&31);
        if(k==Quad)i=(n&~3u)+((lane*3+1)&3);
        if(k==Active)i=(lane&1)?n:n-lane+((lane+2)&31);
        if(k==Dependent) {
            U j=n-lane+(((i&31)*5+7)&31);
            U next=n-lane+((lane*5+8)&31);
            return a[i]+(b[i]+a[j])+(b[next]^p.bias);
        }
        return a[i]+3*b[i]+5*(a[i]+p.bias)+7*(b[i]^p.bias);
    }
    if(k==Single)return x+3<p.width && y+3<p.height ? a[(y+3)*p.pitch+x+3] : p.bias;
    U s=(k==Bits||k==Mutable)?p.bias:0;
    for(int dy=k<=Nested?-2:-1;dy<=(k<=Nested?3:1);dy++) {
        if(k==Mutable&&dy==0)continue;
        for(int dx=-2;dx<=3;dx++){
            U u=x+dx,v=y+dy,index=v*p.pitch+u;
            bool in=u<p.width&&v<p.height;
            if(k==Image)s+=in?a[index]:p.bias;
            else if(k==Bits)s=std::rotl(s,3)^(in?a[index]:0x80000000u);
            else if(k==Mutable){if(in)s=2*s+a[index];}
            else if(in)s+=(a[index]+b[index])*(1+(dy+2)*6+dx+2);
        }
    }
    return s;
}

static bool run(Case k,id<MTLComputePipelineState> pipe,U gx,U gy,bool timed){
    U w=32*gx,h=4*gy;
    Params p{w,h,w+(k==Image?0u:7u),0x9154b719};
    U count=(h-1)*p.pitch+w;
    auto alloc=[](U words){return [dev newBufferWithLength:words*4 options:MTLResourceStorageModeShared];};
    auto X=alloc(count), Z=alloc(count), Y=alloc(w*h+4);
    if(!X||!Z||!Y)return false;
    U *x=(U *)X.contents,*z=(U *)Z.contents;
    U seed=31;
    for(U i=0;i<count;i++){
        x[i]=seed=1664525*seed+1013904223;
        z[i]=seed=1664525*seed+1013904223;
        if(k==Bits && i%5==0)x[i]=i%2?0x7fc01234:0x80000000;
    }
    id<MTLTexture> tex=nil;
    if(k==Image){
        auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                      width:w height:h mipmapped:NO];
        desc.storageMode=MTLStorageModeShared;
        desc.usage=MTLTextureUsageShaderRead;
        tex=[dev newTextureWithDescriptor:desc];
        if(!tex){fprintf(stderr,"FAIL R32Uint texture\n");return false;}
        [tex replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:x bytesPerRow:w*4];
    }
    std::vector<U> expected(w*h+4,0x5a5a5a5a);
    for(U j=0;j<h;j++)for(U i=0;i<w;i++)expected[j*w+i]=reference(k,p,i,j,x,z);
    U reps=timed?(gx*gy<=9?16:gx*gy<=72?8:2):1;
    std::vector<double> samples;
    for(U step=0;step<(timed?7:1);step++) @autoreleasepool {
        memset(Y.contents,0x5a,Y.length);
        auto cb=[queue commandBuffer];auto e=[cb computeCommandEncoder];
        [e setComputePipelineState:pipe];
        if(tex)[e setTexture:tex atIndex:0];
        else {[e setBuffer:X offset:0 atIndex:0];[e setBuffer:Z offset:0 atIndex:1];}
        [e setBuffer:Y offset:0 atIndex:2];[e setBytes:&p length:sizeof p atIndex:3];
        for(U i=0;i<reps;i++)
            [e dispatchThreadgroups:MTLSizeMake(gx,gy,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted){NSLog(@"FAIL %s: %@",names[k],cb.error);return false;}
        auto got=(U *)Y.contents;
        auto m=std::mismatch(expected.begin(),expected.end(),got);
        if(m.first!=expected.end()){
            U pos=U(m.first-expected.begin());
            fprintf(stderr,"FAIL %s %ux%u (%u,%u) got=%08x want=%08x\n",names[k],w,h,pos%w,pos/w,*m.second,*m.first);
            return false;
        }
        if(timed&&step) {
            double us=(cb.GPUEndTime-cb.GPUStartTime)*1e6/reps;
            if(!(us>0)){fprintf(stderr,"FAIL timestamps\n");return false;}
            samples.push_back(us);
        }
    }
    if(timed){
        std::sort(samples.begin(),samples.end());
        printf("PASS %-15s groups=%3u %9.3f us GPU\n",names[k],gx*gy,(samples[2]+samples[3])/2);
        fflush(stdout);
    }
    return true;
}
int main(int argc,char **argv){ @autoreleasepool {
    dev=MTLCreateSystemDefaultDevice();queue=[dev newCommandQueue]; NSError *err=nil;
    auto text=[NSString stringWithContentsOfFile:@(argc>1?argv[1]:"borders.metal") encoding:NSUTF8StringEncoding error:&err];
    auto opts=[MTLCompileOptions new];opts.mathMode=MTLMathModeSafe;
    auto lib=text?[dev newLibraryWithSource:text options:opts error:&err]:nil;
    if(!queue||!lib){NSLog(@"FAIL setup: %@",err);return 2;}
    printf("%s NM_AIR_SAMPLES=%s NM_AIR_SHUFFLE_GROUP=%s\n",dev.name.UTF8String,
           getenv("NM_AIR_SAMPLES")?:"default",getenv("NM_AIR_SHUFFLE_GROUP")?:"default");
    unsigned failures=0;
    for(U i=0;i<std::size(names);i++) @autoreleasepool {
        auto fn=[lib newFunctionWithName:@(names[i])];
        auto pipe=fn?[dev newComputePipelineStateWithFunction:fn error:&err]:nil;
        if(!pipe){NSLog(@"FAIL %s: %@",names[i],err);failures++;continue;}
        bool ok=run(Case(i),pipe,1,1,false);
        for(auto [gx,gy]:{std::pair{3,3},std::pair{8,9},std::pair{32,16}})
            if(ok)ok=run(Case(i),pipe,gx,gy,true);
        failures+=!ok;
    }
    printf("%s: %u failing kernels\n",failures?"FAIL":"PASS",failures);
    return failures?1:0;
}}
