// SPDX-License-Identifier: MIT
// Compare every output byte (including untouched gaps), then time full groups.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <vector>

using U = uint32_t;
using B = uint8_t;
enum Case { RGB, Gray, Packed, Byte1, Byte2, Byte4, Slide, Slide4, Halves, FP16, WR4, WR2,
            Except, SFU, Bits, Tile, Fill, Rows, Mul, Border, Force, Mixed, UnalignedU, UnalignedH, Read32 };
static const char *names[] = {"rgb","gray","pack3","byte1","byte2","byte4","slide","slide4","halves",
                              "fp16s","wrbytes","wrpair","except_one","except_sfu","keep_bits","tile","fill",
                              "row_products","small_mul","border_bytes","skip_force","tile_mixed","readu","readh","read32"};
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
struct Params { U n, off; };
static bool run(Case k, id<MTLComputePipelineState> pipe, U grid, Params p, U base, bool timed) {
    U size=grid*4, out=grid*4;
    switch (k) {
    case Gray: out=grid; break;
    case Packed: size=3*grid; break;
    case Byte1: size=grid+p.off; break;
    case UnalignedU: case UnalignedH: size=grid+p.off+1; break;
    case Byte2: size=2*grid; break;
    case Slide: size=grid+p.off+p.n-1; break;
    case Slide4: size=grid+p.off+3; break;
    case Halves: size=2*(grid+p.off+3); break;
    case WR4: size=grid; out=grid*5+p.off; break;
    case WR2: size=grid; out=grid*3; break;
    case Except: case SFU: case Force: size=out=grid*8; break;
    case Border: size=4*grid+1; break;
    case Rows: out=12*grid; break;
    case Mul: out=8*grid; break;
    case Mixed: case Tile: size=128*9*4; out=grid*8*4; break;
    default: break;
    }
    auto X=[dev newBufferWithLength:size+base options:MTLResourceStorageModeShared];
    auto Y=[dev newBufferWithLength:out+16 options:MTLResourceStorageModeShared];
    if(!X || !Y) return false;
    auto x=(B *)X.contents+base;
    U v=11;
    for(U i=0;i<size;i++){v=v*1664525+1013904223;x[i]=v>>24;}
    auto xf=(float *)x;
    if(k==Except||k==SFU) for(U i=0;i<grid;i++) {
        xf[2*i]=k==SFU ? float(1u<<(2*(i&3))) : float(i&1);
        xf[2*i+1]=float((i>>1)&1);
    }
    if(k==Force) for(U i=0;i<grid;i++){xf[2*i]=float(i&3);xf[2*i+1]=0;}
    if(k==Force)((U *)x)[1]=0x7fc12345; // skipped lane keeps its NaN payload
    if(k==Rows){((U*)x)[0]=0;((U*)x)[1]=UINT32_MAX;}
    if(k==Bits) { ((U*)x)[0]=p.n==1?0x7fc12345:0x80000000; ((U*)x)[1]=0x80000000; }
    std::vector<B> want(out+16,0x5a);
    auto w=(U *)want.data();
    auto a=(U *)x;
    for(U g=0;g<grid;g++) {
        U i=g+p.off, t=g&127, s=0;
        switch(k) {
        case Gray: case RGB: case Packed: {
            auto z=x+g*(k==Packed?3:4); s=z[0]*31+z[1]*61+z[2]*7;
            if(k==Gray)want[g]=s>>7;else w[g]=s;break;
        }
        case Byte1:w[g]=x[i];break;
        case UnalignedU: case UnalignedH:w[g]=x[i]+256u*x[i+1];break;
        case Byte2:w[g]=x[2*g]+31*x[2*g+1];break;
        case Byte4: case FP16:w[g]=a[g];break;
        case Slide:for(U j=0;j<p.n;j++)s+=x[i+j]*(j+1);w[g]=s;break;
        case Slide4:w[g]=x[i]+31*x[i+1]+61*x[i+2]+7*x[i+3];break;
        case Halves:{auto h=(uint16_t *)x+i;w[g]=h[0]+31*h[1]+61*h[2]+7*h[3];break;}
        case WR4: case WR2:{
            U pos=k==WR4?5*g+p.off:3*g;
            want[pos]=x[g];want[pos+1]=x[g]^31;
            if(k==WR4){want[pos+2]=x[g]^61;want[pos+3]=x[g]^7;}break;
        }
        case Except: case SFU: {
            float u=-0.0f,v=0.0f;
            for(U j=0;j<p.n;j++)if(j!=g%p.n){
                float dx=xf[2*j],dy=xf[2*j+1],scale;
                if(k==Except){
                    dx-=xf[2*g];dy-=xf[2*g+1];
                    float a=dx*dx+dy*dy+1,b=a*0.0625f+1,c=b*b+b;
                    c=(c+1)*0.5f;c=c*c+2;scale=a+c;
                }else{
                    float r=1.0f/std::sqrt(dx);scale=r*r*r;
                }
                u+=dx*scale;v+=dy*scale;
            }
            w[2*g]=std::bit_cast<U>(u);w[2*g+1]=std::bit_cast<U>(v);break;
        }
        case Bits:s=a[g]; for(U j=0;j<p.n;j++)if(j!=g)
            for(U l=0;l<4;l++)s=(s^(s>>5))+a[j]+l;
            w[g]=s;break;
        case Rows:
            w[3*g]=a[g]*p.n;w[3*g+1]=(a[g]?a[g]-1:0)*p.n;w[3*g+2]=(a[g]+1)*p.n;break;
        case Mul:
            w[2*g]=((a[g]&65535u)+17)*((a[g]>>16)+9);
            w[2*g+1]=(a[g]*3)^(a[g]*9)^(a[g]*31);break;
        case Border: case Read32:
            i=4*g+(k==Border);w[g]=x[i]+31*x[i+1]+61*x[i+2]+7*x[i+3];break;
        case Force: {
            float u=-0.0f,v=0.0f;
            for(U j=0;j<p.n;j++)if(g && j && j!=g){
                float dx=xf[2*j]-xf[2*g],q=dx*dx;
                if(q>0&&q<9)u+=dx*(0.5f/std::sqrt(q));
            }
            w[2*g]=std::bit_cast<U>(u);w[2*g+1]=g?std::bit_cast<U>(v):0x7fc12345;break;
        }
        case Mixed: case Tile:for(U j=0;j<8;j++){
            s=0;for(U l=0;l<p.n;l++)s+=a[k==Mixed?(t&1)+2*l:(t&15)+l]*a[(j+1)*128+(t&31)+l];
            w[8*g+j]=s;
        }break;
        case Fill:for(U j=0;j<p.n;j++)s+=a[g-t+((t+1)&127)]+j;w[g]=s;break;
        }
    }
    U reps=timed?(grid==9*128?16:2):1;
    std::vector<double> samples;
    for(U r=0;r<(timed?7:1);r++) @autoreleasepool {
        memset(Y.contents,0x5a,Y.length);
        auto cb=[queue commandBuffer]; auto e=[cb computeCommandEncoder];
        [e setComputePipelineState:pipe];
        [e setBuffer:X offset:base atIndex:0]; [e setBuffer:Y offset:0 atIndex:1];
        [e setBytes:&p length:sizeof p atIndex:2];
        for(U j=0;j<reps;j++)
            [e dispatchThreadgroups:MTLSizeMake(grid/128,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted){NSLog(@"FAIL %s: %@",names[k],cb.error);return false;}
        auto got=(B *)Y.contents;
        auto mismatch=std::mismatch(want.begin(),want.end(),got);
        if(mismatch.first!=want.end()){
            fprintf(stderr,"FAIL %s n=%u off=%u base=%u grid=%u byte=%td got=%02x want=%02x\n",
                    names[k],p.n,p.off,base,grid,mismatch.first-want.begin(),*mismatch.second,*mismatch.first);
            return false;
        }
        if(timed && r){
            double us=(cb.GPUEndTime-cb.GPUStartTime)*1e6/reps;
            if(!(us>0)){fprintf(stderr,"FAIL timestamps\n");return false;}
            samples.push_back(us);
        }
    }
    if(timed){
        std::sort(samples.begin(),samples.end());
        printf("PASS %-14s groups=%3u %9.3f us GPU\n",names[k],grid/128,(samples[2]+samples[3])/2);
        fflush(stdout);
    }
    return true;
}
int main(int argc,char **argv){ @autoreleasepool {
    dev=MTLCreateSystemDefaultDevice(); queue=[dev newCommandQueue];NSError *err=nil;
    auto text=[NSString stringWithContentsOfFile:@(argc>1?argv[1]:"small.metal") encoding:NSUTF8StringEncoding error:&err];
    auto opts=[MTLCompileOptions new];opts.mathMode=MTLMathModeSafe;
    auto lib=text?[dev newLibraryWithSource:text options:opts error:&err]:nil;
    if(!lib||!queue){NSLog(@"FAIL setup: %@",err);return 2;}
    printf("%s NM_AIR_SMALL=%s\n",dev.name.UTF8String,getenv("NM_AIR_SMALL")?:"default");
    unsigned fail=0;
    for(U j=0;j<sizeof(names)/sizeof(*names);j++) @autoreleasepool {
        Case k=Case(j);auto fn=[lib newFunctionWithName:@(names[j])];
        auto pipe=fn?[dev newComputePipelineStateWithFunction:fn error:&err]:nil;
        if(!pipe){NSLog(@"FAIL %s: %@",names[j],err);fail++;continue;}
        bool ok=true;
        for(U n:{1u,2u,3u,4u,5u,7u,8u,17u,31u}) @autoreleasepool {
            if(!run(k,pipe,128,{n,n%4},0,false)){ok=false;break;}
            if((k==Slide||k==Slide4||k==Packed||k==Byte1||k==Halves||k==Border||
                k==UnalignedU||k==UnalignedH||k==Read32) &&
               !run(k,pipe,128,{n,n%4},2,false)){ok=false;break;}
        }
        if(ok)for(U grid:{9*128u,512*128u})if(!run(k,pipe,grid,{31,1},0,true))ok=false;
        if(!ok)fail++;
    }
    printf("%s: %u failing kernels\n",fail?"FAIL":"PASS",fail);return fail?1:0;
}}
