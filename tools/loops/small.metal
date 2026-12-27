// SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;
#define K(name,T) kernel void name(device const T *x [[buffer(0)]], device uint *y [[buffer(1)]], constant uint2 &p [[buffer(2)]], uint g [[thread_position_in_grid]])
K(rgb,uchar4) { uchar3 v=x[g].rgb; y[g]=v.x*31u+v.y*61u+v.z*7u; }
kernel void gray(device uchar4 *x [[buffer(0)]], device uchar *y [[buffer(1)]], uint g [[thread_position_in_grid]]) { uchar3 v=x[g].rgb; y[g]=(v.x*31u+v.y*61u+v.z*7u)>>7; }
K(pack3,packed_uchar3) { packed_uchar3 v=x[g]; y[g]=v.x*31u+v.y*61u+v.z*7u; }
K(byte1,uchar) { y[g]=x[g+p.y]; }
K(byte2,uchar2) { uchar2 v=x[g]; y[g]=v.x+31u*v.y; }
K(byte4,uchar4) { uchar4 v=x[g]; y[g]=as_type<uint>(v); }
K(slide,uchar) { uint s=0; for(uint j=0;j<p.x;j++)s+=x[g+p.y+j]*(j+1); y[g]=s; }
K(slide4,uchar) { uint i=g+p.y; y[g]=x[i]+31u*x[i+1]+61u*x[i+2]+7u*x[i+3]; }
K(halves,ushort) { uint i=g+p.y; y[g]=x[i]+31u*x[i+1]+61u*x[i+2]+7u*x[i+3]; }
K(fp16s,half2) { y[g]=as_type<uint>(x[g]); }
K(wrbytes,uchar) { device uchar *d=(device uchar *)y+g*5+p.y;
    d[0]=x[g]; d[1]=x[g]^31; d[2]=x[g]^61; d[3]=x[g]^7; }
K(wrpair,uchar) { device uchar *d=(device uchar *)y+g*3; d[0]=x[g]; d[1]=x[g]^31; }
K(except_one,float2) {
    float2 v=x[g]; float2 sum=float2(-0.0f,0.0f);
    for(uint j=0;j<p.x;j++) if(j!=(g%p.x)) {
        float2 d=x[j]-v; float a=d.x*d.x+d.y*d.y+1.0f;
        float b=a*0.0625f+1.0f; float c=b*b+b;
        c=(c+1.0f)*0.5f; c=c*c+2.0f;
        sum+=d*(a+c);
    }
    y[2*g]=as_type<uint>(sum.x); y[2*g+1]=as_type<uint>(sum.y);
}
K(except_sfu,float2) {
    float2 sum=float2(-0.0f,0.0f);
    for(uint j=0;j<p.x;j++) if(j!=(g%p.x)) {
        float2 v=x[j]; float r=rsqrt(v.x);
        sum+=v*(r*r*r);
    }
    y[2*g]=as_type<uint>(sum.x); y[2*g+1]=as_type<uint>(sum.y);
}
K(keep_bits,uint) {
    float s=as_type<float>(x[g]);
    for(uint j=0;j<p.x;j++) if(j!=g) {
        uint t=as_type<uint>(s);
        for(uint i=0;i<4;i++)t=(t^(t>>5))+x[j]+i;
        s=as_type<float>(t);
    }
    y[g]=as_type<uint>(s);
}
#define LOCAL(name) kernel void name(device const uint *x [[buffer(0)]],device uint *y [[buffer(1)]],constant uint2 &p [[buffer(2)]],uint g [[thread_position_in_grid]],uint t [[thread_index_in_threadgroup]])
LOCAL(tile) {
    threadgroup uint a[9*128];
    for(uint j=0;j<9;j++)a[j*128+t]=x[j*128+t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s[8]={};
    for(uint i=0;i<p.x;i++) {
        uint v=a[((t&15u)+i)];
        for(uint j=0;j<8;j++)s[j]+=v*a[128+j*128+(t&31)+i];
    }
    for(uint j=0;j<8;j++)y[8*g+j]=s[j];
}
LOCAL(fill) {
    threadgroup uint a[128*32];
    for(uint i=0;i<p.x;i++)a[32*t+i]=x[g]+i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s=0;
    for(uint i=0;i<p.x;i++)s+=a[32*((t+1)&127)+i];
    y[g]=s;
}
K(row_products,uint) {
    uint stride=p.x, i=x[g];
    uint center=i*stride;
    uint prev=(i==0?0:i-1)*stride, next=(i+1)*stride;
    y[3*g]=center; y[3*g+1]=prev; y[3*g+2]=next;
}
K(small_mul,uint) {
    uint v=x[g];
    y[2*g]=((v&65535u)+17u)*((v>>16)+9u);
    y[2*g+1]=(v*3)^(v*9)^(v*31);
}
K(border_bytes,uchar) {
    uint i=4*g+1;
    y[g]=x[i]+31u*x[i+1]+61u*x[i+2]+7u*x[i+3];
}
K(skip_force,float2) {
    float2 v=x[g], total=float2(-0.0f,v.y);
    for(uint j=0;j<p.x;j++) if(j!=g) {
        float2 d=x[j]-v;
        float s=d.x*d.x+d.y*d.y;
        if(s>0.0f && s<9.0f)total+=d*(0.5f*rsqrt(s));
    }
    y[2*g]=as_type<uint>(total.x); y[2*g+1]=as_type<uint>(total.y);
}
LOCAL(tile_mixed) {
    threadgroup uint a[9*128];
    for(uint j=0;j<9;j++)a[128*j+t]=x[128*j+t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s[8]={};
    for(uint i=0;i<p.x;i++) {
        uint v=a[(t&1)+2*i];
        for(uint j=0;j<8;j++)s[j]+=v*a[(j+1)*128+(t&31)+i];
    }
    for(uint j=0;j<8;j++)y[8*g+j]=s[j];
}
struct __attribute__((packed)) Tiny { ushort w; };
struct __attribute__((packed)) Real { half w; };
kernel void readu(device const uchar *x [[buffer(0)]], device uint *y [[buffer(1)]],constant uint2 &p [[buffer(2)]],uint g [[thread_position_in_grid]]) {
    auto q=(device const Tiny *)(x+p.y+g);
    y[g]=q->w;
}
kernel void readh(device const uchar *x [[buffer(0)]], device uint *y [[buffer(1)]],constant uint2 &p [[buffer(2)]],uint g [[thread_position_in_grid]]) {
    auto q=(device const Real *)(x+p.y+g);
    y[g]=as_type<ushort>(q->w);
}
kernel void read32(device const uchar *x [[buffer(0)]],device uint *y [[buffer(1)]],uint g [[thread_position_in_grid]]) {
 uint i=4*g;
 y[g]=x[i]+31u*x[i+1]+61u*x[i+2]+7u*x[i+3];
}
