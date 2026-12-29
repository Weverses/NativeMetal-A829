#include <metal_stdlib>
using namespace metal;
struct Params { uint n, stride, start, length; };
#define INPUTS device const uint *x [[buffer(0)]], device uint *y [[buffer(1)]], constant Params &p [[buffer(2)]], uint g [[thread_position_in_grid]]
kernel void affine(INPUTS) {
    uint a=0;
    for(uint i=0;i<p.n;i++) a+=x[g*p.stride+i];
    y[g]=a;
}
kernel void clamped(INPUTS) {
    uint a=0;
    for(uint i=0;i<p.n;i++) a+=x[clamp(int(g)+int(i)-int(p.n/2),0,int(p.length)-1)];
    y[g]=a;
}
kernel void clamp_mul(INPUTS) {
    uint a=0;
    for(uint i=0;i<p.n;i++) a+=x[min(i+g,p.length-1)*p.stride];
    y[g]=a;
}
kernel void clamp_hi(INPUTS) {
    uint a=0;
    for(uint i=0;i<p.n;i++) a+=x[min(g*p.stride+i,p.length-1)];
    y[g]=a;
}
kernel void step3(INPUTS) {
    uint a=0;
    for(uint i=0;i<129;i+=3) a+=x[g+i]*(i^17);
    y[g]=a;
}
kernel void stepdown(INPUTS) {
    uint a=0;
    for(int i=260;i>=0;i-=5) a+=x[g+i]*(uint(i)^19);
    y[g]=a;
}
kernel void heavy(INPUTS) {
    uint a=g;
    for(uint i=0;i<128;i++){
        uint z=x[g+i];
        for(uint j=0;j<11;j++)z=(z*0x314159u)^(z>>7)^(z<<9);
        a+=z;
    }
    y[g]=a;
}
kernel void wide5(INPUTS) {
    uint a=0;
    for(uint i=0;i<128;i++) a+=x[g+i]+x[g+i+1536]*x[g+i+768]+x[g+i+2048]*x[g+i+512];
    y[g]=a;
}
kernel void scaled(INPUTS) {
    uint a=0;
    for(uint i=0;i<p.n;i++) a+=x[g+i*p.stride];
    y[g]=a;
}
kernel void adjacent(INPUTS) {
    uint a=0;
    for(uint i=0;i<p.n;i++) {
        uint j=g+i*p.stride;
        a+=x[j]+x[j+1]+x[j+2]+x[j+3];
    }
    y[g]=a;
}
kernel void stores(INPUTS) {
    for(uint i=0;i<p.n;i++)y[g*p.n+i]=x[g+i]+i;
}
kernel void scatter(INPUTS, device atomic_uint *bins [[buffer(3)]]) {
    for(uint i=0;i<p.n;i++){
        uint z=x[g+i];y[g*p.n+i]=z;
        atomic_fetch_add_explicit(bins+(z&255),1u,memory_order_relaxed);
    }
}
kernel void atomic_return(INPUTS, device atomic_uint *bins [[buffer(3)]]) {
    uint s=0;
    for(uint i=0;i<p.n;i++)s+=atomic_fetch_add_explicit(bins+g,1u,memory_order_relaxed);
    y[g]=s;
}
kernel void floatcount(INPUTS,device atomic_uint *bins [[buffer(3)]]) {
    float i=float(p.start);
    do {
        uint j=uint(i)-p.start;
        y[g*p.n+j]=uint(i)*7+g;
        atomic_fetch_add_explicit(bins+((g+j)&255),1u,memory_order_relaxed);
        i+=1.f;
    } while(i<float(p.n+p.start));
}
kernel void shared_hist(INPUTS,device atomic_uint *bins [[buffer(3)]],uint lid [[thread_index_in_threadgroup]]) {
    threadgroup uint tmp[1024];
    for(uint i=lid;i<p.n;i+=p.stride)tmp[i]=i+3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lid;i<p.n;i+=p.stride)atomic_fetch_add_explicit(bins+(i&255),tmp[i],memory_order_relaxed);
    y[g]=tmp[lid];
}
kernel void row(INPUTS) {
    int i=int(g)-int(p.start), last=i+int(p.n)-1;
    uint a=0, k=0;
    do { a+=x[clamp(i,0,int(p.length)-1)]+x[k++]; } while(i++<last);
    y[g]=a;
}
kernel void column(INPUTS) {
    int i=int(g%p.length)-int(p.start), last=i+int(p.n)-1;
    uint a=0, k=0;
    do { a+=x[clamp(i,0,int(p.length)-1)*p.stride]+x[k++]; } while(i++<last);
    y[g]=a;
}
kernel void mulbias(INPUTS) {
    uint a=0;
    for(uint i=0;i<p.n;i++) a+=x[(g%p.length+i)*p.stride];
    y[g]=a;
}
kernel void taps(INPUTS) {
    uint a=0;
    for(uint k=0;k<p.n;k++) a+=x[clamp(g*p.stride+k,p.start,p.length-1)];
    y[g]=a;
}
