// SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;
struct Params { uint width, height, pitch, bias; };
#define K(name) kernel void name(device const uint *x [[buffer(0)]], device const uint *z [[buffer(1)]], device uint *out [[buffer(2)]], constant Params &p [[buffer(3)]], uint2 g [[thread_position_in_grid]])
#define POS (g.y*p.width + g.x)
#define ROW(f,dy) f(-2,dy) f(-1,dy) f(0,dy) f(1,dy) f(2,dy) f(3,dy)
#define SQUARE(f) ROW(f,-2) ROW(f,-1) ROW(f,0) ROW(f,1) ROW(f,2) ROW(f,3)
#define COORD(dx,dy) uint i=g.x+(dx),j=g.y+(dy);uint a=j*p.pitch+i;
#define TAP(dx,dy) {COORD(dx,dy) uint v=0; if(i<p.width && j<p.height)v=x[a]+z[a]; s+=v*uint(1+((dy)+2)*6+((dx)+2));}
K(filter36) {
    uint s=0;
    SQUARE(TAP)
    out[POS]=s;
}
#define CHAIN(dx,dy) {COORD(dx,dy) uint v=0; if(int(i)>=0 )if(i<p.width)if(int(j)>=0)if(j<p.height)v=x[a]+z[a]; s+=v*uint(1+((dy)+2)*6+((dx)+2));}
K(nested36) {
    uint s=0;
    SQUARE(CHAIN)
    out[POS]=s;
}
#define BITS(dx,dy) {COORD(dx,dy) float v=as_type<float>(0x80000000u); if(i<p.width && j<p.height)v=as_type<float>(x[a]); s=(s<<3)^(s>>29)^as_type<uint>(v);}
K(bits) {
    uint s=p.bias;
    ROW(BITS,-1) ROW(BITS,0) ROW(BITS,1)
    out[POS]=s;
}
K(single_guard) {
    uint v=p.bias;
    if(g.x+3<p.width && g.y+3<p.height)v=x[(g.y+3)*p.pitch+g.x+3];
    out[POS]=v;
}
#define UPDATE(dx,dy) {COORD(dx,dy) if(i<p.width && j<p.height) out[POS]=((out[POS]<<1)+x[a]);}
K(mutable_taps) {
    out[POS]=p.bias;
    ROW(UPDATE,-1) ROW(UPDATE,1)
}
#define PIXEL(dx,dy) {uint i=g.x+(dx),j=g.y+(dy); uint v=p.bias; if(i<p.width && j<p.height)v=img.read(uint2(i,j)).x;s+=v;}
kernel void image_taps(texture2d<uint, access::read> img [[texture(0)]],device uint *out [[buffer(2)]],
                       constant Params &p [[buffer(3)]],uint2 g [[thread_position_in_grid]]) {
    uint s=0; ROW(PIXEL,-1) ROW(PIXEL,0) ROW(PIXEL,1) out[POS]=s;
}
#define VALUE uint n=POS; uint4 v=uint4(x[n],z[n],x[n]+p.bias,z[n]^p.bias)
#define SUM(a) ((a).x + 3u*(a).y + 5u*(a).z + 7u*(a).w)
K(shuffle4) {
    VALUE;
    uint4 w=simd_shuffle(v,ushort((g.x*5+7)&31));
    out[n]=SUM(w);
}
K(quad_lanes) {
    VALUE;
    uint4 w=quad_shuffle(v,ushort((g.x*3+1)&3));
    out[n]=SUM(w);
}
K(active4) {
    VALUE;
    if(!(g.x&1)) v=simd_shuffle(v,ushort((g.x+2)&31));
    out[n]=SUM(v);
}
K(dependent) {
    VALUE;
    ushort k=ushort((g.x*5+7)&31);
    uint a=simd_shuffle(v.x,k);
    uint b=simd_shuffle(v.y+a,k);
    out[n]=a+b+simd_shuffle(v.w,ushort((k+1)&31));
}
