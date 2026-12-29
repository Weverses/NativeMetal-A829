// SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;

struct Table { uint4 data[256]; };
#define ARGS device const uint4 *x [[buffer(0)]], constant Table &t [[buffer(1)]], \
             device uint4 *out [[buffer(2)]], constant uint &n [[buffer(3)]], \
             uint i [[thread_position_in_grid]], uint group [[threadgroup_position_in_grid]]
#define BEGIN(name) kernel void name(ARGS) { uint4 a = uint4(i,i+1,i+2,i+3); for(uint k=0;k<n;k++) {
#define END } out[i]=a; }
#define STEP(value) a=(a ^ (value))+0x91e10da5u

BEGIN(uniform4)
    STEP(x[(k*5+0)&255]); STEP(x[(k*5+1)&255]); STEP(x[(k*5+2)&255]); STEP(x[(k*5+3)&255]);
END
BEGIN(varying4)
    STEP(t.data[(k*5+i+0)&255]); STEP(t.data[(k*5+i+1)&255]);
    STEP(t.data[(k*5+i+2)&255]); STEP(t.data[(k*5+i+3)&255]);
END
BEGIN(mixed)
    STEP(x[(k*5+group)&255]); STEP(x[(k*5+i)&255]);
    STEP(t.data[(k*5+group)&255]); STEP(t.data[(k*5+i)&255]);
END
BEGIN(uniform8)
    for (uint j=0;j<8;j++) { STEP(x[(k*5+j)&255]); }
END

// These are scalar uint accesses, so +4 is a legal binding. This catches
// descriptor and tail selection without relying on misaligned uint4 loads.
kernel void taps(device const uint *x [[buffer(0)]], constant Table &t [[buffer(1)]],
                 device uint4 *out [[buffer(2)]], constant uint &n [[buffer(3)]],
                 uint i [[thread_position_in_grid]]) {
    uint4 a=uint4(i,i+1,i+2,i+3);
    for(uint k=0;k<n;k++){
        uint j=(k*5&255)*4;
        uint4 v=uint4(x[j],x[j+1],x[j+2],x[j+3]);
        STEP(v);
    }
    out[i]=a;
}

// Scalar form of a convolution tail, ordinary per-lane input and a
// wave-uniform weight with 4-byte rather than 16-byte alignment.
kernel void filter_tail(device const uint *w [[buffer(0)]], device const uint *pixels [[buffer(1)]],
                        device uint4 *out [[buffer(2)]], constant uint &n [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    uint a = i;
    for(uint k=0;k<n;k++) a+=w[k]*pixels[(i+k)&1023];
    out[i]=uint4(a,a+1,a+2,a+3);
}
