#include <metal_stdlib>
using namespace metal;
struct Params { uint n, stride, start, length; };
#define ARGS device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device float *y [[buffer(2)]], constant Params &p [[buffer(3)]], uint g [[thread_position_in_grid]]
kernel void contiguous(ARGS) {
    float s=0; uint i=0;
    do {s+=x[g+i];} while(++i!=p.n);
    y[g]=s;
}
kernel void clamped(ARGS) {
    float s=0; uint i=0;
    do {s=fma(x[clamp(int(g)+int(i)-int(p.n/2),0,int(p.length)-1)],w[i],s);} while(++i!=p.n);
    y[g]=s;
}
kernel void strided(ARGS) {
    float s=0; for(uint i=0;i<p.n;i++)s=fma(x[g+i*p.stride],w[i],s);
    y[g]=s;
}
kernel void step4(ARGS) {
    float s=0; uint i=p.start;
    do {s+=x[g+i];i+=4;} while(i!=p.n);
    y[g]=s;
}
kernel void pretest(ARGS) {
    float s=0; uint i=0;
    do {s+=x[g+i];} while(i++!=p.n);
    y[g]=s;
}
kernel void twoiv(ARGS) {
    float s=0; uint i=0,j=p.start;
    do {s=fma(x[g+j],w[i],s); j+=p.stride;} while(++i!=p.n);
    y[g]=s;
}
kernel void besttwo(ARGS) {
    float a=-10,b=-10;
    for(uint i=0;i<p.n;i++) {float z=x[g+i*p.stride];b=max(b,min(a,z));a=max(a,z);}
    y[g]=a+b;
}
kernel void shortif(ARGS) {
    float s=0;
    for(uint i=0;i<p.n;i++) {float z=x[g+i]; if(z>0)s=fma(z,w[i],s);}
    y[g]=s;
}
kernel void stop(ARGS) {
    float s=0;
    for(uint i=0;i<p.n;i++) {float z=x[g+i]; if(z>0.98f)break; s+=z;}
    y[g]=s;
}
kernel void wrap4(ARGS) {
    float s=0; uint i=p.start;
    do {s+=x[g+(i&255u)]; i+=4;} while(i!=p.n);
    y[g]=s;
}
kernel void branch(ARGS) {
    float s=0;
    for(uint i=0;i<p.n;i++) {float z=x[g+i]; if(z>0) s+=z;}
    y[g]=s;
}
kernel void stride128(ARGS) {
    float s=0;
    for(uint i=g&127u;i<p.n;i+=128u)
        if(i!=g) s+=x[i];
    y[g]=s;
}
kernel void boundedmul(ARGS) {
    float s=0;
    for(uint i=0;i<p.n;i++) s+=x[g+((i&255u)*(p.stride&255u))];
    y[g]=s;
}
kernel void signedstep(ARGS) {
    float s=0;
    for(int i=-16;i<int(p.n);i+=4) s+=x[g+uint(i+16)];
    y[g]=s;
}
kernel void tailbreak(ARGS) {
    float s=0; uint j=p.start;
    for(uint i=0;i<p.n;i++) {
        float v=x[g+j];
        if(v>0.75f) {break;}
        s+=v; j+=p.stride;
    }
    y[g]=s+float(j);
}
