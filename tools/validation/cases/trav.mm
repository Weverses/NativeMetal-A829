#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
using U = uint32_t;
struct Node {
    float lo[3];
    U left;
    float hi[3];
    U right;
};
struct Ray {
    float p[4], v[4];
};
struct Result {
    U id, visits, bits, seed;
};
static NSString *src = @R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Node {packed_float3 lo;uint left;packed_float3 hi;uint right;};
struct Ray {float4 p,v;};
struct Result {uint id,visits,bits,seed;};
kernel void walk(device const Node *nodes [[buffer(0)]],device const Ray *rays [[buffer(1)]],device Result *result [[buffer(2)]],constant uint& width [[buffer(3)]],uint gid [[thread_position_in_grid]]) {
 uint seq[48],sp=1,best=0,count=0;
 uint seed=(gid%width)*0x9823f5ab ^ (gid/width)*0x19445819;
 seq[0]=1;
 float3 ro=rays[gid].p.xyz, inv=1.f/rays[gid].v.xyz;
 float t=1.e9f;
 while(sp && count<1000){
  uint at=seq[--sp]; count++;
  Node n=nodes[at];
  float3 a=(float3(n.lo)-ro)*inv,b=(float3(n.hi)-ro)*inv;
  float3 nearV=min(a,b),farV=max(a,b);
  float nearT=max(max(nearV.x,nearV.y),max(nearV.z,0.f));
  float farT=min(min(farV.x,farV.y),min(farV.z,t));
  if(nearT>farT)continue;
  if(n.left!=0){
   if(sp>45) break;
   if((at^gid)&1) {seq[sp++]=n.left;seq[sp++]=n.right;}
   else {seq[sp++]=n.right;seq[sp++]=n.left;}
  }else if(nearT<t){
   t=nearT; best=at;
   seed=(seed^(seed>>13))*0x79ec4927u+at;
  }
 }
 result[gid]={best,count,as_type<uint>(t),seed};
}
)MSL";
int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto q = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:src options:nil error:&err];
        auto ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"walk"] error:&err];
        if (!ps) {
            fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
            return 2;
        }
        const U size = 1 << 12, width = 1920, count = width * 47;
        auto buf = [dev newBufferWithLength:size * sizeof(Node) options:MTLResourceStorageModeShared];
        auto in = [dev newBufferWithLength:count * sizeof(Ray) options:MTLResourceStorageModeShared];
        auto out = [dev newBufferWithLength:count * sizeof(Result) options:MTLResourceStorageModeShared];
        if (!q || !buf || !in || !out) return 3;
        Node *ns = (Node *)buf.contents;
        ns[1] = {{-64, -64, -64}, 2, {64, 64, 64}, 3};
        for (U i = 2; i < size; i++) {
            auto &n = ns[i];
            n = ns[i / 2];
            int a = (31 - __builtin_clz(i)) % 3;
            float center = (n.lo[a] + n.hi[a]) * 0.5f;
            if (i & 1)
                n.lo[a] = center + 0.5f;
            else
                n.hi[a] = center - 0.5f;
            n.left = i * 2 < size ? 2 * i : 0;
            n.right = n.left + 1;
        }
        U s = 2147483;
        auto randv = [&]() {
            s = 1103515245u * s + 12345u;
            return (int(s >> 21) - 1024);
        };
        Ray *rs = (Ray *)in.contents;
        std::vector<Result> ref(count);
        for (U i = 0; i < count; i++) {
            Ray &r = rs[i];
            for (int j = 0; j < 3; j++) {
                r.p[j] = randv() / 8.f;
                r.v[j] = std::ldexp((randv() < 0 ? -1.f : 1.f), randv() & 3);
            }
            U seq[48], sp = 1, best = 0, it = 0, seed = (i % width) * 0x9823f5ab ^ (i / width) * 0x19445819;
            float t = 1e9f;
            seq[0] = 1;
            while (sp && it < 1000) {
                U at = seq[--sp];
                it++;
                auto &n = ns[at];
                float x = 0, y = t;
                for (U j = 0; j < 3; j++) {
                    float a = (n.lo[j] - r.p[j]) / r.v[j], b = (n.hi[j] - r.p[j]) / r.v[j];
                    x = std::max(x, std::min(a, b));
                    y = std::min(y, std::max(a, b));
                }
                if (x > y)
                    continue;
                if (n.left) {
                    seq[sp++] = ((at ^ i) & 1) ? n.left : n.right;
                    seq[sp++] = ((at ^ i) & 1) ? n.right : n.left;
                } else if (x < t) {
                    t = x;
                    best = at;
                    seed = (seed ^ (seed >> 13)) * 0x79ec4927u + at;
                }
            }
            ref[i] = {best, it, 0, seed};
            memcpy(&ref[i].bits, &t, 4);
        }
        U bad = 0, executed = 0;
        for (U group : {32, 64, 128, 256, 512, 1024}) {
            if (group > ps.maxTotalThreadsPerThreadgroup)
                continue;
            ++executed;
            memset(out.contents, 0x99, out.length);
            auto c = [q commandBuffer];
            auto e = [c computeCommandEncoder];
            [e setComputePipelineState:ps];
            [e setBuffer:buf offset:0 atIndex:0];
            [e setBuffer:in offset:0 atIndex:1];
            [e setBuffer:out offset:0 atIndex:2];
            [e setBytes:&width length:4 atIndex:3];
            [e dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
            [e endEncoding];
            [c commit];
            [c waitUntilCompleted];
            if (c.status != MTLCommandBufferStatusCompleted)
                return 2;
            U b[4] = {};
            for (U i = 0; i < count; i++)
                for (int j = 0; j < 4; j++) {
                    U a = ((U *)out.contents)[4 * i + j], z = ((U *)&ref[i])[j];
                    if (j == 2 && !(a << 1) && !(z << 1))
                        continue;
                    if (a != z) {
                        if (b[j]++ == 0)
                            printf("first #%u field=%d got=%x want=%x\n", i, j, a, z);
                        bad++;
                    }
                }
            printf("group=%u rays=%u bad hit=%u visits=%u dist=%u seed=%u\n", group, count, b[0], b[1], b[2],
                   b[3]);
            fflush(stdout);
        }
        return bad || !executed;
    }
}
