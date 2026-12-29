// SPDX-License-Identifier: MIT
// Adjacent uploads may overlap in time. A read crossing two pages must still
// see both writers; subsequent writes must not change the earlier snapshot.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto q = [dev newCommandQueue];
        constexpr unsigned page = 4096, pages = 8, size = page * pages;
        auto src = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
        auto staging = [dev newBufferWithLength:size options:MTLResourceStorageModePrivate];
        auto dest = [dev newBufferWithLength:size*2 options:MTLResourceStorageModeShared];
        if (!q || !src || !staging || !dest) return 1;
        std::vector<uint8_t> expected(size*2, 0xa5);
        for (unsigned i = 0; i < size; ++i)
            expected[size+i] = uint8_t((i * 31) ^ (i >> 8));
        std::memcpy(src.contents, expected.data()+size, size);
        std::memset(dest.contents, 0xa5, size*2);
        auto cb = [q commandBuffer];
        auto blit = [cb blitCommandEncoder];
        for (unsigned p = 0; p < pages; ++p)
            [blit copyFromBuffer:src sourceOffset:p*page toBuffer:staging destinationOffset:p*page size:page];
        for (unsigned p = 1; p < pages; p += 2) {
            unsigned off = p * page - 64;
            [blit copyFromBuffer:staging sourceOffset:off toBuffer:dest destinationOffset:off size:128];
            std::copy_n(expected.data()+size+off, 128, expected.data()+off);
            [blit fillBuffer:staging range:NSMakeRange(off, 128) value:0x55];
            [blit fillBuffer:staging range:NSMakeRange(off+48, 32) value:0x77];
            std::fill_n(expected.data()+size+off, 128, 0x55);
            std::fill_n(expected.data()+size+off+48, 32, 0x77);
        }
        [blit copyFromBuffer:staging sourceOffset:0 toBuffer:dest destinationOffset:size size:size];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"%@", cb.error);
            return 2;
        }
        auto bad = std::mismatch(expected.begin(), expected.end(), (const uint8_t *)dest.contents);
        if (bad.first != expected.end()) {
            fprintf(stderr, "mismatch at byte %td: %u != %u\n", bad.first-expected.begin(), *bad.second, *bad.first);
            return 3;
        }
        printf("PASS page hazards: %u bytes, %u pages, RAW/WAR/WAW\n", size*2, pages);
    }
}
