// SPDX-License-Identifier: MIT
// Turn Metal source into a library file with this Mac's own Metal, for tests: the command line compiler is a separate
// download from Xcode. usage: source_to_metallib source.metal out.metallib
#import <Metal/Metal.h>
#import <objc/message.h>

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3) return 2;
        NSError *err = nil;
        NSString *source = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
        id<MTLLibrary> lib = source ? [MTLCreateSystemDefaultDevice() newLibraryWithSource:source options:nil error:&err] : nil;
        const SEL save = NSSelectorFromString(@"serializeToURL:error:");   // not in the public headers
        if (lib && ![lib respondsToSelector:save]) { fprintf(stderr, "FAIL: this macOS cannot save a library\n"); return 1; }
        if (!lib || !((BOOL (*)(id, SEL, NSURL *, NSError **))objc_msgSend)(lib, save, [NSURL fileURLWithPath:@(argv[2])], &err)) {
            fprintf(stderr, "FAIL: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        return 0;
    }
}
