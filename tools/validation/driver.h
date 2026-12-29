#pragma once
// Test executables only. Never fall back to the installed driver.
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#import <objc/runtime.h>
#include <sys/stat.h>

@protocol OpdDevice
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
@end
static void *bundleLib;
static id<MTLDevice> localDevice() {
    const char *path = getenv("OPD_BUNDLE");
    if (!path || !*path)
        exit(12);
    setenv("NATIVE_ADRENO_METAL_FORCE_PUBLISH", "1", 1);
    NSBundle *bundle = [NSBundle bundleWithPath:@(path)];
    NSError *err = nil;
    if (![bundle loadAndReturnError:&err]) {
        NSLog(@"%@", err);
        exit(13);
    }
    bundleLib = dlopen(bundle.executablePath.fileSystemRepresentation, RTLD_NOLOAD | RTLD_LAZY);
    if (!bundleLib)
        exit(14);
    auto revision = (const char *(*)())dlsym(bundleLib, "nm_air_compiler_revision");
    auto port = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOAccelerator"));
    if (!port || !revision)
        exit(15);
    id<MTLDevice> dev = (id<MTLDevice>)[(id<OpdDevice>)[bundle.principalClass alloc] initWithAcceleratorPort:port];
    IOObjectRelease(port);
    // NMV2MetalDevice is registered at runtime. Verify its implementation, not
    // the bundle for the dynamic class (which always points at the tool).
    Class source = objc_getClass("NMV2DeviceMethods");
    if (!source || !dev || ![dev.name containsString:@"829"])
        exit(17);
    NSString *driver = [NSString stringWithUTF8String:class_getImageName(source)];
    SEL sel = @selector(newCommandQueue);
    if (class_getMethodImplementation(dev.class, sel) != class_getMethodImplementation(source, sel))
        exit(18);
    struct stat real, expected;
    if (stat(driver.fileSystemRepresentation, &real) ||
        stat(bundle.executablePath.fileSystemRepresentation, &expected) || real.st_dev != expected.st_dev ||
        real.st_ino != expected.st_ino) {
        NSLog(@"unexpected bundle %@ vs %@", driver, bundle.executablePath);
        exit(16);
    }
    fprintf(stderr, "test driver=%s compiler=%s\n", driver.fileSystemRepresentation, revision());
    return dev;
}

// Inject only in the isolated tablet builds; leave system and Mac runs untouched.
#define MTLCreateSystemDefaultDevice localDevice
