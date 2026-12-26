// SPDX-License-Identifier: MIT
#pragma once
#if NM_A829_NPU
void nm_npu_install(id<MTLDevice> device);
#else
static inline void nm_npu_install(id<MTLDevice>) {}
#endif
