// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// The revision of the AIR compiler, one string: a part of the key of the disk cache (air_cache.cpp), and in the header
// of every cache file, where the load refuses another revision (NM_AIR_CACHE_ERR_MISMATCH).
//
// A build may add a tag, -DNM_AIR_BUILD_TAG=\"<12 lower-case hex digits>\": a hash of everything that can change the
// compiled output (these sources, the Mesa pin and its patches). A new tag gives a new revision, so old cache entries miss
// and are compiled again, and nobody has to remember to raise the version by hand. Without a tag the version below counts.
#ifndef AIR_TO_NIR_COMPILER_REVISION_H
#define AIR_TO_NIR_COMPILER_REVISION_H

// nm_air_compiler_revision() (air_to_nir_cabi.cpp) puts the words of the switches that are not at their default between
// the version, the Mesa pin and the suffix below. NM_AIR_COMPILER_REVISION is what it gives with every switch unset.
#ifdef NM_AIR_BUILD_TAG
#define NM_AIR_REVISION_SUFFIX "+build-" NM_AIR_BUILD_TAG
#else
#define NM_AIR_REVISION_SUFFIX ""
#endif
#define NM_AIR_COMPILER_VERSION "air-to-nir-v124"
#define NM_AIR_COMPILER_MESA "+mesa-1b7dfc3d56f45fedf0c2c76cf12c6804b3c45e49+47224+47276+47185"
#define NM_AIR_COMPILER_REVISION_BASE \
    NM_AIR_COMPILER_VERSION "-tpcap0-w128r20mw6w4i2750-a750r3-up69-aliasrt-preimm" NM_AIR_COMPILER_MESA
#define NM_AIR_COMPILER_REVISION NM_AIR_COMPILER_REVISION_BASE NM_AIR_REVISION_SUFFIX

#if defined(__cplusplus) && defined(NM_AIR_BUILD_TAG)
namespace nm_air_build_tag_check {
constexpr bool lower_hex12(const char *s) {
    int n = 0;
    for (; s[n] != '\0'; ++n) {
        const char c = s[n];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return n == 12;
}
static_assert(lower_hex12(NM_AIR_BUILD_TAG), "NM_AIR_BUILD_TAG must be 12 lower-case hex digits (sha256-12)");
} // namespace nm_air_build_tag_check
#endif

#endif
