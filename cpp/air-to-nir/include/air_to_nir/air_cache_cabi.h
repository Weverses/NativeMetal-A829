/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Atomic on-disk binary pipeline cache for Zero-m2v Apple AIR -> A740 IR3 compiler.
 * Safe for C11, C++20, ObjC++, and Rust FFI. POSIX atomic write-temp + rename. */
#ifndef NATIVE_METAL_AIR_CACHE_CABI_H
#define NATIVE_METAL_AIR_CACHE_CABI_H

#include "air_to_nir/air_to_nir_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NM_AIR_CACHE_FORMAT_VERSION UINT32_C(19) /* Alternate buffer views and loop load counts. */
#define NM_AIR_CACHE_KEY_BYTES      UINT32_C(32)
#define NM_AIR_CACHE_KEY_HEX_LEN    UINT32_C(65) /* 64 lowercase hex chars + NUL */

typedef enum NmAirCacheStatus {
    NM_AIR_CACHE_HIT          = 0,
    NM_AIR_CACHE_MISS         = 1,
    NM_AIR_CACHE_STORED       = 2,
    NM_AIR_CACHE_ERR_INVALID  = -1,
    NM_AIR_CACHE_ERR_IO       = -2,
    NM_AIR_CACHE_ERR_CORRUPT  = -3,
    NM_AIR_CACHE_ERR_MISMATCH = -4,
    NM_AIR_CACHE_ERR_OOM      = -5,
} NmAirCacheStatus;

typedef struct NmAirCacheKey {
    uint8_t bytes[NM_AIR_CACHE_KEY_BYTES];
    char    hex[NM_AIR_CACHE_KEY_HEX_LEN];
} NmAirCacheKey;

/* Compute deterministic 256-bit cache key for a compile request (chip_id, compiler revision,
 * C ABI version, semantic compile flags, local_size_override, function name, target AIR payload
 * hash, sorted function constants, sorted linked functions, and sorted visible function tables). */
NmAirStatus nm_air_cache_compute_key(uint32_t chip_id,
                                     const NmAirCompileRequest *req,
                                     NmAirCacheKey *out_key);

/* Load and SHA-256-validate a cached IR3 shader + full A740 hardware reflection.
 * On NM_AIR_CACHE_HIT, caller owns out_shader and frees it with nm_air_shader_free(). */
NmAirCacheStatus nm_air_cache_load(const char *cache_dir,
                                   uint32_t chip_id,
                                   const NmAirCacheKey *key,
                                   NmAirCompiledShader *out_shader);

/* Load and SHA-256-validate a cached IR3 shader from a single read-only packed NMAIRPK1 file
 * (process-wide PROT_READ mmap + O(log N) binary search). */
NmAirCacheStatus nm_air_cache_load_pack(const char *pack_path,
                                        uint32_t chip_id,
                                        const NmAirCacheKey *key,
                                        NmAirCompiledShader *out_shader);

/* Load from NMAIRPK1 pack with explicit mmap control: allow_mmap != 0 permits shared PROT_READ
 * mmap (for immutable read-only bundle resources); allow_mmap == 0 always reads into a bounded
 * private buffer so writable/user-controlled override files cannot raise SIGBUS on truncation. */
NmAirCacheStatus nm_air_cache_load_pack_ex(const char *pack_path,
                                           uint32_t chip_id,
                                           const NmAirCacheKey *key,
                                           int allow_mmap,
                                           NmAirCompiledShader *out_shader);

typedef struct NmAirPackInfo {
    uint32_t programs;
    uint64_t bytes;
    char     revision[256]; /* nm_air_compiler_revision() of the driver its first program was compiled by */
} NmAirPackInfo;

/* What the pack at pack_path is, for a log line: NM_AIR_CACHE_HIT = it is for this driver version and chip,
 * NM_AIR_CACHE_ERR_MISMATCH = for others, or empty (pack_air_cache.py makes no mixed pack), NM_AIR_CACHE_MISS = there is no
 * file, otherwise it cannot be read. The loaders do not rely on this: they check every program by itself. */
NmAirCacheStatus nm_air_cache_pack_info(const char *pack_path,
                                        uint32_t chip_id,
                                        int allow_mmap,
                                        NmAirPackInfo *out_info);

/* The programs of an MTLBinaryArchive: entries of the store that a Metal program keeps in a file of its own. The file is a
 * pack (NMAIRPK1, above) whose entries follow one another without gaps. Every entry says by itself which chip and driver
 * version it is for and has its SHA-256; one for another chip or version is not found, as Metal has it for an outdated
 * archive. Such a file can come from anywhere: it is read into memory once, nothing in it is believed about sizes and
 * positions, and an entry is checked whenever it is asked for. Any number of threads may use an archive at the same time. */
typedef struct NmAirArchive NmAirArchive;

NmAirArchive *nm_air_archive_create(void);
void          nm_air_archive_destroy(NmAirArchive *archive);

/* NM_AIR_CACHE_HIT: *out_archive has what is in the file. NM_AIR_CACHE_MISS: there is no such file, NM_AIR_CACHE_ERR_IO: it
 * cannot be read or is no regular file, NM_AIR_CACHE_ERR_CORRUPT: it is no archive or was cut off. A single damaged entry does
 * not make the archive unusable; it is refused when it is asked for. */
NmAirCacheStatus nm_air_archive_open(const char *path, NmAirArchive **out_archive);

/* NM_AIR_CACHE_STORED; a program that is there already is replaced. */
NmAirCacheStatus nm_air_archive_add(NmAirArchive *archive,
                                    const NmAirCacheKey *key,
                                    const NmAirCompiledShader *shader);

/* NM_AIR_CACHE_HIT, or why the archive does not have the program. out_shader may be NULL when only the answer matters;
 * otherwise the caller frees it with nm_air_shader_free(). */
NmAirCacheStatus nm_air_archive_load(const NmAirArchive *archive,
                                     uint32_t chip_id,
                                     const NmAirCacheKey *key,
                                     NmAirCompiledShader *out_shader);

/* The bytes of the file, NM_AIR_CACHE_HIT; free() them. Only what nm_air_archive_load() can load on this chip goes into it. */
NmAirCacheStatus nm_air_archive_serialize(const NmAirArchive *archive,
                                          uint32_t chip_id,
                                          uint8_t **out_bytes,
                                          size_t *out_size);

/* Atomically persist a compiled IR3 shader + reflection to `<cache_dir>/<h01>/<h23>/<hex>.nmir3`
 * via unique temp file + POSIX atomic rename. Not flushed to storage: the loader refuses an entry whose SHA-256 does
 * not match, so one torn by a power loss is a miss. */
NmAirCacheStatus nm_air_cache_store(const char *cache_dir,
                                    const NmAirCacheKey *key,
                                    const NmAirCompiledShader *shader);

/* The same, and the entry says which program it is: it ends with nm_air_request_describe(req). */
NmAirCacheStatus nm_air_cache_store_ex(const char *cache_dir,
                                       const NmAirCacheKey *key,
                                       const NmAirCompiledShader *shader,
                                       const NmAirCompileRequest *req);

/* Which program a request asks for, as one line of JSON without the program itself:
 *   {"fn":"name","flags":N,"local_size":[x,y,z],"lib":"<hash>","code":"<hash>","fcs":[[index,type,"hex"],...]}
 * "lib" is nm_air_metallib_digest() of its library, "code" the SHA-256 of its bitcode; a request with linked or stitched
 * functions has "linked" / "stitched" too. With the same libraries at hand the request can be made again, on another machine
 * and for another driver version (tools/nm_air_build_programs.cpp). free() it. NULL: this request cannot be described. */
char *nm_air_request_describe(const NmAirCompileRequest *req);

/* Names a Metal library: SHA-256 over the names and hashes of its functions, sorted. The hash of the file itself would take
 * a second for the largest ones. */
NmAirStatus nm_air_metallib_digest(const uint8_t *metallib_bytes, size_t metallib_size, uint8_t out_digest[32]);

/* Convenience helper: check cache_dir first (unless NM_AIR_FLAG_CAPTURE_DISASM or
 * NM_AIR_FLAG_CAPTURE_NIR is set), compile via nm_air_compile() on miss, and atomically store
 * on NM_AIR_OK. Never caches Contract 7 errors. */
NmAirStatus nm_air_compile_cached(NmAirCompiler *compiler,
                                  const char *cache_dir,
                                  const NmAirCompileRequest *req,
                                  NmAirCompiledShader *out_shader,
                                  int *out_cache_hit);

/* nm_air_compile_shared(): how a result came about, as bits. */
enum NmAirSharedHow {
    NM_AIR_SHARED_JOINED       = 1u << 0, /* another thread was compiling the same request: this is a copy of its result */
    NM_AIR_SHARED_STORED       = 1u << 1, /* kept in cache_dir */
    NM_AIR_SHARED_STORE_FAILED = 1u << 2, /* could not be kept there */
    NM_AIR_SHARED_ASK_TRIM     = 1u << 3, /* call nm_air_shared_compilers_trim() after the idle time; nobody else will */
};

/* Compile with the one compiler the process has for this chip; it is made on first use. Any number of threads may call this
 * at the same time; no lock is held during a compile. `key` (nm_air_cache_compute_key) may be NULL; with it, a request that
 * another thread is compiling at this moment is not compiled again, and with `cache_dir` (may be NULL) the result is stored
 * there (nm_air_cache_store_ex) before it stops counting as running, so that an equal request finds it in one of the two
 * places at any moment. At most two programs that need hundreds of megabytes are compiled at once, small ones are not
 * limited. `out_how` (may be NULL): NmAirSharedHow. */
NmAirStatus nm_air_compile_shared(uint32_t chip_id,
                                  const NmAirCacheKey *key,
                                  const NmAirCompileRequest *req,
                                  const char *cache_dir,
                                  NmAirCompiledShader *out_shader,
                                  uint32_t *out_how);

/* What nm_air_compile_shared() has done in this process so far. most >= 2 is the proof that compiles overlapped. work_ns -
 * wall_ns is the time that saved, at most: beside others each compile is a little slower. */
typedef struct NmAirSharedStats {
    uint32_t programs; /* compiles that are over, refused programs too */
    uint32_t most;     /* the largest number that ran at the same moment; a large one counts until it has to wait */
    uint32_t joined;   /* requests that got a copy of another one's result */
    uint32_t waited;   /* large programs that waited for one of the two places */
    uint64_t work_ns;  /* the time of all compiles added up, without the waiting */
    uint64_t wall_ns;  /* the time in which at least one ran */
} NmAirSharedStats;
void nm_air_shared_stats(NmAirSharedStats *out);

/* Drop the process's compilers nobody has used for `idle_ns` nanoseconds. Returns after how many nanoseconds to call this
 * again, 0 when none is left. */
uint64_t nm_air_shared_compilers_trim(uint64_t idle_ns);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_AIR_CACHE_CABI_H */
