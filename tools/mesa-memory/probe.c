// SPDX-License-Identifier: MIT
// Compile against the Mesa from the actual bundle. Each invocation measures just
// one pass; running them in separate processes keeps the RSS peaks independent.
#include "ir3_ra.h"
#include "ir3_shader.h"
#include "nir_builder.h"
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

static long peak(void)
{
    struct rusage r;
    if (getrusage(RUSAGE_SELF, &r) != 0)
        abort();
    return r.ru_maxrss; // Darwin: bytes
}

static int report(const char *name, long start, clock_t t)
{
    double ms = (clock() - t) * 1000.0 / CLOCKS_PER_SEC;
    long end = peak();
    printf("%s start_bytes=%ld peak_bytes=%ld cpu_ms=%.3f\n", name, start, end, ms);
    // The old tables alone need >=64 MiB here. Allow for allocator granularity.
    return end - start < 32 * 1024 * 1024 ? 0 : 1;
}

static nir_deref_instr *output(nir_builder *b, unsigned i)
{
    return nir_build_deref_cast(b, nir_imm_int64(b, 65536 + 4 * i),
                                nir_var_mem_global, glsl_uint_type(), 4);
}

// A global store cannot clobber x. A store to x[1] does require a branch
// copy, but it cannot change x[17]. Exercise both with the same reads.
static int branches(bool local)
{
    const unsigned elements = 1024;
    glsl_type_singleton_init_or_ref();
    const nir_shader_compiler_options options = {0};
    nir_builder builder = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "branches");
    nir_builder *b = &builder;
    nir_variable *x = nir_local_variable_create(b->impl, glsl_array_type(glsl_uint_type(), elements, 0), "x");
    nir_def *w = nir_iand_imm(b, nir_channel(b, nir_load_workgroup_id(b), 0), elements - 1);
    nir_deref_instr *array = nir_build_deref_var(b, x);
    for (unsigned i = 0; i < elements; ++i)
        nir_store_deref(b, nir_build_deref_array_imm(b, array, i), nir_imm_int(b, 3 * i + 1), 1);
    for (unsigned i = 0; i < 600; ++i) {
        nir_if *cond = nir_push_if(b, nir_ult(b, nir_imm_int(b, i), w));
        nir_deref_instr *dst = local ? nir_build_deref_array_imm(b, array, 1) : output(b, i + 2);
        nir_store_deref(b, dst, nir_imm_int(b, i), 1);
        nir_pop_if(b, cond);
    }
    nir_def *unknown = nir_load_deref(b, nir_build_deref_array(b, array, w));
    nir_store_deref(b, output(b, 0), unknown, 1);
    nir_intrinsic_instr *dynamic = nir_instr_as_intrinsic(nir_block_last_instr(nir_cursor_current_block(b->cursor)));
    nir_def *known = nir_load_deref(b, nir_build_deref_array_imm(b, array, 17));
    nir_store_deref(b, output(b, 1), known, 1);
    nir_intrinsic_instr *store = nir_instr_as_intrinsic(nir_block_last_instr(nir_cursor_current_block(b->cursor)));
    nir_validate_shader(b->shader, "before");
    long start = peak();
    clock_t t = clock();
    bool changed = nir_opt_copy_prop_vars(b->shader);
    int rc = report(local ? "nir-local" : "nir", start, t);
    nir_validate_shader(b->shader, "after");
    if (!changed || nir_src_is_const(dynamic->src[1]) ||
        !nir_src_is_const(store->src[1]) || nir_src_as_uint(store->src[1]) != 52)
        rc = 2;
    ralloc_free(b->shader);
    glsl_type_singleton_decref();
    return rc;
}

static void link_blocks(struct ir3_block *a, struct ir3_block *b)
{
    a->successors[0] = b;
    ir3_block_add_predecessor(b, a);
    ir3_block_link_physical(a, b);
}

// A value used only in the loop header must still be live *after* the
// body. Reverse order visits the body before it discovers that use.
static bool backedge(void)
{
    struct ir3_shader_variant *v = rzalloc(NULL, struct ir3_shader_variant);
    v->type = MESA_SHADER_COMPUTE;
    struct ir3 *ir = ir3_create(NULL, v);
    struct ir3_block *entry = ir3_block_create(ir);
    struct ir3_block *header = ir3_block_create(ir);
    struct ir3_block *body = ir3_block_create(ir);
    list_addtail(&entry->node, &ir->block_list);
    list_addtail(&header->node, &ir->block_list);
    list_addtail(&body->node, &ir->block_list);
    link_blocks(entry, header);
    link_blocks(header, body);
    link_blocks(body, header);
    struct ir3_builder b = ir3_builder_at(ir3_after_block(entry));
    struct ir3_instruction *seed = create_immed(&b, 42);
    b = ir3_builder_at(ir3_after_block(header));
    struct ir3_instruction *copy = ir3_MOV(&b, seed, TYPE_U32);
    b = ir3_builder_at(ir3_after_block(body));
    struct ir3_instruction *use = ir3_MOV(&b, copy, TYPE_U32);
    seed->ip = 0;
    copy->ip = 1;
    use->ip = 2;
    struct ir3_liveness *live = ir3_calc_liveness(ir, ir);
    ir3_liveness_index_uses(live, ir);
    bool ok = ir3_def_live_after(live, seed->dsts[0], use) &&
              !ir3_def_live_after(live, copy->dsts[0], use) &&
              !(copy->srcs[0]->flags & IR3_REG_KILL);
    ralloc_free(v);
    return ok;
}

static int liveness(void)
{
    struct ir3_shader_variant *v = rzalloc(NULL, struct ir3_shader_variant);
    v->type = MESA_SHADER_COMPUTE;
    struct ir3 *ir = ir3_create(NULL, v);
    struct ir3_block *last = NULL;
    struct ir3_instruction *value = NULL;
    const unsigned blocks = 4096, defs = 16;
    for (unsigned i = 0; i < blocks; ++i) {
        struct ir3_block *block = ir3_block_create(ir);
        list_addtail(&block->node, &ir->block_list);
        if (last)
            link_blocks(last, block);
        struct ir3_builder b = ir3_builder_at(ir3_after_block(block));
        for (unsigned j = 0; j < defs; ++j) {
            value = value ? ir3_MOV(&b, value, TYPE_U32) : create_immed(&b, 1);
            value->ip = i * defs + j;
        }
        last = block;
    }
    long start = peak();
    clock_t t = clock();
    struct ir3_liveness *live = ir3_calc_liveness(ir, ir);
    int rc = report("ir3", start, t);
    if (live->definitions_count != blocks * defs + 1 || live->block_count != blocks)
        return 2;
    // Each block's last result is used exactly once at the next block's
    // first instruction. Exercise the existing indexed use query too.
    ir3_liveness_index_uses(live, ir);
    for (unsigned n = defs; n < blocks * defs; n += defs) {
        struct ir3_register *r = live->definitions[n];
        struct ir3_instruction *use = live->definitions[n + 1]->instr;
        if (!ir3_def_live_after(live, r, r->instr) || ir3_def_live_after(live, r, use) ||
            !(use->srcs[0]->flags & IR3_REG_KILL))
            return 2;
    }
    ir3_liveness_free_uses(live);
    ralloc_free(v);
    return rc;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "nir"))
        return branches(false);
    if (argc == 2 && !strcmp(argv[1], "nir-local"))
        return branches(true);
    if (argc == 2 && !strcmp(argv[1], "ir3"))
        return backedge() ? liveness() : 2;
    fprintf(stderr, "usage: probe nir|nir-local|ir3\n");
    return 2;
}
