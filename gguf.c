// GGUF v3 parser implementation.  See gguf.h for the public API.

#define _POSIX_C_SOURCE 200809L

#include "gguf.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define GGUF_MAGIC "GGUF"

// ---- Cursor over the mmap'd file ------------------------------------------
//
// The file is fully mmap'd before parsing, which keeps things simpler than
// streaming with FILE*: we just walk a `(p, end)` pair and bail out if we
// ever try to read past `end`.

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} cur_t;

static bool cur_take(cur_t *c, void *dst, size_t n) {
    if ((size_t)(c->end - c->p) < n) return false;
    memcpy(dst, c->p, n);
    c->p += n;
    return true;
}

static bool cur_skip(cur_t *c, size_t n) {
    if ((size_t)(c->end - c->p) < n) return false;
    c->p += n;
    return true;
}

static bool cur_u32(cur_t *c, uint32_t *v) { return cur_take(c, v, 4); }
static bool cur_u64(cur_t *c, uint64_t *v) { return cur_take(c, v, 8); }

// GGUF strings are u64 length followed by raw bytes (NOT zero terminated on
// disk).  Allocate a fresh buffer with a trailing NUL so callers can treat
// it as a regular C string.
static bool cur_string(cur_t *c, char **out) {
    uint64_t len;
    if (!cur_u64(c, &len)) return false;
    if ((size_t)(c->end - c->p) < len) return false;
    char *s = (char*)malloc((size_t)len + 1);
    if (!s) return false;
    if (len) memcpy(s, c->p, (size_t)len);
    s[len] = 0;
    c->p += len;
    *out = s;
    return true;
}

// ---- Type descriptor table ------------------------------------------------

size_t gguf_ggml_type_size(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32:  return 4;
        case GGML_TYPE_F16:  return 2;
        case GGML_TYPE_BF16: return 2;
        default:             return 0; // quantized types not supported here
    }
}

const char *gguf_ggml_type_name(uint32_t t) {
    switch (t) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 3:  return "Q4_1";
        case 6:  return "Q5_0";
        case 7:  return "Q5_1";
        case 8:  return "Q8_0";
        case 9:  return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 15: return "Q8_K";
        case 30: return "BF16";
        default: return "UNKNOWN";
    }
}

// Width in bytes for a fixed-size GGUF metadata scalar type.
static size_t gguf_scalar_size(gguf_type t) {
    switch (t) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:    return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:   return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64: return 8;
        default:                return 0;
    }
}

// Read one metadata value of type `t` into a freshly-allocated buffer of
// size `gguf_scalar_size(t)`.  Used for both scalar KVs and elements of
// fixed-width arrays.
static bool read_fixed_scalar(cur_t *c, gguf_type t, void *dst) {
    size_t n = gguf_scalar_size(t);
    if (!n) return false;
    return cur_take(c, dst, n);
}

// ---- Skip past a value (used when we don't care about its contents) -------

static bool skip_value(cur_t *c, gguf_type t);

static bool skip_array(cur_t *c) {
    uint32_t et;
    uint64_t n;
    if (!cur_u32(c, &et) || !cur_u64(c, &n)) return false;
    gguf_type elem = (gguf_type)et;
    if (elem == GGUF_TYPE_ARRAY) return false; // not supported
    for (uint64_t i = 0; i < n; ++i) {
        if (!skip_value(c, elem)) return false;
    }
    return true;
}

static bool skip_value(cur_t *c, gguf_type t) {
    size_t sz = gguf_scalar_size(t);
    if (sz) return cur_skip(c, sz);
    if (t == GGUF_TYPE_STRING) {
        uint64_t len;
        if (!cur_u64(c, &len)) return false;
        return cur_skip(c, (size_t)len);
    }
    if (t == GGUF_TYPE_ARRAY) return skip_array(c);
    return false;
}

// ---- KV parsing -----------------------------------------------------------

static bool parse_kv(cur_t *c, gguf_kv *kv) {
    memset(kv, 0, sizeof(*kv));
    if (!cur_string(c, &kv->key)) return false;
    uint32_t raw_t;
    if (!cur_u32(c, &raw_t)) return false;
    kv->type = (gguf_type)raw_t;

    if (kv->type == GGUF_TYPE_STRING) {
        return cur_string(c, &kv->string);
    }

    if (kv->type == GGUF_TYPE_ARRAY) {
        uint32_t et;
        uint64_t n;
        if (!cur_u32(c, &et) || !cur_u64(c, &n)) return false;
        kv->array_elem_type = (gguf_type)et;
        kv->array_count     = n;

        if (kv->array_elem_type == GGUF_TYPE_STRING) {
            kv->array_strings = (char**)calloc(n ? n : 1, sizeof(char*));
            if (!kv->array_strings) return false;
            for (uint64_t i = 0; i < n; ++i) {
                if (!cur_string(c, &kv->array_strings[i])) return false;
            }
            return true;
        }

        size_t es = gguf_scalar_size(kv->array_elem_type);
        if (!es) return false; // nested arrays / unknown
        size_t total = (size_t)n * es;
        kv->array_data = malloc(total ? total : 1);
        if (!kv->array_data) return false;
        if (total && !cur_take(c, kv->array_data, total)) return false;
        return true;
    }

    return read_fixed_scalar(c, kv->type, kv->scalar);
}

static void free_kv(gguf_kv *kv) {
    free(kv->key);
    free(kv->string);
    free(kv->array_data);
    if (kv->array_strings) {
        for (uint64_t i = 0; i < kv->array_count; ++i) free(kv->array_strings[i]);
        free(kv->array_strings);
    }
}

// ---- Public lookup helpers ------------------------------------------------

const gguf_kv *gguf_find_kv(const gguf_ctx *ctx, const char *key) {
    for (uint64_t i = 0; i < ctx->kv_count; ++i) {
        if (strcmp(ctx->kvs[i].key, key) == 0) return &ctx->kvs[i];
    }
    return NULL;
}

bool gguf_get_u32(const gguf_ctx *ctx, const char *key, uint32_t *out) {
    const gguf_kv *kv = gguf_find_kv(ctx, key);
    if (!kv) return false;
    switch (kv->type) {
        case GGUF_TYPE_UINT32: memcpy(out, kv->scalar, 4); return true;
        case GGUF_TYPE_INT32:  { int32_t v;  memcpy(&v, kv->scalar, 4); *out = (uint32_t)v; return true; }
        case GGUF_TYPE_UINT16: { uint16_t v; memcpy(&v, kv->scalar, 2); *out = v; return true; }
        case GGUF_TYPE_INT16:  { int16_t v;  memcpy(&v, kv->scalar, 2); *out = (uint32_t)(int32_t)v; return true; }
        case GGUF_TYPE_UINT8:  *out = kv->scalar[0]; return true;
        case GGUF_TYPE_INT8:   *out = (uint32_t)(int32_t)(int8_t)kv->scalar[0]; return true;
        case GGUF_TYPE_BOOL:   *out = kv->scalar[0] ? 1u : 0u; return true;
        default: return false;
    }
}

bool gguf_get_u64(const gguf_ctx *ctx, const char *key, uint64_t *out) {
    const gguf_kv *kv = gguf_find_kv(ctx, key);
    if (!kv) return false;
    switch (kv->type) {
        case GGUF_TYPE_UINT64: memcpy(out, kv->scalar, 8); return true;
        case GGUF_TYPE_INT64:  { int64_t v; memcpy(&v, kv->scalar, 8); *out = (uint64_t)v; return true; }
        default: {
            uint32_t v32;
            if (!gguf_get_u32(ctx, key, &v32)) return false;
            *out = v32;
            return true;
        }
    }
}

bool gguf_get_f32(const gguf_ctx *ctx, const char *key, float *out) {
    const gguf_kv *kv = gguf_find_kv(ctx, key);
    if (!kv) return false;
    if (kv->type == GGUF_TYPE_FLOAT32) {
        memcpy(out, kv->scalar, 4);
        return true;
    }
    if (kv->type == GGUF_TYPE_FLOAT64) {
        double d; memcpy(&d, kv->scalar, 8); *out = (float)d; return true;
    }
    return false;
}

bool gguf_get_string(const gguf_ctx *ctx, const char *key, const char **out) {
    const gguf_kv *kv = gguf_find_kv(ctx, key);
    if (!kv || kv->type != GGUF_TYPE_STRING) return false;
    *out = kv->string;
    return true;
}

const gguf_tensor *gguf_find_tensor(const gguf_ctx *ctx, const char *name) {
    for (uint64_t i = 0; i < ctx->tensor_count; ++i) {
        if (strcmp(ctx->tensors[i].name, name) == 0) return &ctx->tensors[i];
    }
    return NULL;
}

uint64_t gguf_tensor_nelements(const gguf_tensor *t) {
    uint64_t n = 1;
    for (uint32_t i = 0; i < t->n_dims; ++i) n *= t->dims[i];
    return n;
}

// ---- Open / close ---------------------------------------------------------

static uint64_t align_up(uint64_t v, uint64_t a) {
    if (a == 0) return v;
    uint64_t r = v % a;
    return r ? v + (a - r) : v;
}

gguf_ctx *gguf_open(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "gguf_open: open('%s'): %s\n", path, strerror(errno));
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        fprintf(stderr, "gguf_open: fstat: %s\n", strerror(errno));
        close(fd);
        return NULL;
    }
    void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) {
        fprintf(stderr, "gguf_open: mmap: %s\n", strerror(errno));
        return NULL;
    }

    gguf_ctx *ctx = (gguf_ctx*)calloc(1, sizeof(*ctx));
    if (!ctx) {
        munmap(map, (size_t)st.st_size);
        return NULL;
    }
    ctx->map      = map;
    ctx->map_size = (size_t)st.st_size;
    ctx->alignment = 32; // GGUF default

    cur_t c = { (const uint8_t*)map, (const uint8_t*)map + st.st_size };

    char magic[4];
    if (!cur_take(&c, magic, 4) || memcmp(magic, GGUF_MAGIC, 4) != 0) {
        fprintf(stderr, "gguf_open: not a GGUF file (bad magic)\n");
        goto fail;
    }
    if (!cur_u32(&c, &ctx->version) ||
        !cur_u64(&c, &ctx->tensor_count) ||
        !cur_u64(&c, &ctx->kv_count)) {
        fprintf(stderr, "gguf_open: short header\n");
        goto fail;
    }
    if (ctx->version != 3) {
        fprintf(stderr, "gguf_open: unsupported GGUF version %u (want v3)\n", ctx->version);
        goto fail;
    }

    ctx->kvs = (gguf_kv*)calloc(ctx->kv_count ? (size_t)ctx->kv_count : 1, sizeof(gguf_kv));
    if (!ctx->kvs) goto fail;
    for (uint64_t i = 0; i < ctx->kv_count; ++i) {
        if (!parse_kv(&c, &ctx->kvs[i])) {
            fprintf(stderr, "gguf_open: failed parsing KV #%" PRIu64 "\n", i);
            goto fail;
        }
        // GGUF spec: `general.alignment` (uint32) overrides the default.
        if (ctx->kvs[i].type == GGUF_TYPE_UINT32 &&
            strcmp(ctx->kvs[i].key, "general.alignment") == 0) {
            uint32_t a; memcpy(&a, ctx->kvs[i].scalar, 4);
            ctx->alignment = a;
        }
    }

    ctx->tensors = (gguf_tensor*)calloc(
        ctx->tensor_count ? (size_t)ctx->tensor_count : 1, sizeof(gguf_tensor));
    if (!ctx->tensors) goto fail;
    for (uint64_t i = 0; i < ctx->tensor_count; ++i) {
        gguf_tensor *t = &ctx->tensors[i];
        if (!cur_string(&c, &t->name) || !cur_u32(&c, &t->n_dims)) goto fail;
        if (t->n_dims > 4) {
            fprintf(stderr, "gguf_open: tensor '%s' has %u dims (>4)\n", t->name, t->n_dims);
            goto fail;
        }
        for (uint32_t d = 0; d < t->n_dims; ++d) {
            if (!cur_u64(&c, &t->dims[d])) goto fail;
        }
        if (!cur_u32(&c, &t->type) || !cur_u64(&c, &t->offset)) goto fail;

        size_t es = gguf_ggml_type_size(t->type);
        if (!es) {
            fprintf(stderr,
                "gguf_open: tensor '%s' has unsupported type %s (%u). "
                "Re-convert with --outtype f16 (or f32).\n",
                t->name, gguf_ggml_type_name(t->type), t->type);
            goto fail;
        }
        t->nbytes = (size_t)gguf_tensor_nelements(t) * es;
    }

    // The tensor data block starts at the next `alignment` boundary after
    // the descriptor table.
    uint64_t parsed = (uint64_t)((const uint8_t*)c.p - (const uint8_t*)map);
    ctx->tensor_data_off = align_up(parsed, ctx->alignment);

    if (ctx->tensor_data_off > ctx->map_size) {
        fprintf(stderr, "gguf_open: computed tensor data offset (%" PRIu64
                ") past EOF (%zu)\n", ctx->tensor_data_off, ctx->map_size);
        goto fail;
    }

    for (uint64_t i = 0; i < ctx->tensor_count; ++i) {
        gguf_tensor *t = &ctx->tensors[i];
        size_t abs = (size_t)(ctx->tensor_data_off + t->offset);
        if (abs + t->nbytes > ctx->map_size) {
            fprintf(stderr, "gguf_open: tensor '%s' overruns file\n", t->name);
            goto fail;
        }
        t->data = (uint8_t*)map + abs;
    }

    return ctx;

fail:
    gguf_close(ctx);
    return NULL;
}

void gguf_close(gguf_ctx *ctx) {
    if (!ctx) return;
    if (ctx->kvs) {
        for (uint64_t i = 0; i < ctx->kv_count; ++i) free_kv(&ctx->kvs[i]);
        free(ctx->kvs);
    }
    if (ctx->tensors) {
        for (uint64_t i = 0; i < ctx->tensor_count; ++i) free(ctx->tensors[i].name);
        free(ctx->tensors);
    }
    if (ctx->map && ctx->map != MAP_FAILED) munmap(ctx->map, ctx->map_size);
    free(ctx);
}
