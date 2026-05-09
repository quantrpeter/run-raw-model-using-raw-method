// Minimal GGUF v3 parser.
//
// Reads the file header, KV metadata and tensor descriptor table from a
// .gguf file, mmap()s the raw tensor data block, and exposes lookup helpers
// keyed by metadata key or tensor name.
//
// Only what we need to drive a Qwen2 transformer forward pass is supported:
//   * GGUF v3 (the version produced by `convert_hf_to_gguf.py`).
//   * Scalar / string / array metadata values (no nested arrays).
//   * F32 and F16 tensor data types (1D norms stay F32, 2D weights are F16
//     when converted with --outtype f16).

#ifndef GGUF_H
#define GGUF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
} gguf_type;

typedef enum {
    GGML_TYPE_F32  = 0,
    GGML_TYPE_F16  = 1,
    GGML_TYPE_BF16 = 30,
} ggml_type;

// One key/value metadata entry. For scalars `value` points at an inline blob
// allocated inside `gguf_ctx`. For strings, `value` is a `char*` zero
// terminated string. For arrays, `array_*` describes the contents and
// `value` points to the raw element bytes (or `char**` for STRING arrays).
typedef struct {
    char *key;
    gguf_type type;

    // Scalars: inline payload up to 8 bytes lives here.
    uint8_t scalar[8];

    // STRING scalar: heap-allocated, zero terminated.
    char *string;

    // ARRAY: element type and count, plus storage:
    //   * for fixed-width scalar arrays, `array_data` is a packed buffer of
    //     `array_count` elements of `array_elem_type`.
    //   * for STRING arrays, `array_strings` is a `char**` of `array_count`
    //     zero-terminated strings (heap allocated).
    gguf_type array_elem_type;
    uint64_t  array_count;
    void     *array_data;
    char    **array_strings;
} gguf_kv;

typedef struct {
    char    *name;
    uint32_t n_dims;
    uint64_t dims[4];     // GGUF allows up to ~8, but we only need 4 for LLMs
    uint32_t type;        // ggml_type
    uint64_t offset;      // offset relative to tensor data start
    void    *data;        // mmap'd pointer into the file (filled at load)
    size_t   nbytes;      // total bytes occupied by this tensor
} gguf_tensor;

typedef struct {
    // Memory map of the whole file (kept alive for the lifetime of the ctx
    // since tensors point into it).
    void   *map;
    size_t  map_size;

    // Header.
    uint32_t version;
    uint64_t tensor_count;
    uint64_t kv_count;
    uint64_t alignment;       // tensor data alignment (KV `general.alignment`,
                              // default 32).
    uint64_t tensor_data_off; // absolute byte offset of the tensor data block.

    // Parsed metadata and tensor descriptors.
    gguf_kv     *kvs;
    gguf_tensor *tensors;
} gguf_ctx;

// Open a .gguf file, parse the header / metadata / tensor table, mmap the
// tensor data, and resolve every tensor's `data` pointer.  Returns NULL on
// failure and prints an error to stderr.
gguf_ctx *gguf_open(const char *path);

// Free everything (also munmap()s the file).
void gguf_close(gguf_ctx *ctx);

// KV lookup helpers.  Return false if the key is missing or has a type that
// can't be coerced to the requested form.
bool        gguf_get_u32   (const gguf_ctx *ctx, const char *key, uint32_t *out);
bool        gguf_get_u64   (const gguf_ctx *ctx, const char *key, uint64_t *out);
bool        gguf_get_f32   (const gguf_ctx *ctx, const char *key, float    *out);
bool        gguf_get_string(const gguf_ctx *ctx, const char *key, const char **out);
const gguf_kv *gguf_find_kv(const gguf_ctx *ctx, const char *key);

// Tensor lookup by exact name. Returns NULL if absent.
const gguf_tensor *gguf_find_tensor(const gguf_ctx *ctx, const char *name);

// Number of elements in a tensor (product of dims).
uint64_t gguf_tensor_nelements(const gguf_tensor *t);

// Human readable name for a ggml_type id.
const char *gguf_ggml_type_name(uint32_t t);

// Byte size of one element of a (non quantized) ggml type. Returns 0 for
// types we don't handle (Q*).
size_t gguf_ggml_type_size(uint32_t t);

#ifdef __cplusplus
}
#endif

#endif // GGUF_H
