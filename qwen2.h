// Qwen2 inference (token-by-token generation) implemented from scratch on
// CPU.  No third-party libraries except libc and libm.
//
// All "math" -- matmul, softmax, RoPE, RMSNorm, SwiGLU -- is hand written
// in qwen2.c.  Weights are loaded from an mmap'd GGUF file and dequantized
// on the fly during matmul (F16 / BF16) so the on-disk file is the only
// large allocation we need.

#ifndef QWEN2_H
#define QWEN2_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

// Hyperparameters extracted from GGUF metadata.
typedef struct {
    uint32_t n_vocab;
    uint32_t n_ctx;          // user-requested context size
    uint32_t n_ctx_train;    // baked-in max context (rope position cap)
    uint32_t n_embd;         // hidden size
    uint32_t n_layer;
    uint32_t n_head;         // query heads
    uint32_t n_head_kv;      // KV heads
    uint32_t head_dim;
    uint32_t n_ff;           // FFN intermediate size
    float    rms_eps;
    float    rope_theta;
    bool     tie_word_embeddings;
} qwen2_hparams;

// One transformer block's worth of tensor pointers (into the mmap'd GGUF).
typedef struct {
    const gguf_tensor *attn_norm;
    const gguf_tensor *attn_q,  *attn_q_b;
    const gguf_tensor *attn_k,  *attn_k_b;
    const gguf_tensor *attn_v,  *attn_v_b;
    const gguf_tensor *attn_out;
    const gguf_tensor *ffn_norm;
    const gguf_tensor *ffn_gate;
    const gguf_tensor *ffn_up;
    const gguf_tensor *ffn_down;
} qwen2_layer;

typedef struct {
    qwen2_hparams h;

    const gguf_tensor *tok_embd;
    const gguf_tensor *output_norm;
    const gguf_tensor *output;       // may be NULL if tied with tok_embd

    qwen2_layer *layers;             // n_layer entries

    // Persistent activation/cache buffers re-used across forward passes.
    float *x;                        // [n_embd]
    float *xb;                       // [n_embd]
    float *xb2;                      // [n_embd]
    float *hb;                       // [n_ff]
    float *hb2;                      // [n_ff]
    float *q;                        // [n_head * head_dim]
    float *att;                      // [n_head * n_ctx]
    float *logits;                   // [n_vocab]

    // KV cache: layer-major, then position-major.
    //   k_cache[l*n_ctx*kv_dim + pos*kv_dim + d]   where kv_dim = n_head_kv*head_dim.
    float *k_cache;
    float *v_cache;
} qwen2_model;

// Load weights & wire up activation buffers. `n_ctx` controls the KV cache
// size.  Returns NULL on failure.
qwen2_model *qwen2_load(const gguf_ctx *ctx, uint32_t n_ctx);
void         qwen2_free(qwen2_model *m);

// Run one decode step for token `id` at position `pos`. Writes the next
// token's logits into `m->logits` (length `n_vocab`).
void qwen2_forward(qwen2_model *m, int32_t id, uint32_t pos);

// Sampling helpers (operate on m->logits in place).
int32_t qwen2_sample_greedy(const qwen2_model *m);
int32_t qwen2_sample(qwen2_model *m, float temperature, int top_k, float top_p,
                     uint64_t *rng_state);

#ifdef __cplusplus
}
#endif

#endif // QWEN2_H
