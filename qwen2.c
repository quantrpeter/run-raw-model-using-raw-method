// Qwen2 inference implemented from scratch.  See qwen2.h for the public API.
//
// Layout reminder (everything below assumes ggml-style "innermost = dims[0]"
// row layout):
//
//   token_embd.weight       : dims [n_embd, n_vocab]   row v -> token v
//   blk.L.attn_q.weight     : dims [n_embd, n_embd]    y[i] = sum_j W[j,i]*x[j]
//   blk.L.attn_k.weight     : dims [n_embd, n_kv_embd]
//   blk.L.attn_v.weight     : dims [n_embd, n_kv_embd]
//   blk.L.attn_output.weight: dims [n_embd, n_embd]
//   blk.L.ffn_gate.weight   : dims [n_embd, n_ff]
//   blk.L.ffn_up.weight     : dims [n_embd, n_ff]
//   blk.L.ffn_down.weight   : dims [n_ff, n_embd]
//   output_norm.weight      : dims [n_embd]
//   output.weight           : dims [n_embd, n_vocab]
//
// where  n_kv_embd = n_head_kv * head_dim.

#include "qwen2.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- Half / bfloat conversions --------------------------------------------

// Slow but correct IEEE-754 binary16 -> binary32 conversion (used to build
// the lookup table; the hot path uses the LUT below).
static float f16_to_f32_slow(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            // Subnormal: renormalize.
            int shift = 0;
            while (!(m & 0x400)) { m <<= 1; ++shift; }
            m &= 0x3FF;
            int32_t e32 = 1 - shift + 127 - 15;
            f = s | ((uint32_t)e32 << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((uint32_t)(e + 127 - 15) << 23) | (m << 13);
    }
    float r;
    memcpy(&r, &f, sizeof(r));
    return r;
}

static float fp16_lut[65536];
static int   fp16_lut_ready = 0;

static void init_fp16_lut(void) {
    if (fp16_lut_ready) return;
    for (uint32_t i = 0; i < 65536; ++i) fp16_lut[i] = f16_to_f32_slow((uint16_t)i);
    fp16_lut_ready = 1;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t f = (uint32_t)b << 16;
    float r;
    memcpy(&r, &f, sizeof(r));
    return r;
}

// Load element `i` of a tensor as float, regardless of its underlying type.
static inline float load_at(const gguf_tensor *t, size_t i) {
    switch (t->type) {
        case GGML_TYPE_F32:  return ((const float    *)t->data)[i];
        case GGML_TYPE_F16:  return fp16_lut[ ((const uint16_t *)t->data)[i] ];
        case GGML_TYPE_BF16: return bf16_to_f32(((const uint16_t*)t->data)[i]);
        default:             return 0.0f;
    }
}

// ---- Math primitives ------------------------------------------------------

// y = W * x + (optional bias).  W has logical shape [out_dim, in_dim] but is
// stored in GGUF as dims [in_dim, out_dim], i.e. one contiguous row of length
// `in_dim` per output.
static void matmul(float *y, const gguf_tensor *W, const float *x,
                   int in_dim, int out_dim, const float *bias) {
    const uint16_t *w16  = (const uint16_t*)W->data;
    const uint16_t *wbf  = (const uint16_t*)W->data;
    const float    *w32  = (const float   *)W->data;
    int wt = (int)W->type;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < out_dim; ++i) {
        const size_t row = (size_t)i * (size_t)in_dim;
        float s = bias ? bias[i] : 0.0f;
        if (wt == GGML_TYPE_F32) {
            const float *r = w32 + row;
            for (int j = 0; j < in_dim; ++j) s += r[j] * x[j];
        } else if (wt == GGML_TYPE_F16) {
            const uint16_t *r = w16 + row;
            for (int j = 0; j < in_dim; ++j) s += fp16_lut[r[j]] * x[j];
        } else { // BF16
            const uint16_t *r = wbf + row;
            for (int j = 0; j < in_dim; ++j) s += bf16_to_f32(r[j]) * x[j];
        }
        y[i] = s;
    }
}

// y[i] = (x[i] / sqrt(mean(x^2) + eps)) * w[i]
static void rmsnorm(float *y, const float *x, const float *w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    float scale = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
}

// In-place softmax over `n` elements, with the standard max-subtraction trick.
static void softmax(float *x, int n) {
    float m = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > m) m = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = expf(x[i] - m);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

static inline float silu(float x) { return x / (1.0f + expf(-x)); }

// Apply NeoX-style RoPE (rotated halves) to `n_heads` consecutive head_dim-
// sized vectors.  Matches HuggingFace `apply_rotary_pos_emb` and llama.cpp's
// `LLAMA_ROPE_TYPE_NORM`.
static void rope(float *v, int n_heads, int head_dim, uint32_t pos, float theta) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; ++h) {
        float *vec = v + (size_t)h * head_dim;
        for (int i = 0; i < half; ++i) {
            float inv_freq = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
            float angle = (float)pos * inv_freq;
            float c = cosf(angle), s = sinf(angle);
            float a = vec[i];
            float b = vec[i + half];
            vec[i]        = a * c - b * s;
            vec[i + half] = b * c + a * s;
        }
    }
}

// ---- Tensor-name helpers --------------------------------------------------

static const gguf_tensor *find_required(const gguf_ctx *ctx, const char *name) {
    const gguf_tensor *t = gguf_find_tensor(ctx, name);
    if (!t) {
        fprintf(stderr, "qwen2: required tensor '%s' missing\n", name);
    }
    return t;
}

// ---- Model loader ---------------------------------------------------------

qwen2_model *qwen2_load(const gguf_ctx *ctx, uint32_t n_ctx) {
    init_fp16_lut();

    // Pull Qwen2 hyperparameters out of the GGUF metadata.  Key names follow
    // the GGUF spec ("<arch>.<param>", with arch == "qwen2").
    const char *arch = NULL;
    if (gguf_get_string(ctx, "general.architecture", &arch) && arch &&
        strcmp(arch, "qwen2") != 0) {
        fprintf(stderr,
            "qwen2: warning: model architecture is '%s' (expected 'qwen2'); "
            "trying anyway, results may be wrong\n", arch);
    }

    qwen2_model *m = (qwen2_model*)calloc(1, sizeof(*m));
    if (!m) return NULL;
    qwen2_hparams *h = &m->h;

    if (!gguf_get_u32(ctx, "qwen2.embedding_length",         &h->n_embd) ||
        !gguf_get_u32(ctx, "qwen2.block_count",              &h->n_layer) ||
        !gguf_get_u32(ctx, "qwen2.attention.head_count",     &h->n_head) ||
        !gguf_get_u32(ctx, "qwen2.feed_forward_length",      &h->n_ff)) {
        fprintf(stderr, "qwen2: failed to read hparams\n");
        goto fail;
    }
    if (!gguf_get_u32(ctx, "qwen2.attention.head_count_kv",  &h->n_head_kv)) {
        h->n_head_kv = h->n_head;
    }
    if (!gguf_get_u32(ctx, "qwen2.context_length",           &h->n_ctx_train)) {
        h->n_ctx_train = 32768;
    }
    if (!gguf_get_f32(ctx, "qwen2.attention.layer_norm_rms_epsilon", &h->rms_eps)) {
        h->rms_eps = 1e-6f;
    }
    if (!gguf_get_f32(ctx, "qwen2.rope.freq_base", &h->rope_theta)) {
        h->rope_theta = 10000.0f;
    }

    h->head_dim = h->n_embd / h->n_head;
    h->n_ctx   = n_ctx ? n_ctx : 2048;

    {
        const gguf_kv *t = gguf_find_kv(ctx, "tokenizer.ggml.tokens");
        h->n_vocab = (t && t->type == GGUF_TYPE_ARRAY) ? (uint32_t)t->array_count : 0;
    }

    uint32_t tie = 0;
    h->tie_word_embeddings = false;
    if (gguf_get_u32(ctx, "qwen2.tie_word_embeddings", &tie)) {
        h->tie_word_embeddings = tie != 0;
    }

    // Per-block tensor pointers.
    m->layers = (qwen2_layer*)calloc(h->n_layer, sizeof(qwen2_layer));
    if (!m->layers) goto fail;

    char buf[128];
    m->tok_embd    = find_required(ctx, "token_embd.weight");
    m->output_norm = find_required(ctx, "output_norm.weight");
    if (!m->tok_embd || !m->output_norm) goto fail;
    m->output = gguf_find_tensor(ctx, "output.weight");
    if (!m->output) {
        // Tied embeddings: reuse tok_embd as the LM head.
        m->output = m->tok_embd;
        h->tie_word_embeddings = true;
    }

    for (uint32_t l = 0; l < h->n_layer; ++l) {
        qwen2_layer *L = &m->layers[l];
#define GET(field, fmt) do { \
    snprintf(buf, sizeof(buf), fmt, l); \
    L->field = find_required(ctx, buf); \
    if (!L->field) goto fail; \
} while (0)
#define GET_OPT(field, fmt) do { \
    snprintf(buf, sizeof(buf), fmt, l); \
    L->field = gguf_find_tensor(ctx, buf); \
} while (0)

        GET(attn_norm, "blk.%u.attn_norm.weight");
        GET(attn_q,    "blk.%u.attn_q.weight");
        GET(attn_k,    "blk.%u.attn_k.weight");
        GET(attn_v,    "blk.%u.attn_v.weight");
        GET(attn_out,  "blk.%u.attn_output.weight");
        GET(ffn_norm,  "blk.%u.ffn_norm.weight");
        GET(ffn_gate,  "blk.%u.ffn_gate.weight");
        GET(ffn_up,    "blk.%u.ffn_up.weight");
        GET(ffn_down,  "blk.%u.ffn_down.weight");
        // Qwen2 has biases on Q/K/V projections.
        GET_OPT(attn_q_b, "blk.%u.attn_q.bias");
        GET_OPT(attn_k_b, "blk.%u.attn_k.bias");
        GET_OPT(attn_v_b, "blk.%u.attn_v.bias");
#undef GET
#undef GET_OPT
    }

    // Allocate activation buffers.
    uint32_t kv_dim  = h->n_head_kv * h->head_dim;

    m->x       = (float*)calloc(h->n_embd, sizeof(float));
    m->xb      = (float*)calloc(h->n_embd, sizeof(float));
    m->xb2     = (float*)calloc(h->n_embd, sizeof(float));
    m->hb      = (float*)calloc(h->n_ff,   sizeof(float));
    m->hb2     = (float*)calloc(h->n_ff,   sizeof(float));
    m->q       = (float*)calloc((size_t)h->n_head * h->head_dim, sizeof(float));
    m->att     = (float*)calloc((size_t)h->n_head * h->n_ctx,    sizeof(float));
    m->logits  = (float*)calloc(h->n_vocab, sizeof(float));
    m->k_cache = (float*)calloc((size_t)h->n_layer * h->n_ctx * kv_dim, sizeof(float));
    m->v_cache = (float*)calloc((size_t)h->n_layer * h->n_ctx * kv_dim, sizeof(float));
    if (!m->x || !m->xb || !m->xb2 || !m->hb || !m->hb2 || !m->q || !m->att ||
        !m->logits || !m->k_cache || !m->v_cache) {
        fprintf(stderr, "qwen2: out of memory allocating activations\n");
        goto fail;
    }

    return m;

fail:
    qwen2_free(m);
    return NULL;
}

void qwen2_free(qwen2_model *m) {
    if (!m) return;
    free(m->layers);
    free(m->x); free(m->xb); free(m->xb2);
    free(m->hb); free(m->hb2);
    free(m->q); free(m->att); free(m->logits);
    free(m->k_cache); free(m->v_cache);
    free(m);
}

// ---- Forward pass ---------------------------------------------------------
//
// We dequantize 1D weights (norms / biases) on the fly into small stack
// arrays to avoid keeping per-layer caches.  They're tiny (`n_embd` or
// `kv_dim` floats) so this is fine.

static void copy_1d_f32(const gguf_tensor *t, float *out, size_t n) {
    if (t->type == GGML_TYPE_F32) {
        memcpy(out, t->data, n * sizeof(float));
    } else {
        for (size_t i = 0; i < n; ++i) out[i] = load_at(t, i);
    }
}

void qwen2_forward(qwen2_model *m, int32_t id, uint32_t pos) {
    const qwen2_hparams *h = &m->h;
    const int n_embd  = (int)h->n_embd;
    const int n_head  = (int)h->n_head;
    const int n_kv_h  = (int)h->n_head_kv;
    const int hd      = (int)h->head_dim;
    const int kv_dim  = n_kv_h * hd;
    const int q_dim   = n_head * hd;
    const int n_ff    = (int)h->n_ff;
    const int kv_grp  = n_head / n_kv_h;

    // ---- Embedding lookup -------------------------------------------------
    {
        size_t base = (size_t)id * (size_t)n_embd;
        for (int j = 0; j < n_embd; ++j) m->x[j] = load_at(m->tok_embd, base + j);
    }

    // Stack scratch for 1D weights.
    float w_norm[16384]; // > max(n_embd) = 1536, fits comfortably.
    float bias_q[16384];
    float bias_k[16384];
    float bias_v[16384];

    for (uint32_t l = 0; l < h->n_layer; ++l) {
        qwen2_layer *L = &m->layers[l];

        // ---- Attention norm ----
        copy_1d_f32(L->attn_norm, w_norm, n_embd);
        rmsnorm(m->xb, m->x, w_norm, n_embd, h->rms_eps);

        // ---- Q, K, V projections ----
        const float *bq = NULL, *bk = NULL, *bv = NULL;
        if (L->attn_q_b) { copy_1d_f32(L->attn_q_b, bias_q, q_dim);  bq = bias_q; }
        if (L->attn_k_b) { copy_1d_f32(L->attn_k_b, bias_k, kv_dim); bk = bias_k; }
        if (L->attn_v_b) { copy_1d_f32(L->attn_v_b, bias_v, kv_dim); bv = bias_v; }

        float *k_dst = m->k_cache + ((size_t)l * h->n_ctx + pos) * kv_dim;
        float *v_dst = m->v_cache + ((size_t)l * h->n_ctx + pos) * kv_dim;

        matmul(m->q,  L->attn_q, m->xb, n_embd, q_dim,  bq);
        matmul(k_dst, L->attn_k, m->xb, n_embd, kv_dim, bk);
        matmul(v_dst, L->attn_v, m->xb, n_embd, kv_dim, bv);

        // ---- RoPE on Q and (this position's) K ----
        rope(m->q,  n_head, hd, pos, h->rope_theta);
        rope(k_dst, n_kv_h, hd, pos, h->rope_theta);

        // ---- Attention with GQA + causal mask + softmax ----
        const float scale = 1.0f / sqrtf((float)hd);
        memset(m->xb2, 0, (size_t)q_dim * sizeof(float));

        #pragma omp parallel for schedule(static)
        for (int hh = 0; hh < n_head; ++hh) {
            int hkv = hh / kv_grp;
            float *q_h = m->q + (size_t)hh * hd;
            float *att = m->att + (size_t)hh * h->n_ctx;
            float *out_h = m->xb2 + (size_t)hh * hd;

            for (uint32_t t = 0; t <= pos; ++t) {
                const float *k_t = m->k_cache +
                    ((size_t)l * h->n_ctx + t) * kv_dim + (size_t)hkv * hd;
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) dot += q_h[d] * k_t[d];
                att[t] = dot * scale;
            }
            softmax(att, (int)pos + 1);
            for (uint32_t t = 0; t <= pos; ++t) {
                const float *v_t = m->v_cache +
                    ((size_t)l * h->n_ctx + t) * kv_dim + (size_t)hkv * hd;
                float a = att[t];
                for (int d = 0; d < hd; ++d) out_h[d] += a * v_t[d];
            }
        }

        // ---- Output projection + residual ----
        matmul(m->xb, L->attn_out, m->xb2, n_embd, n_embd, NULL);
        for (int j = 0; j < n_embd; ++j) m->x[j] += m->xb[j];

        // ---- FFN norm ----
        copy_1d_f32(L->ffn_norm, w_norm, n_embd);
        rmsnorm(m->xb, m->x, w_norm, n_embd, h->rms_eps);

        // ---- SwiGLU: down( silu(gate(x)) * up(x) ) ----
        matmul(m->hb,  L->ffn_gate, m->xb, n_embd, n_ff, NULL);
        matmul(m->hb2, L->ffn_up,   m->xb, n_embd, n_ff, NULL);
        for (int j = 0; j < n_ff; ++j) m->hb[j] = silu(m->hb[j]) * m->hb2[j];
        matmul(m->xb, L->ffn_down, m->hb, n_ff, n_embd, NULL);

        // ---- Residual ----
        for (int j = 0; j < n_embd; ++j) m->x[j] += m->xb[j];
    }

    // ---- Final norm + LM head ----
    copy_1d_f32(m->output_norm, w_norm, n_embd);
    rmsnorm(m->x, m->x, w_norm, n_embd, h->rms_eps);

    matmul(m->logits, m->output, m->x, n_embd, (int)h->n_vocab, NULL);
}

// ---- Sampling -------------------------------------------------------------

int32_t qwen2_sample_greedy(const qwen2_model *m) {
    int   best = 0;
    float maxv = m->logits[0];
    for (uint32_t i = 1; i < m->h.n_vocab; ++i) {
        if (m->logits[i] > maxv) { maxv = m->logits[i]; best = (int)i; }
    }
    return best;
}

// Simple xorshift64 to keep things self-contained.
static inline uint32_t rng_u32(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return (uint32_t)(x >> 32);
}
static inline float rng_f32(uint64_t *s) {
    return (rng_u32(s) >> 8) / (float)(1u << 24);
}

typedef struct { float p; int32_t id; } prob_t;
static int prob_cmp_desc(const void *a, const void *b) {
    float pa = ((const prob_t*)a)->p;
    float pb = ((const prob_t*)b)->p;
    if (pa < pb) return 1;
    if (pa > pb) return -1;
    return 0;
}

int32_t qwen2_sample(qwen2_model *m, float temperature, int top_k, float top_p,
                     uint64_t *rng_state) {
    if (temperature <= 0.0f) return qwen2_sample_greedy(m);

    int n_vocab = (int)m->h.n_vocab;

    // Temperature.
    float inv_t = 1.0f / temperature;
    for (int i = 0; i < n_vocab; ++i) m->logits[i] *= inv_t;

    // Probabilities.
    float maxv = m->logits[0];
    for (int i = 1; i < n_vocab; ++i) if (m->logits[i] > maxv) maxv = m->logits[i];
    prob_t *p = (prob_t*)malloc(sizeof(prob_t) * n_vocab);
    float sum = 0.0f;
    for (int i = 0; i < n_vocab; ++i) {
        p[i].p  = expf(m->logits[i] - maxv);
        p[i].id = i;
        sum += p[i].p;
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n_vocab; ++i) p[i].p *= inv;

    // Top-k: keep the k highest-probability candidates.
    int k = (top_k > 0 && top_k < n_vocab) ? top_k : n_vocab;
    qsort(p, n_vocab, sizeof(prob_t), prob_cmp_desc);

    // Top-p: keep the smallest prefix whose cumulative mass >= top_p.
    int n_keep = k;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        n_keep = 0;
        for (int i = 0; i < k; ++i) {
            cum += p[i].p;
            ++n_keep;
            if (cum >= top_p) break;
        }
    }

    // Renormalize and draw.
    float ksum = 0.0f;
    for (int i = 0; i < n_keep; ++i) ksum += p[i].p;
    float r = rng_f32(rng_state) * ksum;
    float acc = 0.0f;
    int32_t chosen = p[n_keep - 1].id;
    for (int i = 0; i < n_keep; ++i) {
        acc += p[i].p;
        if (r < acc) { chosen = p[i].id; break; }
    }
    free(p);
    return chosen;
}
