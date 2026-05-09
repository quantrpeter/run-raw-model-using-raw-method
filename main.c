// CLI entry point: parse arguments, open the GGUF file, build the tokenizer
// and model, prefill the prompt, then run a token-by-token generation loop
// while streaming text to stdout.
//
// Usage: run_raw_qwen2 -m <model.gguf> [options]

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gguf.h"
#include "qwen2.h"
#include "tokenizer.h"

typedef struct {
    const char *model_path;
    const char *prompt;
    int   n_predict;
    int   n_ctx;
    float temperature;
    int   top_k;
    float top_p;
    uint64_t seed;
    int   apply_chat_template; // wrap prompt as <|im_start|>user/...<|im_end|>
} args_t;

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s -m <model.gguf> [options]\n"
        "  -m   <path>     path to GGUF model (required)\n"
        "  -p   <text>     prompt (default: \"Hello, my name is\")\n"
        "  -n   <int>      number of tokens to generate (default: 128)\n"
        "  -c   <int>      context size (default: 2048)\n"
        "  --temp <float>  temperature, <=0 = greedy (default: 0.8)\n"
        "  --top-k <int>   top-k (default: 40)\n"
        "  --top-p <float> top-p (default: 0.95)\n"
        "  --seed <uint>   RNG seed (default: time-based)\n"
        "  --chat          wrap prompt with the Qwen2 chat template\n",
        prog);
}

static bool parse_args(int argc, char **argv, args_t *a) {
    a->model_path  = NULL;
    a->prompt      = "Hello, my name is";
    a->n_predict   = 128;
    a->n_ctx       = 2048;
    a->temperature = 0.8f;
    a->top_k       = 40;
    a->top_p       = 0.95f;
    a->seed        = (uint64_t)time(NULL);
    a->apply_chat_template = 0;

    for (int i = 1; i < argc; ++i) {
        const char *s = argv[i];
        const char *next = (i + 1 < argc) ? argv[i + 1] : NULL;
        #define NEED() do { if (!next) { print_usage(argv[0]); return false; } ++i; } while (0)
        if      (!strcmp(s, "-m"))        { NEED(); a->model_path  = next; }
        else if (!strcmp(s, "-p"))        { NEED(); a->prompt      = next; }
        else if (!strcmp(s, "-n"))        { NEED(); a->n_predict   = atoi(next); }
        else if (!strcmp(s, "-c"))        { NEED(); a->n_ctx       = atoi(next); }
        else if (!strcmp(s, "--temp"))    { NEED(); a->temperature = (float)atof(next); }
        else if (!strcmp(s, "--top-k"))   { NEED(); a->top_k       = atoi(next); }
        else if (!strcmp(s, "--top-p"))   { NEED(); a->top_p       = (float)atof(next); }
        else if (!strcmp(s, "--seed"))    { NEED(); a->seed        = strtoull(next, NULL, 10); }
        else if (!strcmp(s, "--chat"))    { a->apply_chat_template = 1; }
        else if (!strcmp(s, "-h") || !strcmp(s, "--help")) { print_usage(argv[0]); exit(0); }
        else { fprintf(stderr, "unknown arg: %s\n", s); print_usage(argv[0]); return false; }
        #undef NEED
    }
    if (!a->model_path) { print_usage(argv[0]); return false; }
    return true;
}

// Wrap `prompt` in Qwen2's chat-completion template:
//   <|im_start|>user\n...\n<|im_end|>\n<|im_start|>assistant\n
// Returns a heap string the caller frees.
static char *make_chat_prompt(const char *user_prompt) {
    const char *prefix = "<|im_start|>user\n";
    const char *suffix = "<|im_end|>\n<|im_start|>assistant\n";
    size_t L = strlen(prefix) + strlen(user_prompt) + strlen(suffix) + 1;
    char *out = (char*)malloc(L);
    snprintf(out, L, "%s%s%s", prefix, user_prompt, suffix);
    return out;
}

int main(int argc, char **argv) {
    args_t args;
    if (!parse_args(argc, argv, &args)) return 1;

    // ---- Open GGUF ----
    fprintf(stderr, "loading model: %s\n", args.model_path);
    gguf_ctx *ctx = gguf_open(args.model_path);
    if (!ctx) return 1;
    fprintf(stderr, "  version=%u, tensors=%" PRIu64 ", kvs=%" PRIu64 "\n",
            ctx->version, ctx->tensor_count, ctx->kv_count);

    // ---- Tokenizer ----
    tokenizer_t *tok = tokenizer_load(ctx);
    if (!tok) { gguf_close(ctx); return 1; }
    fprintf(stderr, "  vocab=%u  bos=%d  eos=%d  merges=%u\n",
            tok->n_vocab, tok->bos_id, tok->eos_id, tok->n_merges);

    // ---- Model ----
    qwen2_model *m = qwen2_load(ctx, (uint32_t)args.n_ctx);
    if (!m) { tokenizer_free(tok); gguf_close(ctx); return 1; }
    fprintf(stderr,
        "  n_embd=%u n_layer=%u n_head=%u n_head_kv=%u head_dim=%u "
        "n_ff=%u rms_eps=%g rope_theta=%g\n",
        m->h.n_embd, m->h.n_layer, m->h.n_head, m->h.n_head_kv,
        m->h.head_dim, m->h.n_ff, m->h.rms_eps, m->h.rope_theta);

    // ---- Prompt ----
    char *prompt_buf = NULL;
    const char *prompt = args.prompt;
    if (args.apply_chat_template) {
        prompt_buf = make_chat_prompt(args.prompt);
        prompt = prompt_buf;
    }

    size_t n_in = 0;
    int32_t *in_ids = tokenizer_encode(tok, prompt, /*add_bos=*/false, &n_in);
    if (n_in == 0) {
        fprintf(stderr, "tokenizer produced 0 tokens\n");
        return 1;
    }
    if ((int)n_in >= args.n_ctx) {
        fprintf(stderr, "prompt has %zu tokens >= n_ctx=%d\n", n_in, args.n_ctx);
        return 1;
    }

    fprintf(stderr, "prompt tokens: %zu\n", n_in);
    fputs(prompt, stdout);
    fflush(stdout);

    // ---- Prefill ----
    //
    // We use a single-token decode loop for both prefill and generation.
    // It's slower than batched prefill but keeps the forward pass simple.
    uint32_t pos = 0;
    for (size_t i = 0; i < n_in; ++i) {
        qwen2_forward(m, in_ids[i], pos++);
    }

    // ---- Generate ----
    char  *outbuf = NULL;
    size_t outlen = 0, outcap = 0;
    int    n_gen  = 0;
    uint64_t rng = args.seed ? args.seed : 0x9E3779B97F4A7C15ULL;
    if (rng == 0) rng = 1;

    int32_t last_id = in_ids[n_in - 1];

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    while (n_gen < args.n_predict && pos < (uint32_t)args.n_ctx) {
        int32_t next = qwen2_sample(m, args.temperature, args.top_k, args.top_p, &rng);
        (void)last_id;
        if (tokenizer_is_eos(tok, next)) break;

        outlen = 0;
        if (outbuf) outbuf[0] = 0;
        tokenizer_decode_append(tok, next, &outbuf, &outlen, &outcap);
        if (outlen) {
            fwrite(outbuf, 1, outlen, stdout);
            fflush(stdout);
        }

        qwen2_forward(m, next, pos++);
        last_id = next;
        ++n_gen;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    fputc('\n', stdout);

    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    fprintf(stderr,
        "\ngenerated %d tokens in %.2fs (%.2f tok/s)\n",
        n_gen, sec, n_gen > 0 ? n_gen / sec : 0.0);

    free(outbuf);
    free(in_ids);
    free(prompt_buf);
    qwen2_free(m);
    tokenizer_free(tok);
    gguf_close(ctx);
    return 0;
}
