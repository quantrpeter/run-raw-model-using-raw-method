# run-raw-model-using-raw-method

A from-scratch CPU implementation of the
[DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
(Qwen2 architecture) transformer in plain C, with **no third-party
inference library** in the hot path. We don't link against `llama.cpp`,
`ggml`, PyTorch, ONNX, or anything similar — just libc and libm.

The companion project [`../run-raw-model`](../run-raw-model) is the same
idea but uses `llama.cpp` to do the heavy lifting. This one re-implements
every layer ourselves so you can read the entire transformer end-to-end
in ~1 000 lines of C.

```text
prompt
   │
   ▼
[tokenizer.c]  byte-level BPE  (regex pre-tokenize → merge greedily)
   │   ids
   ▼
[qwen2.c]   for each token:
     embed →┐
            ▼
   ┌──────────────────────────────────────────────┐
   │  for L in 0..27:                             │
   │    rmsnorm                                    │
   │    Q,K,V proj  (matmul + bias)                │
   │    rope (rotate-halves, theta=10 000)         │
   │    GQA attention (12 q-heads, 2 kv-heads)     │
   │    softmax(Q·K^T / √d)                        │
   │    output proj + residual                     │
   │    rmsnorm                                    │
   │    SwiGLU FFN (gate × up → silu → down)       │
   │    residual                                   │
   └──────────────────────────────────────────────┘
            │
   final rmsnorm + LM head (matmul over n_vocab)
            │  logits
            ▼
[qwen2.c]   sample (greedy / temp + top-k + top-p)
            │  next id
            ▼
[tokenizer.c]  detokenize → bytes → stdout
```

## Files

```text
.
├── Makefile          # cc -O3 -fopenmp ...
├── README.md
├── gguf.h / gguf.c   # mmap a .gguf, parse header / KVs / tensor table
├── tokenizer.h / .c  # GPT-2/Qwen2 byte-level BPE encode + decode
├── qwen2.h / .c      # Qwen2 model loader + forward pass + sampler
└── main.c            # CLI driver (parse args → load → prefill → generate)
```

## Prerequisites

- A C11 compiler (`clang` on macOS, `gcc` elsewhere).
- A GGUF file produced from the original Hugging Face checkpoint **with
  `--outtype f16` or `f32`**. We don't implement Q*-style quantization
  (`Q4_K`, `Q6_K`, …) so a quantized GGUF will be rejected with a clear
  error message.
- ~4 GB of free RAM for the F16 weights + KV cache.
- Optional: `brew install libomp` on macOS for ~N-cores speedup. On Linux
  `gcc` already ships OpenMP.

The simplest source of a usable GGUF is the sibling project, which has a
`make convert` target:

```bash
cd ../run-raw-model
make convert OUTTYPE=f16    # produces ../run-raw-model/R1-Distill-1.5B.gguf
```

The Makefile here defaults to that exact path.

## Quick start

```bash
make build                                     # compile
make run                                       # ./run_raw_qwen2 ... defaults
make run PROMPT="Why is the sky blue?" TEMP=0  # greedy sampling
```

Or call the binary directly:

```bash
./run_raw_qwen2 \
    -m ../run-raw-model/R1-Distill-1.5B.gguf \
    -p "The capital of France is" \
    -n 128 \
    --temp 0
```

The first run will print model metadata to stderr followed by the
prompt and generated text to stdout, then a `tok/s` line at the end.

## CLI reference

```text
Usage: run_raw_qwen2 -m <model.gguf> [options]
  -m   <path>     path to GGUF model (required)
  -p   <text>     prompt (default: "Hello, my name is")
  -n   <int>      number of tokens to generate (default: 128)
  -c   <int>      context size (default: 2048)
  --temp <float>  temperature, <=0 = greedy (default: 0.8)
  --top-k <int>   top-k (default: 40)
  --top-p <float> top-p (default: 0.95)
  --seed <uint>   RNG seed (default: time-based)
  --chat          wrap prompt with the Qwen2 chat template
                  (<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n)
```

## How it works (slightly more detail)

### 1. GGUF parsing (`gguf.c`)

GGUF is a self-describing single-file format produced by `convert_hf_to_gguf.py`.
We `mmap()` the whole file once and never copy weight data; tensors expose
a `data` pointer that lives inside the mapping for the rest of the run.

The parser walks three sections:

- **Header**: 4-byte magic `"GGUF"`, version (must be 3), tensor count, KV
  count.
- **KV metadata**: an array of `(string key, type, value)` triples.
  Strings, ints, floats, bools, plus arrays of any of those. Used both
  for hyperparameters (`qwen2.embedding_length`, `qwen2.block_count`, …)
  and for the tokenizer (`tokenizer.ggml.tokens`,
  `tokenizer.ggml.merges`, `tokenizer.ggml.bos_token_id`, …).
- **Tensor descriptors**: name, ndims, dims, dtype, byte offset.
  Tensor data starts at the next `general.alignment`-aligned offset
  past the descriptor table (default alignment = 32 bytes).

We support `F32`, `F16` and `BF16` as tensor dtypes — anything else is
rejected at load time with an error.

### 2. Tokenizer (`tokenizer.c`)

Qwen2 uses GPT-2-family byte-level BPE. Encoding has three stages:

1. **Byte-to-Unicode remap.** Each input byte 0..255 becomes a single
   printable Unicode codepoint. Bytes that print fine in ASCII map to
   themselves; everything else is shifted into U+0100..U+02FF. This
   keeps BPE merges working purely in printable space.

2. **Pre-tokenization.** Split the remapped text into chunks using the
   GPT-4 regex (the same one Qwen-Tokenizer ships with):

   ```
   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+
   | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+
   | \s+(?!\S) | \s+
   ```

   We re-implement this by hand (no PCRE / POSIX regex) by classifying
   each codepoint as letter / digit / space / newline / other and
   greedily matching alternatives top-to-bottom.

3. **BPE merges.** Inside each chunk we keep a doubly-linked list of
   "symbols" (initially one per codepoint), repeatedly find the
   adjacent pair with the lowest merge rank, and combine it. Final
   symbols are looked up in the vocab to get token ids.

Special / control tokens (`<|im_start|>`, `<|endoftext|>`, …) are
detected by a longest-prefix scan before falling back into BPE, and are
emitted verbatim during decoding instead of being byte-decoded.

### 3. Forward pass (`qwen2.c`)

For each generated token we:

1. **Embed** by indexing row `id` of `token_embd.weight` (shape
   `[n_embd × n_vocab]`).
2. For each of the 28 transformer blocks:
   - **RMSNorm**: `y = x * w / sqrt(mean(x²) + ε)`, ε = 1e-6.
   - **Q/K/V projections** (matmul + bias). Qwen2 has biases on Q,K,V
     and not on O. Q has 12 heads × 128 dim = 1536. K and V have
     2 heads × 128 = 256 (grouped-query attention, group size 6).
   - **RoPE** on Q and the freshly-computed K column. NeoX-style
     rotated halves with `θ = 10 000`.
   - Append K and V to the per-layer KV cache at position `pos`.
   - **Attention**: for each query head `h`, find the matching KV head
     `h / 6`, compute `softmax(Q·Kᵀ / √128)` over all positions
     `0..pos`, then weight the V cache by those scores.
   - **Output projection** + residual into `x`.
   - **RMSNorm** again.
   - **SwiGLU FFN**: `down( silu(gate(x)) * up(x) )`, intermediate
     size 8 960. Residual back into `x`.
3. Final RMSNorm.
4. **LM head**: `logits = x · output.weight` (or `tok_embd.weight` if
   embeddings are tied; for this checkpoint they're not).

All matmuls dequantize `F16`/`BF16` weights to `F32` on the fly (one
65 536-entry lookup table for `F16`, a single shift for `BF16`). The
inner loop is `#pragma omp parallel for` over the output dimension, so
on a multi-core CPU the runtime scales close to linearly with cores
until you hit memory bandwidth.

The KV cache is `[n_layer × n_ctx × n_kv_heads × head_dim]` floats —
about 117 MB at `n_ctx = 2048`.

### 4. Sampling (`qwen2.c`)

`temperature ≤ 0` is greedy argmax. Otherwise we apply temperature,
softmax, sort by descending probability, truncate to top-k, then
truncate further to the smallest prefix whose cumulative mass ≥ top-p,
renormalize, and draw with a self-contained xorshift64 RNG.

## Limitations vs `llama.cpp`

This project is intentionally minimalist:

- **No quantized weights.** Only `F32`, `F16`, `BF16` tensors are read.
  Re-convert with `--outtype f16` if your GGUF has `Q4_K`/`Q6_K` etc.
- **CPU only.** No Metal, CUDA, AVX intrinsics, BLAS or SIMD kernels.
  OpenMP is the only parallelism. Expect ~1–4 tok/s on a modern laptop
  for the 1.5B F16 model — fine for tinkering, not a substitute for
  `llama.cpp` if you actually want speed.
- **Single token at a time.** Prefill walks the prompt one token per
  forward call. A batched matmul would be much faster but obscures the
  algorithm.
- **Qwen2 only.** The forward pass is hard-coded for the Qwen2
  architecture (RoPE, SwiGLU, RMSNorm, GQA, biased Q/K/V). Other
  architectures (LLaMA, Mistral, Phi, Gemma, …) are similar but each
  needs its own `qwen2_*` analogue.
- **Approximate pre-tokenizer.** We treat every non-ASCII codepoint as
  `\p{L}`. For prompts that mix alphanumeric writing systems (CJK,
  Arabic, Cyrillic …) tokenization should still match the reference;
  it diverges only on edge cases involving Unicode punctuation /
  digits, which are rare in practice.

## License

Public domain / 0-BSD — do whatever you want with the code.
The model weights remain under their original Hugging Face license.
