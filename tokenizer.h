// Byte-level BPE tokenizer compatible with the Qwen2 vocabulary stored in
// GGUF (`tokenizer.ggml.tokens` + `tokenizer.ggml.merges`).
//
// This is the same family of tokenizers as GPT-2 / GPT-4 / LLaMA-3:
//   1. Apply a "byte-to-unicode" remap so that every byte 0..255 becomes a
//      single printable Unicode codepoint (the 256 characters that BPE
//      operates on).
//   2. Split the remapped text into chunks using a pre-tokenization regex
//      (we re-implement a faithful subset by hand, see tokenizer.c).
//   3. Inside each chunk, repeatedly merge the lowest-rank adjacent pair
//      until no merge applies.  Map the resulting symbols to vocab ids.
//
// Decoding is the inverse: concatenate the literal token strings, then undo
// the byte-to-unicode remap to recover the original UTF-8 bytes.

#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    // Vocabulary.
    uint32_t  n_vocab;
    char    **tokens;        // borrowed pointers into the gguf_ctx
    int32_t  *token_types;   // optional, may be NULL
    bool     *is_special;    // computed from token_types

    // Merge ranks.  Each merge is encoded as "<a> <b>" in the GGUF metadata;
    // we split it into two concatenated strings and store the rank.
    uint32_t  n_merges;
    char    **merge_a;       // owned
    char    **merge_b;       // owned

    // Hash table: token literal -> id.  Open addressing, doubled to next
    // power of two of `n_vocab`.
    uint32_t  tok_table_mask;
    int32_t  *tok_table;     // -1 = empty, otherwise vocab id

    // Hash table: "a\0b\0" pair -> rank (smaller = applied earlier).
    uint32_t  merge_table_mask;
    char    **merge_keys;    // owned, "a\0b\0" form, NULL = empty slot
    uint32_t *merge_ranks;

    // Special token ids (resolved from KV metadata, -1 if absent).
    int32_t bos_id;
    int32_t eos_id;
} tokenizer_t;

// Build the tokenizer from a parsed GGUF context. Returns NULL on error.
tokenizer_t *tokenizer_load(const gguf_ctx *ctx);
void         tokenizer_free(tokenizer_t *t);

// Encode `text` (UTF-8) into vocab ids.  When `add_bos` is true the BOS
// token (if any) is prepended.  Returns a heap-allocated array; caller frees.
int32_t *tokenizer_encode(const tokenizer_t *t,
                          const char *text,
                          bool add_bos,
                          size_t *out_n);

// Render a single token id to its literal UTF-8 bytes (after undoing the
// byte-level remap).  Output is appended to `*buf` which is a heap-grown
// dynamic string; `*len` and `*cap` track its state.  `(*buf)[*len]` is
// always kept as '\0'.
void tokenizer_decode_append(const tokenizer_t *t,
                             int32_t id,
                             char **buf, size_t *len, size_t *cap);

// True if `id` should stop generation (EOS / EOT).
bool tokenizer_is_eos(const tokenizer_t *t, int32_t id);

#ifdef __cplusplus
}
#endif

#endif // TOKENIZER_H
