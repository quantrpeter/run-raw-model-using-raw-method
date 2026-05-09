// Byte-level BPE tokenizer (Qwen2 / GPT-2 family).  See tokenizer.h.
//
// Three things make this non-trivial:
//
//   * The "byte-to-unicode" mapping.  GPT-2 and friends operate on a
//     vocabulary of 256 printable Unicode codepoints, one per byte value.
//     Bytes that are already printable ASCII map to themselves; everything
//     else is shifted into U+0100..U+02FF.  See `bytes_to_unicode()`.
//
//   * The pre-tokenization regex.  Qwen2 uses the GPT-4 regex:
//
//       (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+
//       | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+
//       | \s+(?!\S) | \s+
//
//     We re-implement this by hand on UTF-8.  We treat any non-ASCII
//     codepoint as a "letter" (close enough for the prompts users actually
//     send to a Qwen-style model).
//
//   * BPE itself.  Inside each chunk we keep a doubly linked list of
//     symbols, repeatedly find the adjacent pair with the lowest merge
//     rank, and replace it.  We keep this O(N^2) in chunk length which is
//     fine because chunks are tiny.

#include "tokenizer.h"

#include <ctype.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- Byte-to-Unicode remap ------------------------------------------------

// Returns the codepoint that GPT-2 maps byte `b` to.  Reproduces
// `bytes_to_unicode()` from the OpenAI tokenizer.
static uint32_t byte_to_cp(uint8_t b) {
    static uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        // Bytes that already print "nicely" stay as themselves.
        bool keep[256] = {0};
        for (int c = '!';  c <= '~';  ++c) keep[c] = true;       // 0x21..0x7E
        for (int c = 0xA1; c <= 0xAC; ++c) keep[c] = true;
        for (int c = 0xAE; c <= 0xFF; ++c) keep[c] = true;
        uint32_t shift = 0;
        for (int c = 0; c < 256; ++c) {
            if (keep[c]) {
                table[c] = (uint32_t)c;
            } else {
                table[c] = 256 + shift++;
            }
        }
        ready = true;
    }
    return table[b];
}

// Encode codepoint `cp` as UTF-8 into `out`. Returns number of bytes written.
static int utf8_encode(uint32_t cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

// Decode the next codepoint starting at `*pp`. Advances `*pp`. Returns -1 on
// invalid UTF-8 (we coerce the byte to a Latin-1 codepoint and advance one).
static int32_t utf8_decode(const char **pp, const char *end) {
    const unsigned char *p = (const unsigned char*)*pp;
    if (p >= (const unsigned char*)end) return -1;
    uint32_t cp;
    int n;
    if (p[0] < 0x80)            { cp = p[0];          n = 1; }
    else if ((p[0] & 0xE0) == 0xC0) { cp = p[0] & 0x1F; n = 2; }
    else if ((p[0] & 0xF0) == 0xE0) { cp = p[0] & 0x0F; n = 3; }
    else if ((p[0] & 0xF8) == 0xF0) { cp = p[0] & 0x07; n = 4; }
    else { *pp = (const char*)(p + 1); return p[0]; }
    if (p + n > (const unsigned char*)end) { *pp = (const char*)(p + 1); return p[0]; }
    for (int i = 1; i < n; ++i) {
        if ((p[i] & 0xC0) != 0x80) { *pp = (const char*)(p + 1); return p[0]; }
        cp = (cp << 6) | (p[i] & 0x3F);
    }
    *pp = (const char*)(p + n);
    return (int32_t)cp;
}

// Reverse table: codepoint (from byte_to_cp) -> original byte. Built lazily.
static const uint8_t *cp_to_byte_table(void) {
    static uint8_t inv[512];
    static bool ready = false;
    if (!ready) {
        memset(inv, 0xFF, sizeof(inv));
        for (int b = 0; b < 256; ++b) inv[byte_to_cp((uint8_t)b)] = (uint8_t)b;
        ready = true;
    }
    return inv;
}

// ---- Hash tables (open addressing, FNV-1a) --------------------------------

static uint64_t hash_str(const char *s) {
    uint64_t h = 0xcbf29ce484222325ULL;
    while (*s) {
        h ^= (uint8_t)*s++;
        h *= 0x100000001b3ULL;
    }
    return h;
}

static uint64_t hash_pair(const char *a, const char *b) {
    uint64_t h = hash_str(a);
    h ^= 0x9E3779B97F4A7C15ULL;
    h *= 0x100000001b3ULL;
    while (*b) {
        h ^= (uint8_t)*b++;
        h *= 0x100000001b3ULL;
    }
    return h;
}

static uint32_t next_pow2(uint32_t n) {
    uint32_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

// ---- Loading from GGUF ----------------------------------------------------

// Look up a non-string KV expressed as int32 / int64 / uint32 etc., as a
// signed token id.  Returns -1 if the key is absent.
static int32_t kv_token_id(const gguf_ctx *ctx, const char *key) {
    uint32_t v;
    if (gguf_get_u32(ctx, key, &v)) return (int32_t)v;
    return -1;
}

tokenizer_t *tokenizer_load(const gguf_ctx *ctx) {
    const gguf_kv *kv_tokens = gguf_find_kv(ctx, "tokenizer.ggml.tokens");
    const gguf_kv *kv_merges = gguf_find_kv(ctx, "tokenizer.ggml.merges");
    if (!kv_tokens || kv_tokens->type != GGUF_TYPE_ARRAY ||
        kv_tokens->array_elem_type != GGUF_TYPE_STRING) {
        fprintf(stderr, "tokenizer: tokenizer.ggml.tokens missing/invalid\n");
        return NULL;
    }
    if (!kv_merges || kv_merges->type != GGUF_TYPE_ARRAY ||
        kv_merges->array_elem_type != GGUF_TYPE_STRING) {
        fprintf(stderr, "tokenizer: tokenizer.ggml.merges missing/invalid\n");
        return NULL;
    }

    tokenizer_t *t = (tokenizer_t*)calloc(1, sizeof(*t));
    if (!t) return NULL;

    t->n_vocab     = (uint32_t)kv_tokens->array_count;
    t->tokens      = kv_tokens->array_strings; // borrowed
    t->is_special  = (bool*)calloc(t->n_vocab, sizeof(bool));
    if (!t->is_special) goto fail;

    const gguf_kv *kv_types = gguf_find_kv(ctx, "tokenizer.ggml.token_type");
    if (kv_types && kv_types->type == GGUF_TYPE_ARRAY &&
        kv_types->array_elem_type == GGUF_TYPE_INT32) {
        t->token_types = (int32_t*)kv_types->array_data; // borrowed
        // GGUF token types: 1 = NORMAL, 2 = UNKNOWN, 3 = CONTROL,
        //                   4 = USER_DEFINED, 5 = UNUSED, 6 = BYTE.
        // CONTROL / USER_DEFINED tokens must NOT be split by BPE on the
        // input side; we treat them as "special".
        for (uint32_t i = 0; i < t->n_vocab; ++i) {
            int32_t tt = t->token_types[i];
            if (tt == 3 || tt == 4) t->is_special[i] = true;
        }
    }

    // ---- Token literal -> id table ----
    t->tok_table_mask = next_pow2(t->n_vocab * 2) - 1;
    t->tok_table = (int32_t*)malloc((t->tok_table_mask + 1) * sizeof(int32_t));
    if (!t->tok_table) goto fail;
    for (uint32_t i = 0; i <= t->tok_table_mask; ++i) t->tok_table[i] = -1;
    for (uint32_t i = 0; i < t->n_vocab; ++i) {
        const char *s = t->tokens[i];
        if (!s) continue;
        uint64_t h = hash_str(s);
        uint32_t slot = (uint32_t)h & t->tok_table_mask;
        while (t->tok_table[slot] != -1) slot = (slot + 1) & t->tok_table_mask;
        t->tok_table[slot] = (int32_t)i;
    }

    // ---- Merge ranks ----
    t->n_merges = (uint32_t)kv_merges->array_count;
    t->merge_a = (char**)calloc(t->n_merges ? t->n_merges : 1, sizeof(char*));
    t->merge_b = (char**)calloc(t->n_merges ? t->n_merges : 1, sizeof(char*));
    if (!t->merge_a || !t->merge_b) goto fail;
    for (uint32_t i = 0; i < t->n_merges; ++i) {
        const char *m = kv_merges->array_strings[i];
        const char *sp = strchr(m, ' ');
        if (!sp) continue;
        size_t la = (size_t)(sp - m);
        size_t lb = strlen(sp + 1);
        t->merge_a[i] = (char*)malloc(la + 1);
        t->merge_b[i] = (char*)malloc(lb + 1);
        memcpy(t->merge_a[i], m, la); t->merge_a[i][la] = 0;
        memcpy(t->merge_b[i], sp + 1, lb); t->merge_b[i][lb] = 0;
    }

    t->merge_table_mask = next_pow2(t->n_merges * 2) - 1;
    t->merge_keys  = (char**)calloc(t->merge_table_mask + 1, sizeof(char*));
    t->merge_ranks = (uint32_t*)calloc(t->merge_table_mask + 1, sizeof(uint32_t));
    if (!t->merge_keys || !t->merge_ranks) goto fail;
    for (uint32_t i = 0; i < t->n_merges; ++i) {
        const char *a = t->merge_a[i], *b = t->merge_b[i];
        if (!a || !b) continue;
        size_t la = strlen(a), lb = strlen(b);
        char *key = (char*)malloc(la + 1 + lb + 1);
        memcpy(key, a, la + 1);
        memcpy(key + la + 1, b, lb + 1);
        uint64_t h = hash_pair(a, b);
        uint32_t slot = (uint32_t)h & t->merge_table_mask;
        while (t->merge_keys[slot]) {
            slot = (slot + 1) & t->merge_table_mask;
        }
        t->merge_keys[slot]  = key;
        t->merge_ranks[slot] = i;
    }

    // ---- Special token ids ----
    t->bos_id = kv_token_id(ctx, "tokenizer.ggml.bos_token_id");
    t->eos_id = kv_token_id(ctx, "tokenizer.ggml.eos_token_id");

    return t;

fail:
    tokenizer_free(t);
    return NULL;
}

void tokenizer_free(tokenizer_t *t) {
    if (!t) return;
    free(t->is_special);
    free(t->tok_table);
    if (t->merge_a) for (uint32_t i = 0; i < t->n_merges; ++i) free(t->merge_a[i]);
    if (t->merge_b) for (uint32_t i = 0; i < t->n_merges; ++i) free(t->merge_b[i]);
    free(t->merge_a);
    free(t->merge_b);
    if (t->merge_keys) {
        for (uint32_t i = 0; i <= t->merge_table_mask; ++i) free(t->merge_keys[i]);
        free(t->merge_keys);
    }
    free(t->merge_ranks);
    free(t);
}

static int32_t lookup_token(const tokenizer_t *t, const char *s) {
    uint64_t h = hash_str(s);
    uint32_t slot = (uint32_t)h & t->tok_table_mask;
    for (;;) {
        int32_t id = t->tok_table[slot];
        if (id < 0) return -1;
        if (strcmp(t->tokens[id], s) == 0) return id;
        slot = (slot + 1) & t->tok_table_mask;
    }
}

static int32_t lookup_merge(const tokenizer_t *t, const char *a, const char *b) {
    if (!t->merge_table_mask) return -1;
    uint64_t h = hash_pair(a, b);
    uint32_t slot = (uint32_t)h & t->merge_table_mask;
    size_t la = strlen(a);
    for (;;) {
        const char *k = t->merge_keys[slot];
        if (!k) return -1;
        size_t kla = strlen(k);
        if (kla == la && memcmp(k, a, la) == 0 && strcmp(k + la + 1, b) == 0) {
            return (int32_t)t->merge_ranks[slot];
        }
        slot = (slot + 1) & t->merge_table_mask;
    }
}

// ---- Pre-tokenization: codepoint classification --------------------------

typedef enum { CC_LETTER, CC_DIGIT, CC_SPACE, CC_NEWLINE, CC_OTHER } cc_t;

// Approximation of \p{L}, \p{N}, \s used by the GPT-4 pre-tokenizer.
// Anything non-ASCII we conservatively treat as a "letter" so that runs of
// CJK / emoji / etc. get glued together inside a single chunk.
static cc_t classify(uint32_t cp) {
    if (cp == '\r' || cp == '\n') return CC_NEWLINE;
    if (cp == ' ' || cp == '\t' || cp == 0x0B || cp == 0x0C) return CC_SPACE;
    if (cp == 0xA0 || cp == 0x2028 || cp == 0x2029) return CC_SPACE;
    if (cp >= '0' && cp <= '9') return CC_DIGIT;
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return CC_LETTER;
    if (cp > 0x7F) return CC_LETTER;
    return CC_OTHER;
}

// ---- Dynamic char buffer --------------------------------------------------

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} sb_t;

static void sb_init(sb_t *s) { s->data = NULL; s->len = 0; s->cap = 0; }

static void sb_reserve(sb_t *s, size_t need) {
    if (s->cap >= need + 1) return;
    size_t cap = s->cap ? s->cap : 16;
    while (cap < need + 1) cap *= 2;
    s->data = (char*)realloc(s->data, cap);
    s->cap = cap;
}

static void sb_append(sb_t *s, const char *bytes, size_t n) {
    sb_reserve(s, s->len + n);
    memcpy(s->data + s->len, bytes, n);
    s->len += n;
    s->data[s->len] = 0;
}

// ---- Pre-tokenizer: split UTF-8 text into chunks --------------------------
//
// Returns a heap array of `*nchunks` zero-terminated chunk strings (caller
// frees both the strings and the array).  Each chunk has already had the
// byte-to-unicode remap applied.

typedef struct {
    int32_t cp;     // codepoint
    uint8_t byte;   // original byte (for ASCII), or 0 for multi-byte cps
    cc_t    klass;
} pre_tok_t;

// Append the byte-to-unicode remapped form of `text` (count of UTF-8 bytes
// `n`) to `out`.
static void apply_byte_map(const char *text, size_t n, sb_t *out) {
    char buf[4];
    for (size_t i = 0; i < n; ++i) {
        uint32_t cp = byte_to_cp((uint8_t)text[i]);
        int k = utf8_encode(cp, buf);
        sb_append(out, buf, (size_t)k);
    }
}

// Faithful subset of the GPT-4 pre-tokenization regex on UTF-8 text.
// Every produced chunk is one alternative match of:
//
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   | [^\r\n\p{L}\p{N}]?\p{L}+
//   | \p{N}{1,3}
//   |  ?[^\s\p{L}\p{N}]+[\r\n]*
//   | \s*[\r\n]+
//   | \s+(?!\S)
//   | \s+
//
// We greedily try alternatives top-to-bottom at each position.
static char **pre_tokenize(const char *text, size_t *nchunks) {
    size_t n = strlen(text);

    // Decode all codepoints up front to make look-around easier.
    pre_tok_t *toks = (pre_tok_t*)malloc(sizeof(pre_tok_t) * (n + 1));
    size_t *byte_off = (size_t*)malloc(sizeof(size_t) * (n + 2));
    size_t ntok = 0;
    const char *p = text, *end = text + n;
    while (p < end) {
        const char *q = p;
        int32_t cp = utf8_decode(&q, end);
        toks[ntok].cp = cp;
        toks[ntok].byte = (uint8_t)*p;
        toks[ntok].klass = classify((uint32_t)cp);
        byte_off[ntok] = (size_t)(p - text);
        p = q;
        ++ntok;
    }
    byte_off[ntok] = n;

    char **chunks = NULL;
    size_t cap_ch = 0, n_ch = 0;

    size_t i = 0;
    while (i < ntok) {
        size_t start = i;

        // 1) Contractions: '<lower-letter+>
        if (toks[i].cp == '\'' && i + 1 < ntok) {
            // Try the explicit list, case-insensitively.
            const char *cands[] = {"s","t","re","ve","m","ll","d", NULL};
            for (int c = 0; cands[c]; ++c) {
                size_t L = strlen(cands[c]);
                if (i + L >= ntok) continue;
                bool ok = true;
                for (size_t k = 0; k < L; ++k) {
                    int32_t cp = toks[i+1+k].cp;
                    if (cp >= 'A' && cp <= 'Z') cp += 32;
                    if (cp != cands[c][k]) { ok = false; break; }
                }
                if (ok) { i += 1 + L; goto emit; }
            }
        }

        // 2) Optional non-letter/digit non-newline, then run of letters.
        {
            size_t k = i;
            if (k < ntok && toks[k].klass != CC_LETTER && toks[k].klass != CC_DIGIT
                         && toks[k].klass != CC_NEWLINE) {
                // The "optional" leader; only consume if the very next thing
                // is a letter (otherwise we'd swallow punctuation that should
                // belong to alternative 4).
                if (k + 1 < ntok && toks[k+1].klass == CC_LETTER) k++;
            }
            if (k < ntok && toks[k].klass == CC_LETTER) {
                while (k < ntok && toks[k].klass == CC_LETTER) k++;
                i = k; goto emit;
            }
        }

        // 3) Up to 3 digits.
        if (toks[i].klass == CC_DIGIT) {
            size_t k = i, lim = i + 3;
            while (k < ntok && k < lim && toks[k].klass == CC_DIGIT) k++;
            i = k; goto emit;
        }

        // 4) ` ?[^\s\p{L}\p{N}]+[\r\n]*` (optional leading space, then run of
        //    "other", then trailing newlines).
        {
            size_t k = i;
            if (toks[k].cp == ' ') k++;
            size_t k0 = k;
            while (k < ntok && toks[k].klass == CC_OTHER) k++;
            if (k > k0) {
                while (k < ntok && toks[k].klass == CC_NEWLINE) k++;
                i = k; goto emit;
            }
        }

        // 5) `\s*[\r\n]+`
        {
            size_t k = i;
            while (k < ntok && (toks[k].klass == CC_SPACE)) k++;
            if (k < ntok && toks[k].klass == CC_NEWLINE) {
                while (k < ntok && toks[k].klass == CC_NEWLINE) k++;
                i = k; goto emit;
            }
        }

        // 6) `\s+(?!\S)` -- run of whitespace where everything past the last
        //    space is also whitespace.  Concretely: if the run extends to
        //    EOF, take all of it; otherwise keep all-but-last space so that
        //    the trailing space attaches to the next chunk.
        if (toks[i].klass == CC_SPACE || toks[i].klass == CC_NEWLINE) {
            size_t k = i;
            while (k < ntok && (toks[k].klass == CC_SPACE ||
                                toks[k].klass == CC_NEWLINE)) k++;
            if (k == ntok) { i = k; goto emit; }
            if (k - i > 1) { i = k - 1; goto emit; }
            // 7) Single whitespace fall through to alt 7.
            i = k; goto emit;
        }

        // Fallback: emit a single codepoint (shouldn't normally hit this for
        // well-formed UTF-8).
        i++;

emit:;
        size_t bs = byte_off[start];
        size_t be = byte_off[i];
        sb_t sb; sb_init(&sb);
        apply_byte_map(text + bs, be - bs, &sb);
        if (n_ch == cap_ch) {
            cap_ch = cap_ch ? cap_ch * 2 : 16;
            chunks = (char**)realloc(chunks, cap_ch * sizeof(char*));
        }
        if (!sb.data) { sb.data = (char*)calloc(1,1); }
        chunks[n_ch++] = sb.data;
    }

    free(toks);
    free(byte_off);
    *nchunks = n_ch;
    return chunks;
}

// ---- Per-chunk BPE merge --------------------------------------------------
//
// We keep a doubly linked list of UTF-8 substring slices and repeatedly find
// the lowest-rank adjacent pair to merge.  N is small per chunk (a handful
// of bytes for English words, a few dozen for long URLs) so the simple
// O(N^2) loop is fast enough.

typedef struct sym {
    const char *p;
    size_t      n;
    int         prev, next;
} sym_t;

static void encode_chunk(const tokenizer_t *t, const char *chunk,
                         int32_t **out, size_t *out_n, size_t *out_cap) {
    size_t n = strlen(chunk);
    if (n == 0) return;

    // Initial symbols: one per UTF-8 codepoint in the (already remapped)
    // chunk.  We store byte ranges so we never have to copy.
    sym_t *syms = (sym_t*)malloc(sizeof(sym_t) * n);
    int nsyms = 0;
    {
        const char *p = chunk, *end = chunk + n;
        while (p < end) {
            const char *q = p;
            (void)utf8_decode(&q, end);
            syms[nsyms].p    = p;
            syms[nsyms].n    = (size_t)(q - p);
            syms[nsyms].prev = nsyms - 1;
            syms[nsyms].next = nsyms + 1;
            nsyms++;
            p = q;
        }
        syms[nsyms - 1].next = -1;
    }

    char buf_a[256], buf_b[256];

    // Repeatedly merge the best (= lowest-rank) adjacent pair.
    for (;;) {
        int    best_i    = -1;
        int32_t best_rank = INT32_MAX;
        for (int i = 0; i != -1 && syms[i].next != -1; i = syms[i].next) {
            int j = syms[i].next;
            if (syms[i].n + 1 > sizeof(buf_a)) continue;
            if (syms[j].n + 1 > sizeof(buf_b)) continue;
            memcpy(buf_a, syms[i].p, syms[i].n); buf_a[syms[i].n] = 0;
            memcpy(buf_b, syms[j].p, syms[j].n); buf_b[syms[j].n] = 0;
            int32_t r = lookup_merge(t, buf_a, buf_b);
            if (r >= 0 && r < best_rank) { best_rank = r; best_i = i; }
        }
        if (best_i < 0) break;
        int j = syms[best_i].next;
        // Merge i and j: extend i's slice to cover both. They are guaranteed
        // contiguous in memory because chunks are flat strings.
        syms[best_i].n  += syms[j].n;
        syms[best_i].next = syms[j].next;
        if (syms[j].next != -1) syms[syms[j].next].prev = best_i;
    }

    // Walk the surviving symbols and look up vocab ids.  If a symbol has no
    // direct entry (which shouldn't happen for a well-formed BPE chunk) we
    // fall back to per-codepoint emission.
    char tmp[512];
    for (int i = 0; i != -1; i = syms[i].next) {
        size_t L = syms[i].n;
        if (L + 1 > sizeof(tmp)) {
            // Pathological: emit as raw chars one at a time.
            const char *p = syms[i].p, *end = p + L;
            while (p < end) {
                const char *q = p;
                (void)utf8_decode(&q, end);
                size_t l = (size_t)(q - p);
                memcpy(tmp, p, l); tmp[l] = 0;
                int32_t id = lookup_token(t, tmp);
                if (id >= 0) {
                    if (*out_n == *out_cap) { *out_cap = *out_cap ? *out_cap * 2 : 64;
                        *out = (int32_t*)realloc(*out, *out_cap * sizeof(int32_t)); }
                    (*out)[(*out_n)++] = id;
                }
                p = q;
            }
            continue;
        }
        memcpy(tmp, syms[i].p, L); tmp[L] = 0;
        int32_t id = lookup_token(t, tmp);
        if (id < 0) {
            // Fallback: re-emit as individual codepoints.
            const char *p = syms[i].p, *end = p + L;
            while (p < end) {
                const char *q = p;
                (void)utf8_decode(&q, end);
                size_t l = (size_t)(q - p);
                memcpy(tmp, p, l); tmp[l] = 0;
                int32_t id2 = lookup_token(t, tmp);
                if (id2 >= 0) {
                    if (*out_n == *out_cap) { *out_cap = *out_cap ? *out_cap * 2 : 64;
                        *out = (int32_t*)realloc(*out, *out_cap * sizeof(int32_t)); }
                    (*out)[(*out_n)++] = id2;
                }
                p = q;
            }
            continue;
        }
        if (*out_n == *out_cap) { *out_cap = *out_cap ? *out_cap * 2 : 64;
            *out = (int32_t*)realloc(*out, *out_cap * sizeof(int32_t)); }
        (*out)[(*out_n)++] = id;
    }

    free(syms);
}

// Try to match a special token (like <|endoftext|>, <|im_start|>, etc.)
// starting at `text + pos`.  Returns the matched length, or 0.
static size_t match_special(const tokenizer_t *t, const char *text, size_t pos,
                            int32_t *out_id) {
    size_t best_len = 0;
    int32_t best_id = -1;
    for (uint32_t i = 0; i < t->n_vocab; ++i) {
        if (!t->is_special[i]) continue;
        const char *s = t->tokens[i];
        if (!s) continue;
        size_t L = strlen(s);
        if (L == 0) continue;
        if (strncmp(text + pos, s, L) == 0 && L > best_len) {
            best_len = L; best_id = (int32_t)i;
        }
    }
    if (best_id >= 0) { *out_id = best_id; return best_len; }
    return 0;
}

int32_t *tokenizer_encode(const tokenizer_t *t, const char *text,
                          bool add_bos, size_t *out_n) {
    int32_t *out = NULL;
    size_t n = 0, cap = 0;

    if (add_bos && t->bos_id >= 0) {
        cap = 16;
        out = (int32_t*)malloc(cap * sizeof(int32_t));
        out[n++] = t->bos_id;
    }

    size_t pos = 0;
    size_t total = strlen(text);
    while (pos < total) {
        // Try a special-token match first; if it hits, emit it verbatim.
        int32_t sid;
        size_t L = match_special(t, text, pos, &sid);
        if (L > 0) {
            if (n == cap) { cap = cap ? cap * 2 : 64;
                out = (int32_t*)realloc(out, cap * sizeof(int32_t)); }
            out[n++] = sid;
            pos += L;
            continue;
        }

        // Otherwise scan forward to the next special-token start (or EOS).
        size_t end = total;
        for (size_t k = pos; k < total; ++k) {
            int32_t junk;
            if (match_special(t, text, k, &junk) > 0) { end = k; break; }
        }
        size_t segment_len = end - pos;
        char *segment = (char*)malloc(segment_len + 1);
        memcpy(segment, text + pos, segment_len);
        segment[segment_len] = 0;

        size_t nchunks = 0;
        char **chunks = pre_tokenize(segment, &nchunks);
        for (size_t i = 0; i < nchunks; ++i) {
            encode_chunk(t, chunks[i], &out, &n, &cap);
            free(chunks[i]);
        }
        free(chunks);
        free(segment);
        pos = end;
    }

    *out_n = n;
    return out;
}

// ---- Decoding -------------------------------------------------------------

void tokenizer_decode_append(const tokenizer_t *t, int32_t id,
                             char **buf, size_t *len, size_t *cap) {
    if (id < 0 || (uint32_t)id >= t->n_vocab) return;
    const char *s = t->tokens[id];
    if (!s) return;

    // Special / control tokens render as their literal vocab string verbatim
    // -- they're not byte-level encoded.
    if (t->is_special[id]) {
        size_t n = strlen(s);
        while (*len + n + 1 > *cap) { *cap = *cap ? *cap * 2 : 64;
            *buf = (char*)realloc(*buf, *cap); }
        memcpy(*buf + *len, s, n);
        *len += n;
        (*buf)[*len] = 0;
        return;
    }

    // Otherwise undo the byte-to-unicode remap codepoint by codepoint.
    const uint8_t *inv = cp_to_byte_table();
    const char *p = s;
    const char *end = s + strlen(s);
    while (p < end) {
        int32_t cp = utf8_decode(&p, end);
        uint8_t b = (cp >= 0 && cp < 512) ? inv[cp] : 0xFF;
        if (b == 0xFF) {
            // Codepoint isn't in the byte alphabet; emit replacement char.
            char rep[4]; int k = utf8_encode(0xFFFD, rep);
            while (*len + (size_t)k + 1 > *cap) { *cap = *cap ? *cap * 2 : 64;
                *buf = (char*)realloc(*buf, *cap); }
            memcpy(*buf + *len, rep, (size_t)k);
            *len += k;
        } else {
            if (*len + 2 > *cap) { *cap = *cap ? *cap * 2 : 64;
                *buf = (char*)realloc(*buf, *cap); }
            (*buf)[(*len)++] = (char)b;
        }
        (*buf)[*len] = 0;
    }
}

bool tokenizer_is_eos(const tokenizer_t *t, int32_t id) {
    if (id < 0) return false;
    if (id == t->eos_id) return true;
    // Treat any CONTROL token whose literal starts with <|...|> and contains
    // "end" or "im_end" as a stop signal too. This is a heuristic; the model
    // metadata only declares a single EOS.
    if ((uint32_t)id < t->n_vocab && t->is_special[id]) {
        const char *s = t->tokens[id];
        if (s && (strstr(s, "endoftext") || strstr(s, "im_end") ||
                  strstr(s, "eot_id"))) {
            return true;
        }
    }
    return false;
}
