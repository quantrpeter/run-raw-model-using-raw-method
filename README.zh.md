# run-raw-model-using-raw-method

![](/image1.png)

從零開始、純 CPU 實作的
[DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
（Qwen2 架構）transformer 推論程式，全部用標準 C 寫成,
**熱路徑（hot path）上完全不依賴第三方推論函式庫**。我們不連結
`llama.cpp`、`ggml`、PyTorch、ONNX 或任何類似的東西 ── 只用 libc 和 libm。

姊妹專案 [`../run-raw-model`](../run-raw-model) 概念相同，
但是用 `llama.cpp` 來做粗活。本專案則是把每一層都自己重新實作一遍，
讓你可以在大約 1,000 行 C 程式碼裡，從頭到尾把整個 transformer 讀完。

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

## 檔案結構

```text
.
├── Makefile          # cc -O3 -fopenmp ...
├── README.md
├── gguf.h / gguf.c   # 用 mmap 讀 .gguf，解析 header / KVs / tensor table
├── tokenizer.h / .c  # GPT-2 / Qwen2 byte-level BPE 編碼與解碼
├── qwen2.h / .c      # Qwen2 模型載入器、forward pass、取樣器
└── main.c            # CLI 進入點（解析參數 → 載入 → prefill → generate）
```

## 環境需求

- 一個 C11 編譯器（macOS 用 `clang`，其他平台用 `gcc`）。
- 一個從原始 Hugging Face checkpoint 轉換出來的 GGUF 檔案，
  **轉換時必須指定 `--outtype f16` 或 `f32`**。
  我們不實作 Q* 系列量化（`Q4_K`、`Q6_K` 等等），
  量化過的 GGUF 在載入時會直接被拒絕，並回報明確的錯誤訊息。
- 大約 4 GB 的可用記憶體，用來放 F16 權重與 KV cache。
- 選用：在 macOS 上執行 `brew install libomp` 即可獲得約 N 核心倍的加速；
  Linux 上的 `gcc` 本身就附帶 OpenMP。

最簡單取得可用 GGUF 的方式是利用姊妹專案，它有一個 `make convert` target：

```bash
cd ../run-raw-model
make convert OUTTYPE=f16    # 會產生 ../run-raw-model/R1-Distill-1.5B.gguf
```

本專案的 Makefile 預設就是指向這個路徑。

## 快速上手

```bash
make build                                     # 編譯
make run                                       # ./run_raw_qwen2 ... 使用預設值
make run PROMPT="Why is the sky blue?" TEMP=0  # 使用 greedy sampling
```

或是直接呼叫執行檔：

```bash
./run_raw_qwen2 \
    -m ../run-raw-model/R1-Distill-1.5B.gguf \
    -p "The capital of France is" \
    -n 128 \
    --temp 0
```

第一次執行時會把模型 metadata 印到 stderr，接著把 prompt 與生成的文字
印到 stdout，最後輸出一行 `tok/s` 統計。

## 命令列參數說明

```text
Usage: run_raw_qwen2 -m <model.gguf> [options]
  -m   <path>     GGUF 模型路徑（必填）
  -p   <text>     prompt（預設："Hello, my name is"）
  -n   <int>      要生成的 token 數量（預設：128）
  -c   <int>      context 大小（預設：2048）
  --temp <float>  溫度，<=0 表示 greedy（預設：0.8）
  --top-k <int>   top-k（預設：40）
  --top-p <float> top-p（預設：0.95）
  --seed <uint>   隨機種子（預設：以時間為基礎）
  --chat          以 Qwen2 chat 模板包裝 prompt
                  (<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n)
```

## 運作原理（稍微深入一點）

### 1. GGUF 解析（`gguf.c`）

GGUF 是 `convert_hf_to_gguf.py` 產生的、可自我描述的單檔格式。
我們用 `mmap()` 把整個檔案映射進來一次，從頭到尾都不複製權重資料；
tensor 對外提供的 `data` 指標，整個執行期都直接指向 mapping 內。

解析器會走過三個區段：

- **Header**：4-byte magic `"GGUF"`、版本（必須是 3）、tensor 數量、KV 數量。
- **KV metadata**：一連串 `(string key, type, value)` 三元組組成的陣列，
  支援字串、整數、浮點數、布林值，以及這些型別的陣列。
  既用來放超參數（`qwen2.embedding_length`、`qwen2.block_count` 等等），
  也用來放 tokenizer 資料（`tokenizer.ggml.tokens`、
  `tokenizer.ggml.merges`、`tokenizer.ggml.bos_token_id` 等等）。
- **Tensor descriptors**：name、ndims、dims、dtype、byte offset。
  Tensor 實際資料起始位置是 descriptor table 之後、下一個對齊到
  `general.alignment` 的 offset（預設對齊為 32 bytes）。

我們支援 `F32`、`F16` 與 `BF16` 三種 tensor dtype，其他都會在載入時被拒絕。

### 2. Tokenizer（`tokenizer.c`）

Qwen2 用的是 GPT-2 系列的 byte-level BPE。編碼分成三個階段：

1. **Byte 對 Unicode 重新映射。** 每個輸入 byte 0..255 都對應到一個
   可列印的 Unicode codepoint。原本就能正常列印的 ASCII byte 對應到自己；
   其他都會被位移到 U+0100..U+02FF 區段。
   這樣一來 BPE merges 完全在可列印字元的空間裡進行。

2. **Pre-tokenization。** 用 GPT-4 的 regex（也就是 Qwen-Tokenizer 自帶的那一個）
   把重新映射過的文字切成 chunk：

   ```
   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+
   | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+
   | \s+(?!\S) | \s+
   ```

   我們完全手寫實作（不用 PCRE 也不用 POSIX regex）：
   先把每個 codepoint 分類為 letter / digit / space / newline / other，
   再從上到下 greedy 匹配各個分支。

3. **BPE merges。** 在每個 chunk 內部，我們維護一個雙向鏈結串列的 "symbols"
   （一開始每個 codepoint 一個），不斷找出 merge rank 最小的相鄰配對並合併。
   最終的 symbols 拿去 vocab 查表得到 token id。

特殊／控制 token（`<|im_start|>`、`<|endoftext|>` 等等）會在進入 BPE 之前
透過最長前綴掃描優先被偵測出來，解碼時也會原封不動輸出，而非走 byte 解碼。

### 3. Forward pass（`qwen2.c`）

每生成一個 token 我們會做：

1. **Embed**：從 `token_embd.weight`（shape `[n_embd × n_vocab]`）
   取出第 `id` 列。
2. 對 28 個 transformer block 中的每一個：
   - **RMSNorm**：`y = x * w / sqrt(mean(x²) + ε)`，ε = 1e-6。
   - **Q/K/V projections**（matmul + bias）。Qwen2 在 Q、K、V 上有 bias，
     在 O 上沒有。Q 有 12 顆 head × 128 dim = 1536；
     K、V 有 2 顆 head × 128 = 256（grouped-query attention，group size 6）。
   - **RoPE**：對 Q 與剛算出來的 K column 做 RoPE。
     NeoX 風格的 rotated halves，`θ = 10 000`。
   - 把 K、V 附加到對應 layer 的 KV cache 裡，位置為 `pos`。
   - **Attention**：對每顆 query head `h`，找對應的 KV head `h / 6`，
     在 `0..pos` 所有位置上計算 `softmax(Q·Kᵀ / √128)`，
     再用這些分數對 V cache 加權。
   - **Output projection** 後加上 residual 寫回 `x`。
   - 再做一次 **RMSNorm**。
   - **SwiGLU FFN**：`down( silu(gate(x)) * up(x) )`，中間維度 8 960。
     Residual 寫回 `x`。
3. 最後一次 RMSNorm。
4. **LM head**：`logits = x · output.weight`
   （如果 embedding 是 tied 的話則用 `tok_embd.weight`；本 checkpoint 不是 tied）。

所有 matmul 都是即時把 `F16`/`BF16` 權重 dequantize 成 `F32`
（`F16` 用一張 65 536-entry lookup table，`BF16` 只需要一個位元位移）。
最內層迴圈是 `#pragma omp parallel for` 套在 output 維度上，
所以多核 CPU 上的執行速度幾乎可以隨核心數線性擴展，
直到撞到記憶體頻寬上限為止。

KV cache 的大小是 `[n_layer × n_ctx × n_kv_heads × head_dim]` 個 float ──
在 `n_ctx = 2048` 下大約 117 MB。

### 4. 取樣（`qwen2.c`）

`temperature ≤ 0` 表示 greedy argmax；否則我們會依序套用 temperature、softmax、
依機率由大到小排序、截斷至 top-k、再進一步截斷至累積機率 ≥ top-p 的最短前綴，
重新正規化後，用內建的 xorshift64 RNG 抽樣。

## 與 `llama.cpp` 相比的限制

本專案刻意做得很精簡：

- **不支援量化權重。** 只讀取 `F32`、`F16`、`BF16` tensor。
  如果你的 GGUF 是 `Q4_K`/`Q6_K` 之類的量化格式，請用 `--outtype f16` 重新轉換。
- **僅支援 CPU。** 沒有 Metal、CUDA、AVX intrinsics、BLAS 或 SIMD kernel。
  唯一的平行化手段是 OpenMP。
  在現代筆電上跑 1.5B 的 F16 模型大概是 1–4 tok/s ──
  拿來把玩、研究還行，但若你真的在意速度，請用 `llama.cpp`。
- **每次只處理單一 token。** Prefill 階段對 prompt 內每個 token 各呼叫一次
  forward。改成 batched matmul 雖然會快很多，但會把整個演算法藏起來。
- **僅支援 Qwen2。** Forward pass 是針對 Qwen2 架構寫死的
  （RoPE、SwiGLU、RMSNorm、GQA、Q/K/V 上有 bias）。
  其他架構（LLaMA、Mistral、Phi、Gemma 等等）原理類似，
  但每一個都需要自己對應的 `qwen2_*` 版本。
- **近似版的 pre-tokenizer。** 我們把所有非 ASCII 的 codepoint
  一律當作 `\p{L}` 處理。對於混合各種拼音文字系統（CJK、阿拉伯文、
  斯拉夫文……）的 prompt，tokenization 結果應該仍與參考實作一致；
  只有在涉及 Unicode 標點符號／數字的少數邊角情況下才會不一樣，
  實務上很少遇到。

## 授權

程式碼採用 Public domain / 0-BSD ── 隨你怎麼用都行。
模型權重則仍受其原本 Hugging Face 上的授權條款規範。
