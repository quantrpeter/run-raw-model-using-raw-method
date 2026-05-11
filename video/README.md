# 教學影片：資料結構轉換之旅

`tutorial.mp4` 是一段約 2 分 26 秒、繁體中文字卡的動畫教學，
用九個章節依序展示 `run-raw-model-using-raw-method`
從 prompt 一路產生下一個 token 的過程，並把**每個階段資料結構的形狀變化**畫出來。

`narrate.py` 為這段影片合成廣東話旁白，最後產出帶聲版本 `tutorial_yue.mp4`。
有兩條路：

- **快速路徑**：用 macOS 內置嘅 **Sinji**（粵語）聲做 TTS。
  零安裝、零下載、零參考音檔，幾秒內出片，
  音色比較機械但夠你立刻睇成果。
- **高品質路徑**：用
  [`ASLP-lab/Cosyvoice2-Yue`](https://huggingface.co/ASLP-lab/Cosyvoice2-Yue)
  （CosyVoice2 嘅香港粵語 fine-tune），zero-shot 聲線克隆，
  自然好多但要裝 conda 環境同下載 ~2 GiB 模型。

| 章節 | 主題 | 重點資料結構 |
|------|------|--------------|
| 1 | 片頭 | — |
| 2 | 整體流水線 | `char[] → int32_t[] → float[1536] → float[151936] → int32_t` |
| 3 | GGUF 解析 | header / KV metadata / tensor descriptors / mmap'd tensor data |
| 4 | Tokenizer | byte → unicode 重映射 → regex 切塊 → BPE merge → token id |
| 5 | Embedding lookup | id → `token_embd.weight` 第 id 行 → `float x[1536]` |
| 6 | Transformer block | RMSNorm → Q/K/V 投影 → RoPE → KV cache → GQA Attention → Out proj → SwiGLU FFN |
| 7 | LM head + 取樣 | `x[1536]` → `logits[151936]` → temperature/softmax/top-k/top-p → id |
| 8 | Detokenize | id → `tokens[id]` → 還原 byte remap → stdout bytes |
| 9 | 回顧 | 全部 7 種型別的轉換流程 |

---

## 1. 重新生成影片本體

```bash
# 全片 (1280x720, 30 fps, ~146 秒, ~3.3 MiB)
python3 make_video.py

# 快速預覽 (854x480, 1/3 長度, 用來檢查改動)
python3 make_video.py --quick --out preview.mp4
```

需要 `Pillow` + `ffmpeg`，
以及系統字型 PingFang TC（macOS 內建）或 STHeiti / Hiragino Sans GB 任一。

---

## 2. 加上廣東話旁白（macOS Sinji，最快）

呢個係 zero-setup 嘅做法，唔使裝任何嘢，秒出片。淨係要 macOS + `ffmpeg`：

```bash
cd video
python3 narrate.py --macos-say
# → tutorial_yue.mp4 (~5 MiB, 146 秒)
```

預設用內置嘅 **Sinji**（`zh_HK`）聲。可以調速度或者轉聲：

```bash
python3 narrate.py --macos-say --say-rate 200          # 加快 (預設約 175 wpm)
python3 narrate.py --macos-say --say-voice Sinji        # 顯式指定聲線
```

執行流程：

1. 對每個 scene 用 `say -v Sinji -o scene.aiff <text>` 合成 AIFF
2. 用 `ffmpeg` 轉 24 kHz mono WAV
3. 短咗就 pad silence、長咗就用 atempo 微調 (上限 1.30×)
4. 串成 `narration.wav`
5. 用 `ffmpeg` mux 落 `tutorial.mp4` → `tutorial_yue.mp4`

> 注：Sinji 屬「升級版」朗讀聲；如果系統入面冇，去
> *System Settings → Accessibility → Spoken Content → System Voice → Manage Voices*
> 攞「中文（香港）／Sinji」落嚟。

---

## 3. 加上廣東話旁白（CosyVoice2-Yue，高品質）

聲音明顯自然好多，但要花啲時間裝。

### 3.1 安裝 CosyVoice

```bash
# 把 CosyVoice 倉庫 clone 到本專案隔壁
cd ../..
git clone --recursive https://github.com/FunAudioLLM/CosyVoice
cd CosyVoice
git submodule update --init --recursive

# Python 環境（CosyVoice 對版本很挑，建議用 conda）
conda create -n cosyvoice python=3.10 -y
conda activate cosyvoice
conda install -y -c conda-forge pynini==2.1.5
pip install -r requirements.txt

# 下載粵語模型權重 (~2 GiB)
python -c "
from huggingface_hub import snapshot_download
snapshot_download('ASLP-lab/Cosyvoice2-Yue',
                  local_dir='pretrained_models/Cosyvoice2-Yue')
# 或者用更自然的 storyteller 版本：
# snapshot_download('ASLP-lab/Cosyvoice2-Yue-ZoengJyutGaai',
#                   local_dir='pretrained_models/Cosyvoice2-Yue-ZoengJyutGaai')
"
```

### 3.2 準備一段參考音檔

CosyVoice2 是 zero-shot voice cloning 模型，需要 5–10 秒清晰的廣東話樣本當聲線範本：

```bash
# 例如用 ffmpeg 從你錄好的 .m4a / .mp3 截一段：
ffmpeg -i my_voice.m4a -ss 0 -t 8 -ac 1 -ar 16000 my_voice_8s.wav
```

### 3.3 跑旁白合成

```bash
cd video                        # 回到本資料夾
conda activate cosyvoice

# 模式 A：純粹用 instruct mode（最簡單）
python3 narrate.py --ref-wav /path/to/my_voice_8s.wav

# 模式 B：zero-shot 模式（聲線複製更精準）
python3 narrate.py --ref-wav /path/to/my_voice_8s.wav \
                   --ref-text "你錄音內容嘅準確逐字稿"

# 用更自然嘅 ZoengJyutGaai fine-tune（推薦做教學旁白）
python3 narrate.py --zoeng-jyut-gaai \
                   --ref-wav /path/to/my_voice_8s.wav
```

時間對齊邏輯同 macOS-say 路徑一樣（pad / atempo / 1.30× 上限）。

### 3.4 驗證流水線（不需安裝 CosyVoice）

```bash
python3 narrate.py --dry-run
```

會用「估算長度的靜音」代替真合成，確認 9 個 scene 全部都對得返時間，
最後產出一個冇聲、但時長完全正確的 `tutorial_yue.mp4`。
方便你先驗 narration 文字會唔會超時，先再裝 CosyVoice。

---

## 4. 旁白文字喺邊度改

`narrate.py` 開頭嘅 `NARRATION` list 入面，
每個 scene 一條 entry，包含 `title` / `duration_s` / `text`。
語法寫粵文（嘅、係、喺、咗、唔、哋、攞、而家…），
TTS 合成出嚟先夠地道。

如果改完之後 dry-run 報 "narration too long"，
咁就要再剪短啲；
平均 6 cps（每秒 6 個中文字）係安全範圍。

---

## 5. 檔案總覽

```
video/
├── README.md          ← 你正在睇緊
├── make_video.py      ← 動畫腳本 (PIL + ffmpeg)
├── narrate.py         ← 廣東話旁白 (macOS Sinji 或 CosyVoice2-Yue + ffmpeg)
├── tutorial.mp4       ← 純動畫，無聲
└── tutorial_yue.mp4   ← 動畫 + 廣東話旁白 (跑 narrate.py 之後產生)
```
