"""
Tutorial video generator for `run-raw-model-using-raw-method`.

Renders an animated walkthrough (Traditional Chinese narration / labels) of
how the data structures inside the project are transformed at every stage
of inference, from raw text down to a generated token, and back to text.

The script draws every frame with PIL and pipes raw RGB24 bytes into a
single `ffmpeg` process which encodes them straight to H.264 mp4. No
intermediate frame files are kept on disk.

Usage:

    python3 make_video.py            # writes ./tutorial.mp4
    python3 make_video.py --quick    # 1/3 length, lower resolution (preview)
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Resolution / timing
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 1280, 720
FPS = 30

# Dark slate background with subtle warmth; foreground tokens use accent
# colors that are tuned to be readable on this background.
BG          = (18, 22, 32)
PANEL       = (28, 34, 48)
PANEL_DARK  = (22, 27, 40)
GRID        = (40, 48, 64)
TEXT        = (228, 232, 240)
MUTED       = (150, 160, 180)
ACCENT      = (255, 184, 76)    # warm orange
ACCENT2     = (102, 194, 255)   # cyan blue
ACCENT3     = (160, 220, 130)   # green
ACCENT4     = (240, 120, 160)   # pink
ACCENT5     = (180, 150, 240)   # purple
RED         = (240, 96, 96)
HEAT_HOT    = (255, 120, 80)
HEAT_COLD   = (60, 110, 200)

# ---------------------------------------------------------------------------
# Fonts.  Falls back gracefully if a particular face is not installed.
# ---------------------------------------------------------------------------

CJK_CANDIDATES = [
    "/System/Library/AssetsV2/com_apple_MobileAsset_Font8/"
    "86ba2c91f017a3749571a82f2c6d890ac7ffb2fb.asset/AssetData/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
]
MONO_CANDIDATES = [
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Monaco.ttf",
]

def _first_existing(paths: List[str]) -> str:
    for p in paths:
        if os.path.exists(p):
            return p
    raise RuntimeError(f"No font found in {paths}")

CJK_PATH  = _first_existing(CJK_CANDIDATES)
MONO_PATH = _first_existing(MONO_CANDIDATES)

_font_cache: dict = {}
def font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, mono)
    if key not in _font_cache:
        path = MONO_PATH if mono else CJK_PATH
        _font_cache[key] = ImageFont.truetype(path, size)
    return _font_cache[key]

def _is_cjk(c: str) -> bool:
    """Detect CJK ideographs and CJK punctuation/full-width forms."""
    o = ord(c)
    return ((0x3000 <= o <= 0x303F) or   # CJK Symbols and Punctuation
            (0x3400 <= o <= 0x4DBF) or   # CJK Extension A
            (0x4E00 <= o <= 0x9FFF) or   # CJK Unified Ideographs
            (0xF900 <= o <= 0xFAFF) or   # CJK Compatibility Ideographs
            (0xFF00 <= o <= 0xFFEF))     # Halfwidth/Fullwidth Forms

def has_cjk(s: str) -> bool:
    return any(_is_cjk(c) for c in s)

def _runs(s: str) -> List[Tuple[str, bool]]:
    out: List[Tuple[str, bool]] = []
    cur, cur_cjk = "", False
    for c in s:
        is_cjk = _is_cjk(c)
        if not out and cur == "":
            cur, cur_cjk = c, is_cjk
        elif is_cjk == cur_cjk:
            cur += c
        else:
            out.append((cur, cur_cjk))
            cur, cur_cjk = c, is_cjk
    if cur:
        out.append((cur, cur_cjk))
    return out

def draw_text_mixed(draw: ImageDraw.ImageDraw, xy, text: str,
                    mono_font: ImageFont.FreeTypeFont,
                    cjk_font: ImageFont.FreeTypeFont,
                    fill=TEXT, anchor: str = "lt"):
    """Draw text using mono_font for ASCII and cjk_font for CJK runs.

    Falls back to plain `draw.text` if the string is pure-ASCII or pure-CJK.
    Anchor support is restricted to the combinations we actually use:
    {l,m,r} × {t,m,b}.
    """
    if not has_cjk(text):
        draw.text(xy, text, fill=fill, font=mono_font, anchor=anchor)
        return
    runs = _runs(text)
    # Pick a per-run font and measure width using the reported advance.
    metrics = []
    total_w = 0
    max_asc = 0
    max_dsc = 0
    for s, is_cjk in runs:
        f = cjk_font if is_cjk else mono_font
        # Use the (right - left) of bbox as advance width approximation.
        bb = f.getbbox(s)
        w = bb[2]
        asc, dsc = f.getmetrics()
        max_asc = max(max_asc, asc)
        max_dsc = max(max_dsc, dsc)
        metrics.append((s, f, w))
        total_w += w
    h = max_asc + max_dsc
    x, y = xy
    if anchor[0] == "m":
        x -= total_w / 2
    elif anchor[0] == "r":
        x -= total_w
    if anchor[1] == "m":
        y -= h / 2
    elif anchor[1] == "b":
        y -= h
    # PIL's "lt" anchor draws at top of font; align baseline using max ascent.
    for s, f, w in metrics:
        # vertical alignment per-run using ascent difference
        a, _ = f.getmetrics()
        draw.text((x, y + (max_asc - a)), s, fill=fill, font=f)
        x += w

# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def lerp_color(c1, c2, t: float):
    return tuple(int(lerp(c1[i], c2[i], t)) for i in range(3))

def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 0.5 - 0.5 * math.cos(t * math.pi)

def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3

def clamp01(t: float) -> float:
    return max(0.0, min(1.0, t))

def text_size(s: str, f: ImageFont.FreeTypeFont) -> Tuple[int, int]:
    bbox = f.getbbox(s)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]

def draw_text(draw: ImageDraw.ImageDraw, xy, text, f, fill=TEXT,
              anchor: str = "lt", alpha: float = 1.0):
    if alpha <= 0:
        return
    if alpha < 1.0:
        fill = lerp_color(BG, fill, alpha)
    draw.text(xy, text, fill=fill, font=f, anchor=anchor)

def round_rect(draw, box, radius=8, fill=None, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)

def make_canvas() -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), BG)
    return img

def draw_title_bar(draw: ImageDraw.ImageDraw, scene_no: int, total: int,
                   title: str, subtitle: str = ""):
    round_rect(draw, (0, 0, WIDTH, 64), radius=0, fill=PANEL_DARK)
    f_chap = font(20)
    f_title = font(28)
    f_sub = font(18)
    draw_text(draw, (32, 18), f"第 {scene_no}/{total} 章", f_chap, fill=ACCENT)
    draw_text(draw, (160, 16), title, f_title, fill=TEXT)
    if subtitle:
        draw_text(draw, (160, 46), subtitle, f_sub, fill=MUTED)
    # Progress bar.
    bar_w = 240
    bx0 = WIDTH - 32 - bar_w
    by0 = 30
    draw.rectangle((bx0, by0, bx0 + bar_w, by0 + 6), fill=GRID)
    fill_w = int(bar_w * scene_no / total)
    draw.rectangle((bx0, by0, bx0 + fill_w, by0 + 6), fill=ACCENT)

def draw_caption(draw: ImageDraw.ImageDraw, lines: List[str], alpha: float = 1.0):
    """Bottom caption box with one or more Traditional Chinese lines."""
    if alpha <= 0 or not lines:
        return
    f = font(22)
    line_h = 32
    pad = 16
    h = line_h * len(lines) + pad * 2
    y0 = HEIGHT - h - 24
    y1 = HEIGHT - 24
    panel = lerp_color(BG, PANEL, alpha)
    round_rect(draw, (40, y0, WIDTH - 40, y1), radius=14, fill=panel)
    for i, line in enumerate(lines):
        draw_text(draw, (60, y0 + pad + i * line_h), line, f,
                  fill=lerp_color(BG, TEXT, alpha))

# ---------------------------------------------------------------------------
# Frame renderer pipes RGB24 to ffmpeg.
# ---------------------------------------------------------------------------

class Renderer:
    def __init__(self, out_path: str, w: int, h: int, fps: int):
        self.w, self.h, self.fps = w, h, fps
        self.out_path = out_path
        self.frame_index = 0
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "medium",
            "-crf", "20",
            "-movflags", "+faststart",
            out_path,
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     stderr=subprocess.PIPE)

    def write(self, img: Image.Image) -> None:
        if img.size != (self.w, self.h):
            img = img.resize((self.w, self.h))
        if img.mode != "RGB":
            img = img.convert("RGB")
        assert self.proc.stdin is not None
        self.proc.stdin.write(img.tobytes())
        self.frame_index += 1
        if self.frame_index % self.fps == 0:
            elapsed = self.frame_index / self.fps
            sys.stderr.write(f"\r... rendered {self.frame_index} frames "
                             f"({elapsed:5.1f}s)")
            sys.stderr.flush()

    def close(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        out = self.proc.stderr.read() if self.proc.stderr else b""
        rc = self.proc.wait()
        sys.stderr.write("\n")
        if rc != 0:
            sys.stderr.write(out.decode(errors="replace"))
            raise RuntimeError(f"ffmpeg exited with code {rc}")
        size_mb = os.path.getsize(self.out_path) / (1024 * 1024)
        sys.stderr.write(
            f"wrote {self.out_path} ({self.frame_index} frames, "
            f"{self.frame_index / self.fps:.1f}s, {size_mb:.1f} MiB)\n")


# ---------------------------------------------------------------------------
# Scene base class
# ---------------------------------------------------------------------------

@dataclass
class Scene:
    title: str
    subtitle: str
    duration_s: float
    render: Callable[[ImageDraw.ImageDraw, float, "SceneCtx"], None]


@dataclass
class SceneCtx:
    scene_no: int
    total: int
    fps: int


def render_scene(scene: Scene, scene_no: int, total: int, renderer: Renderer):
    n = max(1, int(scene.duration_s * renderer.fps))
    ctx = SceneCtx(scene_no=scene_no, total=total, fps=renderer.fps)
    sys.stderr.write(f"\n[scene {scene_no}/{total}] {scene.title}  "
                     f"({scene.duration_s:.1f}s, {n} frames)\n")
    for i in range(n):
        t = (i + 0.5) / n            # progress in [0, 1)
        img = make_canvas()
        draw = ImageDraw.Draw(img, "RGBA")
        draw_title_bar(draw, scene_no, total, scene.title, scene.subtitle)
        scene.render(draw, t, ctx)
        renderer.write(img)


# ---------------------------------------------------------------------------
# Reusable visual elements
# ---------------------------------------------------------------------------

def draw_byte_grid(draw, x0: int, y0: int, items: List[str],
                   cell_w: int = 64, cell_h: int = 56, gap: int = 10,
                   highlight: Optional[List[int]] = None,
                   colors: Optional[List[Tuple[int, int, int]]] = None,
                   font_obj: Optional[ImageFont.FreeTypeFont] = None,
                   label_top: Optional[List[str]] = None,
                   alpha_per_cell: Optional[List[float]] = None):
    f = font_obj or font(22, mono=True)
    f_lbl = font(14, mono=True)
    for i, s in enumerate(items):
        cx = x0 + i * (cell_w + gap)
        cy = y0
        a = 1.0 if alpha_per_cell is None else clamp01(alpha_per_cell[i])
        if a <= 0:
            continue
        c = colors[i] if colors else PANEL
        if highlight and i in highlight:
            c = ACCENT
        c = lerp_color(BG, c, a)
        round_rect(draw, (cx, cy, cx + cell_w, cy + cell_h), radius=8,
                   fill=c, outline=lerp_color(BG, GRID, a), width=1)
        tw, th = text_size(s, f)
        fg = TEXT if (highlight and i in highlight) else TEXT
        if highlight and i in highlight:
            fg = (24, 24, 32)
        draw_text(draw, (cx + cell_w / 2, cy + cell_h / 2),
                  s, f, fill=lerp_color(BG, fg, a), anchor="mm")
        if label_top:
            draw_text(draw, (cx + cell_w / 2, cy - 20),
                      label_top[i], f_lbl, fill=lerp_color(BG, MUTED, a),
                      anchor="mm")

def draw_arrow(draw, x0, y0, x1, y1, color=ACCENT, width=3, head=12):
    draw.line((x0, y0, x1, y1), fill=color, width=width)
    # arrowhead
    ang = math.atan2(y1 - y0, x1 - x0)
    a1 = ang + math.radians(150)
    a2 = ang - math.radians(150)
    p1 = (x1 + head * math.cos(a1), y1 + head * math.sin(a1))
    p2 = (x1 + head * math.cos(a2), y1 + head * math.sin(a2))
    draw.polygon([(x1, y1), p1, p2], fill=color)

def vec_color(v: float, vmax: float = 2.5):
    """Map a signed value to a heatmap color (red+ / blue-)."""
    x = max(-1.0, min(1.0, v / vmax))
    if x >= 0:
        return lerp_color(PANEL, HEAT_HOT, x)
    return lerp_color(PANEL, HEAT_COLD, -x)

def draw_vector_strip(draw, x0, y0, w, h, values: List[float],
                      vmax: float = 2.5, label: str = "",
                      label_color = MUTED, border = GRID,
                      alpha: float = 1.0):
    n = len(values)
    cw = w / n
    for i, v in enumerate(values):
        c = vec_color(v, vmax)
        c = lerp_color(BG, c, alpha)
        x1 = x0 + i * cw
        x2 = x0 + (i + 1) * cw
        draw.rectangle((x1, y0, x2, y0 + h), fill=c)
    draw.rectangle((x0, y0, x0 + w, y0 + h),
                   outline=lerp_color(BG, border, alpha), width=1)
    if label:
        draw_text(draw, (x0 + w / 2, y0 - 22), label, font(16),
                  fill=lerp_color(BG, label_color, alpha), anchor="mm")

# ---------------------------------------------------------------------------
# Synthetic deterministic vectors so the same scene draws the same content
# across re-runs; values are arbitrary but visually pleasant.
# ---------------------------------------------------------------------------

def synth_vector(seed: int, n: int, scale: float = 1.5) -> List[float]:
    out = []
    for i in range(n):
        x = math.sin(seed * 0.31 + i * 0.27) + 0.5 * math.sin(seed * 1.13 + i * 0.79)
        out.append(x * scale)
    return out

# ===========================================================================
# Scenes
# ===========================================================================

# ---------- Scene 1: Title -------------------------------------------------

def scene_title(draw, t, ctx):
    fade = ease_in_out(min(1.0, t * 2.5))
    cx = WIDTH // 2
    f_main = font(54)
    f_sub  = font(28)
    f_tag  = font(20, mono=True)
    f_foot = font(20)

    # decorative rings
    for k in range(3):
        r = 80 + k * 120 + 40 * math.sin(t * math.pi * 2 + k)
        col = lerp_color(BG, ACCENT2, 0.08 + 0.04 * k)
        draw.ellipse((cx - r, 360 - r, cx + r, 360 + r), outline=col, width=2)

    draw_text(draw, (cx, 230), "從文字到下一個 Token", f_main,
              fill=lerp_color(BG, TEXT, fade), anchor="mm")
    draw_text(draw, (cx, 290), "資料結構轉換之旅", f_main,
              fill=lerp_color(BG, ACCENT, fade), anchor="mm")

    draw_text(draw, (cx, 380),
              "run-raw-model-using-raw-method 教學影片",
              f_sub, fill=lerp_color(BG, MUTED, fade), anchor="mm")

    pipeline = "prompt → tokenizer → embed → 28× transformer → LM head → sample → token"
    draw_text(draw, (cx, 450), pipeline, f_tag,
              fill=lerp_color(BG, ACCENT2, fade * 0.9), anchor="mm")

    draw_text(draw, (cx, 540),
              "全程純 C 實作，本影片用動畫追蹤每一個張量的形狀變化",
              f_foot, fill=lerp_color(BG, MUTED, fade), anchor="mm")
    draw_text(draw, (cx, 580),
              "Qwen2 / DeepSeek-R1-Distill-1.5B　•　CPU only　•　約 1000 行 C",
              font(18), fill=lerp_color(BG, MUTED, fade * 0.8), anchor="mm")


# ---------- Scene 2: Pipeline overview -------------------------------------

PIPELINE_NODES = [
    ("輸入文字",       "char[]",                   ACCENT),
    ("Tokenizer",      "int32_t ids[N]",           ACCENT2),
    ("Embed",          "float x[1536]",            ACCENT3),
    ("28× block",      "float x[1536] + KV",       ACCENT5),
    ("LM Head",        "float logits[151936]",     ACCENT4),
    ("Sample",         "int32_t id",               RED),
    ("Detokenize",     "char[] (UTF-8)",           ACCENT),
]

def scene_pipeline(draw, t, ctx):
    n = len(PIPELINE_NODES)
    margin = 50
    avail = WIDTH - 2 * margin
    # Make box width responsive: occupy ~75% of available space, gaps fill rest.
    box_w = int(avail * 0.78 / n)
    gap = (avail - n * box_w) / (n - 1)
    y = 280
    box_h = 110

    # animate one node lighting up at a time, then all stay lit.
    progress = t * (n + 0.5)
    for i, (label, shape, col) in enumerate(PIPELINE_NODES):
        x = margin + i * (box_w + gap)
        a = clamp01(progress - i)
        bg = lerp_color(PANEL_DARK, col, 0.25 * ease_out(a))
        round_rect(draw, (x, y, x + box_w, y + box_h),
                   radius=14, fill=bg,
                   outline=lerp_color(GRID, col, ease_out(a)), width=2)

        f_lbl = font(18)
        f_shape = font(14, mono=True)
        # title on top
        for li, line in enumerate(label.split("\n")):
            draw_text(draw, (x + box_w / 2, y + 24 + li * 22), line, f_lbl,
                      fill=TEXT, anchor="mm")
        # shape underneath
        for li, line in enumerate(shape.split("\n")):
            draw_text(draw, (x + box_w / 2, y + box_h + 22 + li * 18),
                      line, f_shape,
                      fill=lerp_color(BG, col, 0.85 * ease_out(a)),
                      anchor="mm")
        # arrow into next
        if i < n - 1:
            ax0 = x + box_w + 4
            ax1 = x + box_w + gap - 4
            ay = y + box_h / 2
            ac = lerp_color(GRID, ACCENT, 0.7 * ease_out(clamp01(progress - i - 0.4)))
            draw_arrow(draw, ax0, ay, ax1, ay, color=ac, width=3, head=10)

    # Caption changes through the scene.
    if t < 0.45:
        cap = ["這就是整條推論流水線。",
               "我們要追蹤的是：每個箭頭兩側，資料結構長什麼樣。"]
    elif t < 0.8:
        cap = ["注意每個方塊下方標示的型別。",
               "從 char[] → int32_t[] → float[1536] → float[151936] → int32_t。"]
    else:
        cap = ["接下來七個章節，會分別把每一個方塊「拆開」來看。"]
    draw_caption(draw, cap, alpha=ease_in_out(clamp01(t * 2)))


# ---------- Scene 3: GGUF file layout --------------------------------------

def scene_gguf(draw, t, ctx):
    # Show a long horizontal "file" being parsed left-to-right.
    file_x = 80
    file_y = 130
    file_w = WIDTH - 160
    file_h = 80

    # Sections (proportional widths).
    sections = [
        ("Header\n24 bytes",                       0.10, ACCENT),
        ("KV metadata\n(超參數 + tokenizer)",       0.22, ACCENT2),
        ("Tensor 描述子\nname/dims/type/offset",     0.22, ACCENT3),
        ("Tensor 資料 (mmap)\nF16/BF16/F32 權重",   0.46, ACCENT4),
    ]

    # Reveal one section at a time.
    nseg = len(sections)
    progress = t * (nseg + 1.5)

    x = file_x
    for i, (label, frac, col) in enumerate(sections):
        w = int(file_w * frac)
        a = ease_out(clamp01(progress - i))
        if a > 0:
            bg = lerp_color(PANEL_DARK, col, 0.30 * a)
            round_rect(draw, (x, file_y, x + w, file_y + file_h), radius=10,
                       fill=bg, outline=lerp_color(GRID, col, a), width=2)
            f_lbl = font(18)
            for li, line in enumerate(label.split("\n")):
                draw_text(draw, (x + w / 2, file_y + 30 + li * 26), line,
                          f_lbl, fill=TEXT, anchor="mm")
        x += w

    # File label.
    draw_text(draw, (file_x, file_y - 36),
              "R1-Distill-1.5B.gguf  ≈ 3.4 GiB", font(20, mono=True),
              fill=ACCENT)
    draw_text(draw, (file_x + file_w, file_y - 36),
              "mmap()  →  零拷貝", font(18), fill=MUTED, anchor="rt")

    # Side panel: detail of currently-active section.
    panel_y = file_y + file_h + 30
    panel_h = HEIGHT - panel_y - 200
    round_rect(draw, (80, panel_y, WIDTH - 80, panel_y + panel_h),
               radius=12, fill=PANEL)

    # Decide which section to detail.
    detail_idx = min(nseg - 1, int(progress))
    if detail_idx == 0:
        rows = [
            ("magic",        "char[4]",  '"GGUF"'),
            ("version",      "uint32",   "3"),
            ("tensor_count", "uint64",   "339"),
            ("kv_count",     "uint64",   "26"),
        ]
        title = "Header（固定 24 bytes）"
    elif detail_idx == 1:
        rows = [
            ("qwen2.embedding_length", "uint32",        "1536"),
            ("qwen2.block_count",      "uint32",        "28"),
            ("qwen2.attention.head_count", "uint32",    "12"),
            ("qwen2.attention.head_count_kv", "uint32", "2"),
            ("tokenizer.ggml.tokens",  "string[151936]", "\"!\", \"\\\"\", ..."),
            ("tokenizer.ggml.merges",  "string[N]",     "\"Ġ t\", \"Ġ a\", ..."),
        ]
        title = "KV metadata（鍵值表）"
    elif detail_idx == 2:
        rows = [
            ("name",   "string", '"blk.0.attn_q.weight"'),
            ("n_dims", "uint32", "2"),
            ("dims",   "uint64[]", "[1536, 1536]"),
            ("type",   "uint32",  "F16 (=1)"),
            ("offset", "uint64",  "0x0001E2C0"),
        ]
        title = "tensor_descriptor（每個張量一筆）"
    else:
        rows = [
            ("blk.0.attn_q.weight", "F16 [1536×1536]",  "4.5 MiB"),
            ("blk.0.attn_k.weight", "F16 [1536×256]",   "0.75 MiB"),
            ("blk.0.ffn_gate.weight","F16 [1536×8960]", "26 MiB"),
            ("token_embd.weight",   "F16 [1536×151936]","445 MiB"),
            ("...",                 "(共 339 個張量)",  "→ mmap 直接指過去"),
        ]
        title = "Tensor 資料區（mmap 之後 data 指標永遠指向這裡）"

    f_h = font(20)
    f_row_mono = font(16, mono=True)
    f_row_cjk = font(16)
    draw_text(draw, (100, panel_y + 14), title, f_h, fill=ACCENT)
    for ri, row in enumerate(rows):
        ry = panel_y + 50 + ri * 22
        cols_x = [110, 460, 720]
        for ci, val in enumerate(row):
            draw_text_mixed(draw, (cols_x[ci], ry), val,
                            f_row_mono, f_row_cjk,
                            fill=TEXT if ci == 0 else MUTED)

    cap = [
        "GGUF 是 self-describing 的單檔格式。",
        "解析就像讀一個 header → KV table → tensor table → mmap raw data 的流水線。",
    ]
    draw_caption(draw, cap, alpha=ease_in_out(clamp01(t * 1.5)))


# ---------- Scene 4: Tokenizer (3 sub-stages) ------------------------------

# We will present a single Chinese+English example so all three sub-stages
# share state.
TOK_EXAMPLE = "Hello 世界"

# Pre-computed UTF-8 bytes of "Hello 世界".
def utf8_bytes(s: str) -> List[int]:
    return list(s.encode("utf-8"))

TOK_BYTES = utf8_bytes(TOK_EXAMPLE)
# Display labels for the bytes.
TOK_BYTE_LABELS = [f"{b:02X}" for b in TOK_BYTES]

# Byte-to-unicode remap matching tiktoken / GPT-2 style: ASCII printable bytes
# remain themselves, all others shift into U+0100..U+02FF area.  Rather than
# render obscure Latin-Extended glyphs that not every font has, we show a
# small hex tag like "·E4·" for bytes >= 0x80; this is honest and visually
# clear.
def remap_label(b: int) -> str:
    if 33 <= b <= 126:
        return chr(b)
    if b == 32:
        return "Ġ"   # GPT-2 marker for space
    if b == 10:
        return "Ċ"
    return f"·{b:02X}·"

TOK_REMAP = [remap_label(b) for b in TOK_BYTES]

# Pre-tokenization splits the *remapped* string into chunks. With our
# example "Hello 世界" the chunks are:
#   "Hello", " 世界"  (regex: \p{L}+, then " "+\p{L}+)
TOK_CHUNK_BOUNDS = [(0, 5), (5, 11)]   # byte indices into TOK_BYTES
TOK_CHUNK_COLORS = [ACCENT2, ACCENT4]

# BPE merges illustrated symbolically: chunk-by-chunk we keep merging the
# lowest-rank pair.  Real merge ranks for this example aren't important for
# the animation; we just need a believable sequence.
TOK_BPE_STAGES = {
    # (chunk_idx) -> list of "states"; each state is a list of symbols.
    0: [
        ["H","e","l","l","o"],
        ["He","l","l","o"],
        ["He","ll","o"],
        ["Hello"],
    ],
    1: [
        ["Ġ","世","界"],     # placeholder for " 世界"
        ["Ġ世","界"],
        ["Ġ世界"],
    ],
}
TOK_FINAL_IDS = [9707, 105373]   # made-up but believable numbers

def scene_tokenizer(draw, t, ctx):
    """3 sub-stages packed into one scene with sub-section bar."""
    sub_count = 3
    sub = min(sub_count - 1, int(t * sub_count))
    sub_t = (t * sub_count) - sub          # 0..1 inside this sub
    sub_t = clamp01(sub_t)

    # sub-stage progress strip
    sx = 80
    sy = 80
    sw = WIDTH - 160
    sh = 24
    seg_w = sw / sub_count
    sub_titles = ["1. Byte → Unicode 重新映射",
                  "2. Pre-tokenization（regex 切塊）",
                  "3. BPE merges → token id"]
    for i in range(sub_count):
        col = ACCENT if i == sub else (ACCENT if i < sub else GRID)
        x0 = sx + i * seg_w + 6
        x1 = sx + (i + 1) * seg_w - 6
        round_rect(draw, (x0, sy, x1, sy + sh), radius=6,
                   fill=lerp_color(PANEL_DARK, col, 0.3))
        c = TEXT if i == sub else MUTED
        draw_text(draw, ((x0 + x1) / 2, sy + sh / 2), sub_titles[i],
                  font(16), fill=c, anchor="mm")

    # input prompt always visible (uses mixed font to render CJK + Latin)
    f_in_mono = font(36, mono=True)
    f_in_cjk = font(36)
    draw_text_mixed(draw, (WIDTH / 2, 140), TOK_EXAMPLE,
                    f_in_mono, f_in_cjk, fill=ACCENT, anchor="mm")
    draw_text(draw, (WIDTH / 2, 185), 'char[] 輸入', font(16),
              fill=MUTED, anchor="mm")

    if sub == 0:
        _tok_sub_remap(draw, sub_t)
    elif sub == 1:
        _tok_sub_pretok(draw, sub_t)
    else:
        _tok_sub_bpe(draw, sub_t)


def _tok_sub_remap(draw, t):
    n = len(TOK_BYTES)
    cw = 56
    gap = 10
    total_w = n * cw + (n - 1) * gap
    x0 = (WIDTH - total_w) // 2
    y_bytes = 240
    y_remap = 360

    # Reveal bytes
    alphas_b = [clamp01(t * (n + 2) - i) for i in range(n)]
    draw_byte_grid(draw, x0, y_bytes, TOK_BYTE_LABELS,
                   cell_w=cw, cell_h=46, gap=gap,
                   colors=[PANEL] * n, alpha_per_cell=alphas_b,
                   font_obj=font(18, mono=True),
                   label_top=[f"#{i}" for i in range(n)])
    draw_text(draw, (x0 - 14, y_bytes + 23), "byte[]", font(18, mono=True),
              fill=MUTED, anchor="rm")

    # arrows
    for i in range(n):
        a = clamp01(t * (n + 2) - i - 0.4)
        if a > 0:
            cx = x0 + i * (cw + gap) + cw / 2
            ay0 = y_bytes + 50
            ay1 = y_remap - 6
            col = lerp_color(GRID, ACCENT, ease_out(a))
            draw_arrow(draw, cx, ay0, cx, ay1, color=col, width=2, head=8)

    # Remapped codepoints
    alphas_r = [clamp01(t * (n + 2) - i - 0.6) for i in range(n)]
    colors_r = []
    for b in TOK_BYTES:
        if 33 <= b <= 126:
            colors_r.append(lerp_color(PANEL, ACCENT3, 0.45))
        elif b == 32:
            colors_r.append(lerp_color(PANEL, ACCENT, 0.5))
        else:
            colors_r.append(lerp_color(PANEL, ACCENT4, 0.55))
    # ASCII chars use big 28pt CJK font; "·HH·" hex tags use smaller mono.
    draw_byte_grid(draw, x0, y_remap, TOK_REMAP,
                   cell_w=cw, cell_h=56, gap=gap,
                   colors=colors_r, alpha_per_cell=alphas_r,
                   font_obj=font(20, mono=True))
    draw_text(draw, (x0 - 14, y_remap + 28),
              "char[]\n可列印\nUnicode", font(14), fill=MUTED, anchor="rm")

    cap = [
        "每個 byte 0..255 映射成一個 *可列印* 的 Unicode codepoint，",
        "讓 BPE 在純文字空間運作（空白 → 'Ġ'，換行 → 'Ċ'，非 ASCII → U+0100 區）。",
    ]
    draw_caption(draw, cap, alpha=clamp01(t * 2))


def _tok_sub_pretok(draw, t):
    # show the remapped string then partition with colored brackets
    n = len(TOK_BYTES)
    cw = 56
    gap = 10
    total_w = n * cw + (n - 1) * gap
    x0 = (WIDTH - total_w) // 2
    y = 280

    # base cells (faded)
    draw_byte_grid(draw, x0, y, TOK_REMAP,
                   cell_w=cw, cell_h=56, gap=gap,
                   colors=[PANEL] * n, font_obj=font(20, mono=True))

    # progressively color chunks
    show_chunks = ease_out(clamp01(t * 1.5))
    for ci, (a, b) in enumerate(TOK_CHUNK_BOUNDS):
        col = TOK_CHUNK_COLORS[ci]
        prog = clamp01(show_chunks * len(TOK_CHUNK_BOUNDS) - ci)
        for i in range(a, b):
            cx0 = x0 + i * (cw + gap)
            cy0 = y
            c = lerp_color(PANEL, col, 0.55 * prog)
            round_rect(draw, (cx0, cy0, cx0 + cw, cy0 + 56), radius=8,
                       fill=c, outline=lerp_color(GRID, col, prog), width=2)
            draw_text(draw, (cx0 + cw / 2, cy0 + 28), TOK_REMAP[i],
                      font(20, mono=True), fill=TEXT, anchor="mm")

        # bracket below
        bx0 = x0 + a * (cw + gap)
        bx1 = x0 + (b - 1) * (cw + gap) + cw
        by0 = y + 70
        bcol = lerp_color(BG, col, prog)
        draw.line((bx0, by0, bx1, by0), fill=bcol, width=4)
        draw.line((bx0, by0, bx0, by0 - 8), fill=bcol, width=4)
        draw.line((bx1, by0, bx1, by0 - 8), fill=bcol, width=4)
        draw_text(draw, ((bx0 + bx1) / 2, by0 + 28),
                  f"chunk #{ci}",
                  font(18, mono=True), fill=bcol, anchor="mm")

    # show simplified regex on the right
    rx = 80
    ry = 420
    rw = WIDTH - 160
    rh = 130
    round_rect(draw, (rx, ry, rx + rw, ry + rh), radius=12, fill=PANEL_DARK)
    f_h = font(18)
    f_re = font(15, mono=True)
    draw_text(draw, (rx + 20, ry + 14), "GPT-4 / Qwen2 pre-tokenize regex（手寫 codepoint 分類器近似）",
              f_h, fill=ACCENT)
    regex_lines = [
        (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",      "縮寫"),
        (r"[^\r\n\p{L}\p{N}]?\p{L}+",          "字母片段"),
        (r" ?[^\s\p{L}\p{N}]+[\r\n]*",         "標點"),
        (r"\p{N}{1,3} | \s*[\r\n]+ | \s+",     "數字／換行／空白"),
    ]
    for i, (rgx, ann) in enumerate(regex_lines):
        ly = ry + 44 + i * 20
        draw_text(draw, (rx + 20, ly), rgx, f_re, fill=TEXT)
        draw_text(draw, (rx + 360, ly), "← " + ann, font(15),
                  fill=MUTED)

    cap = [
        "Pre-tokenization 用 regex 把字串切成「BPE 不能跨越的塊」。",
        "我們手寫 codepoint 分類器（letter/digit/space/newline/other），",
        "由上而下 greedy 比對每個分支。",
    ]
    draw_caption(draw, cap, alpha=clamp01(t * 2))


def _tok_sub_bpe(draw, t):
    # We animate two chunks side-by-side, going through their merge stages.
    chunks = list(TOK_BPE_STAGES.items())
    n_chunks = len(chunks)
    panel_h = 200
    panel_w = (WIDTH - 80 * (n_chunks + 1)) // n_chunks
    y = 220
    for ci, (idx, stages) in enumerate(chunks):
        px = 80 + ci * (panel_w + 80)
        round_rect(draw, (px, y, px + panel_w, y + panel_h), radius=12,
                   fill=PANEL_DARK,
                   outline=TOK_CHUNK_COLORS[ci], width=2)
        draw_text(draw, (px + 14, y + 12), f"chunk #{idx}", font(18),
                  fill=TOK_CHUNK_COLORS[ci])

        # progress through stages of this chunk
        # Spread overall t between chunks: chunk0 first half, chunk1 second.
        local_t = clamp01(t * 2 - ci)
        n_stages = len(stages)
        stage_idx = min(n_stages - 1, int(local_t * n_stages))
        symbols = stages[stage_idx]

        cw = 78
        gap = 10
        total = len(symbols) * cw + (len(symbols) - 1) * gap
        sx = px + (panel_w - total) // 2
        sy = y + 70
        for i, s in enumerate(symbols):
            x0 = sx + i * (cw + gap)
            new_pair = (stage_idx > 0 and len(symbols) < len(stages[stage_idx - 1])
                        and i < len(symbols))
            # find which symbol is "new" by comparing with prev stage
            is_new = False
            if stage_idx > 0:
                prev = stages[stage_idx - 1]
                # heuristic: the merged pair appears at the same logical position
                pos = 0
                cum = 0
                for ps in prev:
                    if cum + 1 == i + 1:
                        pass
                    cum += 1
                # simpler: highlight the longest symbol if it's new
                if len(s) > 1 and (i >= len(prev) - 1 or s != prev[i]):
                    is_new = True
            col = ACCENT if is_new else PANEL
            round_rect(draw, (x0, sy, x0 + cw, sy + 60), radius=8, fill=col,
                       outline=GRID, width=1)
            fg = (24, 24, 32) if is_new else TEXT
            # Symbols may contain CJK ("世", "界") — use the mixed renderer.
            draw_text_mixed(draw, (x0 + cw / 2, sy + 30), s,
                            font(24, mono=True), font(24),
                            fill=fg, anchor="mm")

        # stage indicator
        draw_text(draw, (px + panel_w - 14, y + 12),
                  f"step {stage_idx + 1}/{n_stages}",
                  font(14, mono=True), fill=MUTED, anchor="rt")

    # Final token id strip appears after both chunks are done.
    final_alpha = ease_out(clamp01(t * 2 - 1.7))
    if final_alpha > 0:
        fy = 470
        cw = 160
        gap = 30
        total = len(TOK_FINAL_IDS) * cw + (len(TOK_FINAL_IDS) - 1) * gap
        fx = (WIDTH - total) // 2
        for i, tid in enumerate(TOK_FINAL_IDS):
            x0 = fx + i * (cw + gap)
            col = lerp_color(BG, ACCENT, final_alpha)
            round_rect(draw, (x0, fy, x0 + cw, fy + 70), radius=12,
                       fill=lerp_color(PANEL_DARK, col, 0.4),
                       outline=col, width=2)
            draw_text(draw, (x0 + cw / 2, fy + 28),
                      f"id = {tid}", font(22, mono=True),
                      fill=lerp_color(BG, TEXT, final_alpha), anchor="mm")
            sym = TOK_BPE_STAGES[i][-1][0]
            draw_text_mixed(draw, (x0 + cw / 2, fy + 52),
                            f'"{sym}"', font(16, mono=True), font(16),
                            fill=lerp_color(BG, MUTED, final_alpha),
                            anchor="mm")
        draw_text(draw, (WIDTH / 2, fy + 90),
                  "→ int32_t ids[2]   (送進 qwen2_forward)",
                  font(18, mono=True),
                  fill=lerp_color(BG, ACCENT3, final_alpha), anchor="mm")

    cap = [
        "在每個 chunk 內，雙向鏈結串列維護 symbols；",
        "反覆找出 rank 最小的相鄰配對並合併，直到沒有可用的 merge。",
        "最後查 vocab → 兩個整數 token id。",
    ]
    draw_caption(draw, cap, alpha=clamp01(t * 1.5))


# ---------- Scene 5: Embedding lookup --------------------------------------

def scene_embed(draw, t, ctx):
    # Show: token id 9707 → row index into a [n_vocab × n_embd] matrix → x[1536]

    # The big matrix on the left (sized to leave room for the bottom caption).
    mx, my = 100, 120
    mw, mh = 320, 280
    round_rect(draw, (mx, my, mx + mw, my + mh), radius=8, fill=PANEL_DARK,
               outline=GRID, width=1)
    draw_text(draw, (mx + mw / 2, my - 22),
              "token_embd.weight   F16  [n_embd × n_vocab]",
              font(18, mono=True), fill=ACCENT, anchor="mm")
    draw_text(draw, (mx + mw / 2, my + mh + 22),
              "shape = [1536, 151936]   ≈ 445 MiB",
              font(16, mono=True), fill=MUTED, anchor="mm")

    # draw a faint grid representing rows (n_vocab) × columns (n_embd)
    rows = 32
    cols = 24
    cellw = mw / cols
    cellh = mh / rows
    for r in range(rows):
        for c in range(cols):
            v = math.sin(r * 0.31 + c * 0.27) * 1.4
            col = vec_color(v)
            x0 = mx + c * cellw
            y0 = my + r * cellh
            draw.rectangle((x0, y0, x0 + cellw - 1, y0 + cellh - 1), fill=col)

    # The "selected row" — highlight as it moves to the chosen row.
    target_row = 14
    progress = ease_out(clamp01(t * 1.4))
    cur_row = int(rows * (target_row / rows) * progress + (1 - progress) * 0)
    cur_row = max(0, min(rows - 1, cur_row))
    # animate from row 0 to target_row
    cur_row = int(round(target_row * progress))
    ry0 = my + cur_row * cellh
    ry1 = ry0 + cellh
    draw.rectangle((mx, ry0, mx + mw, ry1),
                   outline=ACCENT, width=3)

    # token id label
    f_id = font(28, mono=True)
    draw_text(draw, (mx + mw / 2, my + mh + 60),
              f"id = {TOK_FINAL_IDS[0]}",
              f_id, fill=ACCENT, anchor="mm")

    # arrow to vector
    ax0 = mx + mw + 20
    ay = ry0 + cellh / 2
    ax1 = WIDTH - 460
    arrow_a = ease_out(clamp01(t * 2 - 0.6))
    if arrow_a > 0:
        draw_arrow(draw, ax0, ay, ax1, ay,
                   color=lerp_color(BG, ACCENT, arrow_a), width=4, head=14)
        draw_text(draw, ((ax0 + ax1) / 2, ay - 24),
                  "row[14] 取出 1536 個值",
                  font(18), fill=lerp_color(BG, MUTED, arrow_a), anchor="mm")

    # The output vector x[1536] on the right.
    vx = WIDTH - 440
    vy = 260
    vw = 360
    vh = 60
    vec_a = ease_out(clamp01(t * 2 - 1.0))
    if vec_a > 0:
        vec_vals = synth_vector(seed=14, n=128)
        draw_vector_strip(draw, vx, vy, vw, vh, vec_vals,
                          label="float x[1536]   ← 第一個 transformer block 的輸入",
                          alpha=vec_a)
        # bracket showing dim
        draw.line((vx, vy + vh + 12, vx + vw, vy + vh + 12),
                  fill=lerp_color(BG, ACCENT3, vec_a), width=3)
        draw.line((vx, vy + vh + 12, vx, vy + vh + 4),
                  fill=lerp_color(BG, ACCENT3, vec_a), width=3)
        draw.line((vx + vw, vy + vh + 12, vx + vw, vy + vh + 4),
                  fill=lerp_color(BG, ACCENT3, vec_a), width=3)
        draw_text(draw, (vx + vw / 2, vy + vh + 30),
                  "n_embd = 1536", font(16, mono=True),
                  fill=lerp_color(BG, ACCENT3, vec_a), anchor="mm")

    cap = [
        "Embedding 不是矩陣乘法，只是「拿 row」。",
        "id → token_embd.weight 的第 id 行 → 1536 維 float 向量。",
    ]
    draw_caption(draw, cap, alpha=clamp01(t * 2))


# ---------- Scene 6: One transformer block ---------------------------------

def scene_transformer_block(draw, t, ctx):
    """
    A long scene that walks through one block:
      RMSNorm → Q,K,V proj → RoPE → KV cache append → GQA attention
      → output proj + residual → RMSNorm → SwiGLU FFN → residual.

    We split [0, 1] into ~7 sub-steps and highlight one at a time on a
    flowchart, while a "live" mini-display below shows the data structure
    being transformed at that step.
    """
    # ---- flowchart layout (small boxes connected vertically/zig-zag) ----
    steps = [
        "RMSNorm",
        "Q, K, V 投影 (matmul + bias)",
        "RoPE 旋轉",
        "KV cache append",
        "GQA Attention",
        "Out proj + 殘差",
        "RMSNorm + SwiGLU FFN + 殘差",
    ]
    nstep = len(steps)
    ph = 50
    pw = 250
    margin = 80
    gap = (HEIGHT - 130 - 230 - nstep * ph) / (nstep - 1)

    cur = min(nstep - 1, int(t * nstep))
    cur_t = (t * nstep) - cur

    for i, name in enumerate(steps):
        py = 130 + i * (ph + gap)
        active = (i == cur)
        done = (i < cur)
        col = ACCENT if active else (ACCENT3 if done else GRID)
        bg = lerp_color(PANEL_DARK, col, 0.35 if active else 0.18)
        round_rect(draw, (margin, py, margin + pw, py + ph),
                   radius=10, fill=bg, outline=col,
                   width=3 if active else 1)
        draw_text(draw, (margin + pw / 2, py + ph / 2),
                  f"{i + 1}. {name}", font(16),
                  fill=TEXT if active or done else MUTED, anchor="mm")
        if i < nstep - 1:
            ax = margin + pw / 2
            draw.line((ax, py + ph + 4, ax, py + ph + gap - 4),
                      fill=GRID, width=2)

    # ---- detail panel on the right ----
    dx = margin + pw + 60
    dw = WIDTH - dx - 60
    dy = 130
    # No caption is drawn in this scene, so the panel can use the full bottom.
    dh = HEIGHT - 50 - dy
    round_rect(draw, (dx, dy, dx + dw, dy + dh), radius=12, fill=PANEL_DARK)
    draw_text(draw, (dx + 16, dy + 12), f"step {cur + 1}: {steps[cur]}",
              font(20), fill=ACCENT)

    if cur == 0:
        _tb_rmsnorm(draw, dx, dy, dw, dh, cur_t)
    elif cur == 1:
        _tb_qkv(draw, dx, dy, dw, dh, cur_t)
    elif cur == 2:
        _tb_rope(draw, dx, dy, dw, dh, cur_t)
    elif cur == 3:
        _tb_kvcache(draw, dx, dy, dw, dh, cur_t)
    elif cur == 4:
        _tb_attention(draw, dx, dy, dw, dh, cur_t)
    elif cur == 5:
        _tb_outproj(draw, dx, dy, dw, dh, cur_t)
    else:
        _tb_ffn(draw, dx, dy, dw, dh, cur_t)

    # block info top right
    draw_text_mixed(draw, (WIDTH - 80, 90),
                    "for L in 0..27   (28 個一模一樣的 block)",
                    font(16, mono=True), font(16),
                    fill=MUTED, anchor="rt")


def _tb_rmsnorm(draw, dx, dy, dw, dh, t):
    # x → x * w / sqrt(mean(x^2) + eps)
    in_y = dy + 70
    out_y = dy + 230
    vw = dw - 80
    raw = synth_vector(seed=14, n=128, scale=1.6)
    norm = synth_vector(seed=33, n=128, scale=1.0)

    draw_vector_strip(draw, dx + 40, in_y, vw, 50, raw,
                      label="輸入 x  [1536]", alpha=1.0)

    # animate equation appearing
    f = font(20, mono=True)
    eqn = "y = x · w / √(mean(x²) + 1e-6)"
    draw_text(draw, (dx + dw / 2, in_y + 90), eqn, f,
              fill=lerp_color(BG, ACCENT2, ease_out(clamp01(t * 2))),
              anchor="mm")

    a = ease_out(clamp01(t * 2 - 0.6))
    draw_vector_strip(draw, dx + 40, out_y, vw, 50, norm,
                      label="輸出 y  [1536]   (數值範圍被縮回 ~1)", alpha=a)


def _tb_qkv(draw, dx, dy, dw, dh, t):
    # input vector x[1536] -> Q[1536], K[256], V[256]
    in_x = dx + 40
    in_y = dy + 70
    vw = dw - 80
    x = synth_vector(seed=42, n=128, scale=1.0)
    draw_vector_strip(draw, in_x, in_y, vw, 40, x,
                      label="x  [1536]", alpha=1.0)

    # three matmul boxes
    box_w = (vw - 40) // 3
    by = in_y + 90
    bh = 56
    labels = [("W_q  [1536×1536]", "Q  [1536]\n=12 heads × 128", ACCENT2),
              ("W_k  [1536×256]",  "K  [256]\n=2 heads × 128",   ACCENT3),
              ("W_v  [1536×256]",  "V  [256]\n=2 heads × 128",   ACCENT4)]
    for i, (mat, out, col) in enumerate(labels):
        a = ease_out(clamp01(t * 3 - i * 0.4))
        if a <= 0:
            continue
        bx = in_x + i * (box_w + 20)
        round_rect(draw, (bx, by, bx + box_w, by + bh), radius=8,
                   fill=lerp_color(PANEL_DARK, col, 0.3 * a),
                   outline=lerp_color(GRID, col, a), width=2)
        draw_text(draw, (bx + box_w / 2, by + 18),
                  f"matmul + bias", font(15, mono=True),
                  fill=lerp_color(BG, TEXT, a), anchor="mm")
        draw_text(draw, (bx + box_w / 2, by + 38),
                  mat, font(13, mono=True),
                  fill=lerp_color(BG, MUTED, a), anchor="mm")

        # output vector
        out_y = by + bh + 30
        out_n = 96 if i == 0 else 32
        oh = 36
        ovec = synth_vector(seed=100 + i, n=out_n, scale=1.2)
        draw_vector_strip(draw, bx, out_y, box_w, oh, ovec,
                          label="", alpha=a)
        for li, line in enumerate(out.split("\n")):
            draw_text(draw, (bx + box_w / 2, out_y + oh + 18 + li * 16),
                      line, font(13, mono=True),
                      fill=lerp_color(BG, col, a), anchor="mm")

    # GQA note
    note_a = ease_out(clamp01(t * 2 - 1.2))
    if note_a > 0:
        ny = by + bh + 130
        draw_text(draw, (dx + dw / 2, ny),
                  "Grouped-Query Attention：每 6 顆 Q head 共用 1 顆 KV head",
                  font(15), fill=lerp_color(BG, ACCENT, note_a), anchor="mm")


def _tb_rope(draw, dx, dy, dw, dh, t):
    # Show pairs (d, d+head_dim/2) being rotated by an angle that depends
    # on position.  We illustrate one head's worth: head_dim = 128 → 64 pairs.

    # One head: draw 8 pairs as little 2D dots being rotated.
    npairs = 8
    pad = 30
    cw = (dw - 2 * pad) // npairs
    cy = dy + 110
    radius = 26
    pos = 4   # made-up token position
    f = font(14, mono=True)
    f_lbl = font(13, mono=True)
    f_h = font(16)
    draw_text(draw, (dx + dw / 2, dy + 60),
              "RoPE：每一對 (Q[d], Q[d+64]) 在 2D 平面上轉 θᵢ 角",
              f_h, fill=ACCENT2, anchor="mm")

    base = 10000.0
    for i in range(npairs):
        cx = dx + pad + i * cw + cw / 2
        # show the unit circle
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius),
                     outline=GRID, width=1)
        # axes
        draw.line((cx - radius, cy, cx + radius, cy), fill=lerp_color(BG, GRID, 0.7), width=1)
        draw.line((cx, cy - radius, cx, cy + radius), fill=lerp_color(BG, GRID, 0.7), width=1)
        # angle for this pair
        theta_i = pos / (base ** (2 * i / 128.0))
        # animate from 0 to theta_i
        ang = theta_i * ease_out(clamp01(t * 1.6))
        # before vector (faded blue)
        bx = cx + radius * math.cos(0)
        by = cy + radius * math.sin(0)
        draw.line((cx, cy, bx, by), fill=lerp_color(BG, ACCENT2, 0.5), width=2)
        # after vector (orange)
        ax = cx + radius * math.cos(ang)
        ay = cy + radius * math.sin(ang)
        draw.line((cx, cy, ax, ay), fill=ACCENT, width=3)
        draw_text(draw, (cx, cy + radius + 18),
                  f"i={i}", f_lbl, fill=MUTED, anchor="mm")

    # bottom note
    draw_text(draw, (dx + dw / 2, dy + dh - 90),
              f"position pos={pos}     θᵢ = pos / 10000^(2i / head_dim)",
              font(15, mono=True), fill=ACCENT3, anchor="mm")
    draw_text(draw, (dx + dw / 2, dy + dh - 60),
              "對 K 也做同樣的旋轉，讓 attention 知道 token 的相對位置",
              font(15), fill=MUTED, anchor="mm")


def _tb_kvcache(draw, dx, dy, dw, dh, t):
    # 3D-ish view: one panel per layer, inside is a pos × kv_dim grid.
    # We just show the "current layer", animate the new K/V columns being
    # written into column = pos.

    f_h = font(16)
    draw_text(draw, (dx + dw / 2, dy + 60),
              "KV cache  shape = [n_layer × n_ctx × n_head_kv × head_dim]",
              f_h, fill=ACCENT2, anchor="mm")
    draw_text(draw, (dx + dw / 2, dy + 84),
              "= [28 × 2048 × 2 × 128]   ≈ 117 MB",
              font(15, mono=True), fill=MUTED, anchor="mm")

    # 2D grid: rows = head_dim (32 shown), cols = pos slots
    rows = 16
    cols = 32
    gx = dx + 60
    gy = dy + 120
    gw = dw - 120
    gh = 200
    cellw = gw / cols
    cellh = gh / rows

    # current pos
    pos = int(8 + t * 12)
    pos = max(0, min(cols - 1, pos))

    for c in range(cols):
        for r in range(rows):
            x0 = gx + c * cellw
            y0 = gy + r * cellh
            if c < pos:
                v = math.sin(c * 0.3 + r * 0.4) * 1.0
                col = vec_color(v, vmax=1.5)
                draw.rectangle((x0, y0, x0 + cellw - 1, y0 + cellh - 1), fill=col)
            elif c == pos:
                # being filled now (animated from top to bottom of the column)
                fill_h = ease_out(clamp01(t * 4 % 1)) if False else 1.0
                v = math.sin(c * 0.3 + r * 0.4) * 1.0
                col = vec_color(v, vmax=1.5)
                draw.rectangle((x0, y0, x0 + cellw - 1, y0 + cellh - 1), fill=col)
            else:
                draw.rectangle((x0, y0, x0 + cellw - 1, y0 + cellh - 1),
                               fill=PANEL)
    # outline of current column
    cx0 = gx + pos * cellw
    cx1 = cx0 + cellw
    draw.rectangle((cx0 - 1, gy - 1, cx1 + 1, gy + gh + 1),
                   outline=ACCENT, width=2)

    draw_text(draw, (gx, gy + gh + 16), "pos →", font(14, mono=True),
              fill=MUTED)
    draw_text(draw, (gx - 40, gy + gh / 2), "head_dim", font(14, mono=True),
              fill=MUTED, anchor="mm")
    draw_text_mixed(draw, (gx + gw, gy + gh + 16),
                    f"當前 pos = {pos}   (新算出的 K, V 寫進這一欄)",
                    font(14, mono=True), font(14),
                    fill=ACCENT, anchor="rt")

    draw_text(draw, (dx + dw / 2, dy + dh - 70),
              "K cache 與 V cache 各一份，下一個 token 不需要重算之前的 K/V。",
              font(15), fill=MUTED, anchor="mm")


def _tb_attention(draw, dx, dy, dw, dh, t):
    # 12 query heads, 2 KV heads (group size 6).  For one query head:
    #   scores[pos+1] = softmax( Q · K_cache^T / sqrt(128) )
    #   out = scores · V_cache

    f_h = font(16)
    draw_text(draw, (dx + dw / 2, dy + 60),
              "for h in 0..11:   kv_h = h // 6;   "
              "scores = softmax(Q[h]·K[kv_h]ᵀ / √128)",
              f_h, fill=ACCENT2, anchor="mm")

    # 12 head circles on top, mapped to 2 kv heads below
    cy_q = dy + 110
    cy_kv = dy + 200
    qrad = 14
    kvrad = 24
    qx0 = dx + 80
    qx1 = dx + dw - 80
    kvx0 = dx + dw / 2 - 100
    kvx1 = dx + dw / 2 + 100
    for h in range(12):
        x = qx0 + (qx1 - qx0) * h / 11
        active = int(t * 13)
        a = 1.0 if h <= active else 0.3
        col = lerp_color(BG, ACCENT, a)
        draw.ellipse((x - qrad, cy_q - qrad, x + qrad, cy_q + qrad),
                     fill=col, outline=GRID)
        draw_text(draw, (x, cy_q), f"{h}", font(12, mono=True),
                  fill=(20, 20, 20), anchor="mm")
        # line to kv head
        kvh = h // 6
        kvx = kvx0 if kvh == 0 else kvx1
        line_a = 0.6 if h <= active else 0.15
        draw.line((x, cy_q + qrad, kvx, cy_kv - kvrad),
                  fill=lerp_color(BG, ACCENT2, line_a), width=1)
    for kvh in range(2):
        kvx = kvx0 if kvh == 0 else kvx1
        draw.ellipse((kvx - kvrad, cy_kv - kvrad,
                      kvx + kvrad, cy_kv + kvrad),
                     fill=ACCENT3, outline=GRID)
        draw_text(draw, (kvx, cy_kv), f"KV{kvh}", font(12, mono=True),
                  fill=(20, 20, 20), anchor="mm")

    # show attention scores for one query head — a horizontal heat strip
    sy = dy + 280
    swid = dw - 100
    sx = dx + 50
    sh = 30
    n_pos = 24
    # scores: gaussian-like over positions
    cur_pos = n_pos - 1
    scores = []
    peak = (n_pos - 1) * (0.3 + 0.5 * t)
    for i in range(n_pos):
        d = i - peak
        s = math.exp(-d * d / 8.0)
        scores.append(s)
    s_sum = sum(scores)
    scores = [s / s_sum for s in scores]
    cw = swid / n_pos
    for i, s in enumerate(scores):
        c = lerp_color(PANEL_DARK, ACCENT, min(1.0, s * 4))
        draw.rectangle((sx + i * cw, sy, sx + (i + 1) * cw - 1, sy + sh),
                       fill=c)
    draw.rectangle((sx, sy, sx + swid, sy + sh), outline=GRID, width=1)
    draw_text_mixed(draw, (sx, sy - 18), "softmax 後的 attention scores",
                    font(14, mono=True), font(14), fill=ACCENT)
    draw_text(draw, (sx + swid, sy + sh + 18),
              f"length = pos+1 = {n_pos}",
              font(14, mono=True), fill=MUTED, anchor="rt")

    # output vector
    out_y = sy + 70
    ovec = synth_vector(seed=77, n=128, scale=1.0)
    draw_vector_strip(draw, sx, out_y, swid, 30, ovec,
                      label="輸出 = scores · V_cache  →  累加進對應 head 的 128 維")


def _tb_outproj(draw, dx, dy, dw, dh, t):
    # x[1536] = W_o · attn_out + x  (residual)
    in_y = dy + 80
    vw = dw - 80
    attn = synth_vector(seed=88, n=128, scale=1.0)
    res = synth_vector(seed=14, n=128, scale=1.0)
    out = synth_vector(seed=99, n=128, scale=1.2)
    draw_vector_strip(draw, dx + 40, in_y, vw, 40, attn,
                      label="attention 輸出 = concat(12 heads × 128) = [1536]")
    draw_text(draw, (dx + dw / 2, in_y + 70),
              "× W_o  [1536×1536]   (沒有 bias)",
              font(15, mono=True),
              fill=lerp_color(BG, ACCENT2, ease_out(clamp01(t * 2))),
              anchor="mm")
    draw_vector_strip(draw, dx + 40, in_y + 110, vw, 40, out,
                      label="proj  [1536]",
                      alpha=ease_out(clamp01(t * 2 - 0.4)))
    # residual sum
    draw_text(draw, (dx + dw / 2, in_y + 180), "+",
              font(28), fill=ACCENT, anchor="mm")
    draw_vector_strip(draw, dx + 40, in_y + 210, vw, 40, res,
                      label="原本的 x  (residual)",
                      alpha=ease_out(clamp01(t * 2 - 0.7)))

    final = ease_out(clamp01(t * 2 - 1.0))
    sumv = [proj_v + res_v for proj_v, res_v in zip(out, res)]
    draw_vector_strip(draw, dx + 40, in_y + 290, vw, 50, sumv,
                      label="新的 x  [1536]   ← 帶著 attention 結果繼續往下走",
                      alpha=final)


def _tb_ffn(draw, dx, dy, dw, dh, t):
    in_y = dy + 60
    vw = dw - 80
    x = synth_vector(seed=14, n=128, scale=1.0)
    gate = synth_vector(seed=21, n=128, scale=1.4)
    up = synth_vector(seed=42, n=128, scale=1.4)
    silu_g = [v / (1 + math.exp(-v)) for v in gate]   # silu
    mid = [a * b for a, b in zip(silu_g, up)]
    down = synth_vector(seed=33, n=128, scale=1.0)

    row_gap = 70   # vertical step between rows
    half = (vw - 40) // 2

    draw_vector_strip(draw, dx + 40, in_y, vw, 30, x,
                      label="rmsnorm(x)  [1536]")

    # two parallel 1536→8960 projections
    a1 = ease_out(clamp01(t * 3))
    a2 = ease_out(clamp01(t * 3 - 0.2))
    y1 = in_y + row_gap
    draw_vector_strip(draw, dx + 40, y1, half, 30, gate,
                      label="gate = x · W_gate  [8960]", alpha=a1)
    draw_vector_strip(draw, dx + 40 + half + 40, y1, half, 30, up,
                      label="up   = x · W_up    [8960]", alpha=a2)

    # silu gate
    a3 = ease_out(clamp01(t * 3 - 0.5))
    y2 = y1 + row_gap
    draw_vector_strip(draw, dx + 40, y2, half, 30, silu_g,
                      label="silu(gate)", alpha=a3)
    draw_text(draw, (dx + 40 + half + 20, y2 + 15), "×",
              font(28), fill=lerp_color(BG, ACCENT, a3), anchor="mm")
    draw_vector_strip(draw, dx + 40 + half + 40, y2, half, 30, up,
                      label="up", alpha=a3)

    # multiplied
    a4 = ease_out(clamp01(t * 3 - 0.9))
    y3 = y2 + row_gap
    draw_vector_strip(draw, dx + 40, y3, vw, 30, mid,
                      label="silu(gate) × up  [8960]", alpha=a4)

    # down projection: arrow + label between rows
    a5 = ease_out(clamp01(t * 3 - 1.3))
    y4 = y3 + 55
    draw_text(draw, (dx + dw / 2, y4),
              "× W_down  [8960×1536]",
              font(15, mono=True),
              fill=lerp_color(BG, ACCENT2, a5),
              anchor="mm")
    y5 = y4 + 60
    draw_vector_strip(draw, dx + 40, y5, vw, 40,
                      [d + xv for d, xv in zip(down, x)],
                      label="down( ... ) + 殘差 = 新的 x  [1536]", alpha=a5)


# ---------- Scene 7: LM head + sampling ------------------------------------

def scene_lmhead(draw, t, ctx):
    # x[1536] -> logits[151936] -> softmax -> top-k -> top-p -> sample id

    # final rmsnorm + LM head
    x = synth_vector(seed=14, n=128, scale=1.0)
    in_y = 110
    draw_vector_strip(draw, 80, in_y, WIDTH - 160, 40, x,
                      label="last block 輸出  →  final RMSNorm  →  x  [1536]")

    # matmul box
    by = in_y + 80
    bw = 320
    bh = 70
    bx = (WIDTH - bw) // 2
    a1 = ease_out(clamp01(t * 4))
    round_rect(draw, (bx, by, bx + bw, by + bh), radius=10,
               fill=lerp_color(PANEL_DARK, ACCENT2, 0.3 * a1),
               outline=lerp_color(GRID, ACCENT2, a1), width=2)
    draw_text_mixed(draw, (bx + bw / 2, by + bh / 2),
                    "logits = x · W_lm_head     W_lm_head [1536 × 151936]",
                    font(16, mono=True), font(16),
                    fill=lerp_color(BG, TEXT, a1), anchor="mm")

    # logits as a long horizontal strip (151936 → bucketed into 256 columns)
    a2 = ease_out(clamp01(t * 4 - 1))
    if a2 > 0:
        lx = 80
        ly = by + bh + 40
        lw = WIDTH - 160
        lh = 60
        n_disp = 200
        # generate a logits array with one clear winner near index 70
        winner = 70
        logits_disp = []
        for i in range(n_disp):
            d = i - winner
            v = math.exp(-d * d / 60.0) * 8 + 0.5 * math.sin(i * 0.29)
            logits_disp.append(v)
        cw = lw / n_disp
        for i, v in enumerate(logits_disp):
            # height of bar
            bar_h = lh * max(0, v) / 9.0
            x0 = lx + i * cw
            col = lerp_color(BG, ACCENT, min(1.0, v / 8.0))
            col = lerp_color(BG, col, a2)
            draw.rectangle((x0, ly + lh - bar_h, x0 + cw - 1, ly + lh),
                           fill=col)
        draw.rectangle((lx, ly, lx + lw, ly + lh),
                       outline=lerp_color(BG, GRID, a2), width=1)
        draw_text_mixed(draw, (lx, ly - 18),
                        "logits  [151936]   (越高 → 越可能被選中)",
                        font(15, mono=True), font(15),
                        fill=lerp_color(BG, ACCENT, a2))

    # sampling stages on the right: temperature → softmax → top-k → top-p → sample
    a3 = ease_out(clamp01(t * 4 - 2))
    if a3 > 0:
        ssy = by + bh + 130
        steps_s = [
            ("÷ temperature",    "讓分布更尖／更平"),
            ("softmax",          "logits → 機率"),
            ("sort + top-k",     f"只留前 k=40 大"),
            ("top-p (=0.95)",    "再截斷到累積機率 ≥ 0.95"),
            ("xorshift64 RNG",   "從剩下的分布抽一個"),
        ]
        n = len(steps_s)
        col_w = (WIDTH - 160) // n
        for i, (a, b) in enumerate(steps_s):
            ax = 80 + i * col_w + 10
            cur = ease_out(clamp01(a3 * n - i))
            if cur <= 0:
                continue
            col = ACCENT3
            round_rect(draw, (ax, ssy, ax + col_w - 20, ssy + 70), radius=8,
                       fill=lerp_color(PANEL_DARK, col, 0.25 * cur),
                       outline=lerp_color(GRID, col, cur), width=2)
            draw_text(draw, (ax + (col_w - 20) / 2, ssy + 22), a,
                      font(15, mono=True), fill=lerp_color(BG, TEXT, cur),
                      anchor="mm")
            draw_text(draw, (ax + (col_w - 20) / 2, ssy + 48), b,
                      font(13), fill=lerp_color(BG, MUTED, cur), anchor="mm")
            if i < n - 1:
                ay = ssy + 35
                draw_arrow(draw, ax + col_w - 20, ay, ax + col_w - 6, ay,
                           color=lerp_color(GRID, ACCENT, cur), width=2, head=8)

    # final id
    a4 = ease_out(clamp01(t * 4 - 3))
    if a4 > 0:
        fy = HEIGHT - 230
        round_rect(draw, (WIDTH / 2 - 130, fy, WIDTH / 2 + 130, fy + 60),
                   radius=12, fill=lerp_color(PANEL_DARK, ACCENT, 0.4 * a4),
                   outline=lerp_color(GRID, ACCENT, a4), width=2)
        draw_text(draw, (WIDTH / 2, fy + 30),
                  "next_id = 1396",
                  font(26, mono=True),
                  fill=lerp_color(BG, TEXT, a4), anchor="mm")

    cap = [
        "整條流水線到這裡輸出的，仍然只是「一個 int32_t」。",
        "下一輪會把這個 id 餵回 embed → 再走一遍 28 個 block。",
    ]
    draw_caption(draw, cap, alpha=clamp01(t * 1.5))


# ---------- Scene 8: Detokenize → output ----------------------------------

def scene_detok(draw, t, ctx):
    # id 1396 → token literal "Ġworld" (made up) → undo byte remap → " world"
    cy0 = 130
    f_id = font(36, mono=True)
    f_lit_mono = font(28, mono=True)
    f_lit_cjk = font(28)

    bh = 70
    by = cy0 + 30

    # Lay out 3 boxes + 2 arrow gaps so they always fit in the canvas.
    margin = 60
    arrow_gap = max(70, (WIDTH - 2 * margin) // 12)
    avail = WIDTH - 2 * margin - 2 * arrow_gap
    bw = avail // 3
    bh_y = by
    bx  = margin
    bx2 = bx + bw + arrow_gap
    bx3 = bx2 + bw + arrow_gap
    bw2 = bw3 = bw
    arrow1_x0 = bx + bw + 6
    arrow1_x1 = bx2 - 6
    arrow2_x0 = bx2 + bw2 + 6
    arrow2_x1 = bx3 - 6

    round_rect(draw, (bx, by, bx + bw, by + bh), radius=12,
               fill=lerp_color(PANEL_DARK, ACCENT, 0.35),
               outline=ACCENT, width=2)
    draw_text(draw, (bx + bw / 2, by + bh / 2),
              "id = 1396", f_id, fill=TEXT, anchor="mm")
    draw_text(draw, (bx + bw / 2, by - 16),
              "int32_t", font(14, mono=True), fill=MUTED, anchor="mm")

    # lookup arrow
    a1 = ease_out(clamp01(t * 3))
    if a1 > 0:
        ay = by + bh / 2
        draw_arrow(draw, arrow1_x0, ay, arrow1_x1, ay,
                   color=lerp_color(BG, ACCENT, a1), width=3, head=12)
        draw_text(draw, ((arrow1_x0 + arrow1_x1) / 2, ay - 18),
                  "tokens[id]", font(14, mono=True),
                  fill=lerp_color(BG, MUTED, a1), anchor="mm")

    # token literal box (in remapped space)
    a2 = ease_out(clamp01(t * 3 - 0.4))
    if a2 > 0:
        round_rect(draw, (bx2, by, bx2 + bw2, by + bh), radius=12,
                   fill=lerp_color(PANEL_DARK, ACCENT2, 0.35 * a2),
                   outline=lerp_color(BG, ACCENT2, a2), width=2)
        draw_text_mixed(draw, (bx2 + bw2 / 2, by + bh / 2),
                        '"Ġworld"', f_lit_mono, f_lit_cjk,
                        fill=lerp_color(BG, TEXT, a2), anchor="mm")
        draw_text(draw, (bx2 + bw2 / 2, by - 16),
                  "char* (remapped)", font(14, mono=True),
                  fill=lerp_color(BG, MUTED, a2), anchor="mm")

    # second arrow
    a3 = ease_out(clamp01(t * 3 - 0.8))
    if a3 > 0:
        ay2 = by + bh / 2
        draw_arrow(draw, arrow2_x0, ay2, arrow2_x1, ay2,
                   color=lerp_color(BG, ACCENT2, a3), width=3, head=12)
        draw_text(draw, ((arrow2_x0 + arrow2_x1) / 2, ay2 - 18),
                  "undo byte remap", font(14, mono=True),
                  fill=lerp_color(BG, MUTED, a3), anchor="mm")

    # final bytes
    a4 = ease_out(clamp01(t * 3 - 1.1))
    if a4 > 0:
        round_rect(draw, (bx3, by, bx3 + bw3, by + bh), radius=12,
                   fill=lerp_color(PANEL_DARK, ACCENT3, 0.35 * a4),
                   outline=lerp_color(BG, ACCENT3, a4), width=2)
        draw_text_mixed(draw, (bx3 + bw3 / 2, by + bh / 2),
                        '" world"  →  stdout', f_lit_mono, f_lit_cjk,
                        fill=lerp_color(BG, TEXT, a4), anchor="mm")
        draw_text(draw, (bx3 + bw3 / 2, by - 16),
                  "char[] (UTF-8)", font(14, mono=True),
                  fill=lerp_color(BG, MUTED, a4), anchor="mm")

    # below: small typewriter showing accumulated output
    type_y = 350
    final_text = "The capital of France is Paris."
    n_chars = len(final_text)
    show = int(clamp01(t * 1.6) * (n_chars + 4))
    visible = final_text[:max(0, min(n_chars, show))]
    round_rect(draw, (80, type_y, WIDTH - 80, type_y + 130),
               radius=12, fill=PANEL_DARK)
    draw_text(draw, (100, type_y + 16), "stdout：", font(18), fill=ACCENT)
    f_term = font(28, mono=True)
    cursor = "▌" if int(t * 6) % 2 == 0 and show < n_chars + 4 else " "
    draw_text(draw, (100, type_y + 60), visible + cursor, f_term, fill=TEXT)
    draw_text(draw, (100, type_y + 100),
              "(實際上會把這個 id 再餵回 embed，重複整個過程直到遇到 EOS)",
              font(15), fill=MUTED)

    cap = [
        "Detokenize 是 encode 的反向：",
        "tokens[id] → 還原 byte-to-unicode 映射 → 寫到 stdout。",
        "下一輪 forward 會以這個 id 為輸入，產生再下一個 token。",
    ]
    draw_caption(draw, cap, alpha=clamp01(t * 2))


# ---------- Scene 9: Recap ------------------------------------------------

def scene_recap(draw, t, ctx):
    # Whole pipeline replayed at speed, with type annotations.
    rows = [
        ("輸入文字",         "char[]  \"The capital of France is\"",      ACCENT),
        ("Tokenizer",        "int32_t ids[6]   = {791, 6864, ...}",       ACCENT2),
        ("Embed",            "float x[1536]    每個 token 一條",           ACCENT3),
        ("28× block",        "x[1536] 持續被改寫 + KV cache 累積",         ACCENT5),
        ("LM head",          "float logits[151936]",                       ACCENT4),
        ("Sample",           "int32_t next_id",                            RED),
        ("Detokenize",       "char[]  \" Paris\"  →  stdout",              ACCENT),
    ]
    n = len(rows)
    y0 = 100
    row_h = 50
    progress = t * (n + 1)
    for i, (name, shape, col) in enumerate(rows):
        a = ease_out(clamp01(progress - i))
        if a <= 0:
            continue
        ry = y0 + i * row_h
        round_rect(draw, (80, ry, WIDTH - 80, ry + row_h - 8),
                   radius=10,
                   fill=lerp_color(PANEL_DARK, col, 0.18 * a),
                   outline=lerp_color(GRID, col, 0.7 * a), width=1)
        draw_text(draw, (110, ry + (row_h - 8) / 2), name, font(20),
                  fill=lerp_color(BG, TEXT, a), anchor="lm")
        draw_text_mixed(draw, (350, ry + (row_h - 8) / 2), shape,
                        font(17, mono=True), font(17),
                        fill=lerp_color(BG, col, a), anchor="lm")

    final = ease_out(clamp01(t * 2 - 1.4))
    if final > 0:
        ty = y0 + n * row_h + 40
        draw_text(draw, (WIDTH / 2, ty),
                  "整個 transformer 推論，就是這 7 種資料結構之間的轉換。",
                  font(22), fill=lerp_color(BG, TEXT, final), anchor="mm")
        draw_text(draw, (WIDTH / 2, ty + 36),
                  "讀完 main.c → tokenizer.c → qwen2.c，你會看到一模一樣的步驟。",
                  font(18), fill=lerp_color(BG, MUTED, final), anchor="mm")
        draw_text(draw, (WIDTH / 2, ty + 80),
                  "謝謝觀賞　•　run-raw-model-using-raw-method",
                  font(20), fill=lerp_color(BG, ACCENT, final), anchor="mm")


# ---------------------------------------------------------------------------
# Build the scene list
# ---------------------------------------------------------------------------

def build_scenes() -> List[Scene]:
    return [
        Scene("片頭", "從文字到下一個 token 的旅程", 6.0,  scene_title),
        Scene("整體流水線", "我們會追蹤每一條箭頭兩側的型別", 13.0, scene_pipeline),
        Scene("GGUF 解析",  "把 .gguf 拆成 header / KV / tensor 描述子 / 資料",
              16.0, scene_gguf),
        Scene("Tokenizer", "byte-level BPE：byte → unicode → 切塊 → merge",
              26.0, scene_tokenizer),
        Scene("Embedding lookup", "id → token_embd.weight 的第 id 行",
              10.0, scene_embed),
        Scene("Transformer block", "RMSNorm → Q,K,V → RoPE → KV cache → Attention → FFN",
              35.0, scene_transformer_block),
        Scene("LM head + 取樣", "x → logits → softmax → top-k → top-p → id",
              16.0, scene_lmhead),
        Scene("Detokenize",  "把 id 還原回 stdout 的 bytes", 12.0, scene_detok),
        Scene("回顧", "整條流水線 = 7 種資料結構的轉換", 12.0, scene_recap),
    ]


# ---------------------------------------------------------------------------

def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__),
                                                  "tutorial.mp4"))
    ap.add_argument("--quick", action="store_true",
                    help="render 1/3 length at 854x480 for a fast preview")
    args = ap.parse_args(argv)

    global WIDTH, HEIGHT
    if args.quick:
        WIDTH, HEIGHT = 854, 480

    scenes = build_scenes()
    if args.quick:
        scenes = [Scene(s.title, s.subtitle, max(2.0, s.duration_s / 3),
                        s.render) for s in scenes]

    total_s = sum(s.duration_s for s in scenes)
    sys.stderr.write(f"resolution = {WIDTH}x{HEIGHT}, fps = {FPS}, "
                     f"total duration ≈ {total_s:.1f}s, "
                     f"estimated frames = {int(total_s * FPS)}\n")

    renderer = Renderer(args.out, WIDTH, HEIGHT, FPS)
    try:
        for i, scene in enumerate(scenes):
            render_scene(scene, i + 1, len(scenes), renderer)
    finally:
        renderer.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
