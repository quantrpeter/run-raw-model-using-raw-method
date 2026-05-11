"""
Add Cantonese narration to tutorial.mp4 using ASLP-lab/CosyVoice2-Yue.

End-to-end pipeline:

  1. For each scene in tutorial.mp4, synthesize Cantonese speech with
     CosyVoice2-Yue (or its ZoengJyutGaai fine-tune).
  2. Time-fit each clip to its scene duration (silence pad if short,
     atempo speed-up if a bit long, hard error if way too long).
  3. Concatenate the per-scene clips into narration.wav (16 kHz mono).
  4. Mux narration.wav onto tutorial.mp4 → tutorial_yue.mp4.

Typical usage:

    # one-off setup (see README in this folder)
    git clone --recursive https://github.com/FunAudioLLM/CosyVoice ../CosyVoice
    pip install ...

    # generate everything end-to-end
    python3 narrate.py --ref-wav my_voice_5s.wav

    # validate the timing skeleton without loading the model
    python3 narrate.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# ---------------------------------------------------------------------------
# Per-scene Cantonese narration script.
#
# Each entry has the SAME order and duration as the scenes defined in
# make_video.py.  Text is written in Hong Kong colloquial Cantonese
# (粵文) so it sounds natural when read by a Cantonese TTS:
#   嘅(的) 係(是) 喺(在) 咗(了) 同(和) 啲(一些) 哋(們) 而家(現在)
#   攞(拿) 唔(不) 點樣(怎樣) 仲(還) 落去(下去)
#
# Length budget: ~5 chars/s of natural Cantonese speech, target ~85% of the
# scene budget so there's breathing room.
# ---------------------------------------------------------------------------

@dataclass
class NarrationScene:
    title: str
    duration_s: float
    text: str

NARRATION: List[NarrationScene] = [
    NarrationScene(
        "片頭", 6.0,
        "用動畫追蹤 Transformer 入面，資料結構嘅每一個變化。"
    ),
    NarrationScene(
        "整體流水線", 13.0,
        "成條推論流水線：prompt 入嚟，經 tokenizer、embedding、"
        "二十八層 block、LM head，sample 出下一個 token，"
        "再 detokenize 寫出去。"
    ),
    NarrationScene(
        "GGUF 解析", 16.0,
        "GGUF 係 self-describing 嘅單檔格式。"
        "用 mmap 一次過映射成個檔案，唔使 copy 權重。"
        "Parser 行三段：header、KV、tensor 描述子，"
        "raw data 由 tensor 指針直接指住。"
    ),
    NarrationScene(
        "Tokenizer", 26.0,
        "Tokenizer 用 byte-level BPE，分三步。"
        "第一，將每個 byte 對應落一個可列印嘅 Unicode codepoint。"
        "第二，用 regex 將個字串切成幾個 chunk，BPE 唔跨越呢啲界線。"
        "第三，喺每個 chunk 內，不停合併 rank 最細嘅相鄰配對，"
        "最後查 vocab，攞到 token id。"
    ),
    NarrationScene(
        "Embedding lookup", 10.0,
        "Embedding 唔係矩陣乘法，係攞 row。"
        "用 id 拎 token_embd.weight 對應嘅一行，"
        "得到 1536 維 float 向量。"
    ),
    NarrationScene(
        "Transformer block", 35.0,
        "睇一個 block 嘅內部，二十八層全部一樣。"
        "RMSNorm 將向量縮返大概一嘅範圍。"
        "三個 matmul 分別出 Q、K、V，Q 有十二個 head，"
        "K 同 V 各兩個，呢個就係 grouped-query attention。"
        "RoPE 將每對維度按 position 旋轉，等 attention 知道相對位置。"
        "新嘅 K、V 寫入 KV cache，下次唔使再算。"
        "Attention 完，softmax 加權 V。"
        "Output projection 加殘差。最後 SwiGLU FFN 同殘差，"
        "個 x 又準備好畀下一層。"
    ),
    NarrationScene(
        "LM head + 取樣", 16.0,
        "二十八層行完，再做 final RMSNorm，"
        "乘以 LM head，得到十五萬幾個 logits。"
        "然後套 temperature、softmax、top-k、top-p，"
        "用 xorshift 抽出下一個 token id。"
    ),
    NarrationScene(
        "Detokenize", 12.0,
        "Detokenize 係 encode 嘅反向：用 id 查 tokens 攞字串，"
        "還原 byte-to-unicode 映射，將 byte 寫去 stdout。"
        "下次再用呢個 id 做輸入。"
    ),
    NarrationScene(
        "回顧", 12.0,
        "整個 transformer 推論，就係呢七種資料結構嘅轉換。"
        "睇完 main.c、tokenizer.c、qwen2.c，"
        "你會見到一模一樣嘅步驟。多謝收睇。"
    ),
]

assert len(NARRATION) == 9, "Narration must match the 9 scenes in make_video.py"


# ---------------------------------------------------------------------------
# Audio helpers (no third-party deps; uses ffmpeg for everything heavy).
# ---------------------------------------------------------------------------

def have(cmd: str) -> bool:
    return shutil.which(cmd) is not None

def run(cmd: List[str], **kw) -> subprocess.CompletedProcess:
    """Run a command, capturing output; raise on non-zero exit."""
    p = subprocess.run(cmd, capture_output=True, **kw)
    if p.returncode != 0:
        sys.stderr.write("$ " + " ".join(cmd) + "\n")
        sys.stderr.write(p.stderr.decode(errors="replace"))
        raise RuntimeError(f"command failed (rc={p.returncode}): {cmd[0]}")
    return p

def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()

def write_silence(path: Path, seconds: float, sr: int = 24000) -> None:
    """Write a silent mono 16-bit PCM wav of exactly `seconds` long."""
    n = max(1, int(round(seconds * sr)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * n)

def fit_to_duration(src: Path, dst: Path, target_s: float,
                    max_speedup: float = 1.30) -> str:
    """Pad with silence (if short) or speed up with atempo (if a bit long).

    Returns a short status string for the log.  Raises if the source clip is
    so much longer than `target_s` that even max_speedup can't make it fit.
    """
    src_s = wav_duration(src)
    if src_s <= target_s + 0.05:
        # Pad with trailing silence.
        pad = max(0.0, target_s - src_s)
        run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(src),
            "-af", f"apad=pad_dur={pad:.3f},atrim=end={target_s:.3f}",
            "-ar", "24000", "-ac", "1",
            str(dst),
        ])
        return f"pad +{pad:.2f}s  (audio {src_s:.2f}s → scene {target_s:.2f}s)"
    ratio = src_s / target_s
    if ratio > max_speedup:
        raise RuntimeError(
            f"narration for this scene is too long: "
            f"audio={src_s:.2f}s, target={target_s:.2f}s, "
            f"speed-up ratio {ratio:.2f}x exceeds cap {max_speedup}x. "
            "Shorten the text in NARRATION."
        )
    # atempo accepts 0.5..2.0; we're well within that range.
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(src),
        "-af", f"atempo={ratio:.4f}",
        "-ar", "24000", "-ac", "1",
        str(dst),
    ])
    return f"atempo {ratio:.2f}x (audio {src_s:.2f}s → scene {target_s:.2f}s)"

def concat_wavs(parts: List[Path], out: Path) -> None:
    """Concatenate wavs losslessly via ffmpeg's concat demuxer."""
    with (out.parent / "_concat.txt").open("w") as f:
        for p in parts:
            f.write(f"file '{p.resolve()}'\n")
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0",
        "-i", str(out.parent / "_concat.txt"),
        "-c", "copy", str(out),
    ])
    (out.parent / "_concat.txt").unlink()

def mux(video: Path, audio: Path, out: Path) -> None:
    """Mux audio onto video without re-encoding video."""
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video),
        "-i", str(audio),
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-map", "0:v:0", "-map", "1:a:0",
        "-shortest",
        str(out),
    ])


# ---------------------------------------------------------------------------
# CosyVoice2-Yue wrapper
# ---------------------------------------------------------------------------

class CosyVoiceYue:
    """Lazy import of CosyVoice2; only loaded if we're really synthesizing."""

    def __init__(self, repo_dir: Path, model_dir: Path, ref_wav: Path,
                 ref_text: Optional[str] = None,
                 use_instruct: bool = False, instruct: str = "用粤语说这句话"):
        self.repo_dir = repo_dir
        self.model_dir = model_dir
        self.ref_wav = ref_wav
        self.ref_text = ref_text
        self.use_instruct = use_instruct
        self.instruct = instruct
        self._cv = None
        self._prompt = None

    def _load(self):
        if self._cv is not None:
            return
        sys.path.insert(0, str(self.repo_dir))
        sys.path.insert(0, str(self.repo_dir / "third_party" / "Matcha-TTS"))
        from cosyvoice.cli.cosyvoice import CosyVoice2  # noqa: E402
        from cosyvoice.utils.file_utils import load_wav  # noqa: E402
        sys.stderr.write(f"loading CosyVoice2 from {self.model_dir} ...\n")
        self._cv = CosyVoice2(str(self.model_dir),
                              load_jit=False, load_trt=False, fp16=False)
        self._prompt = load_wav(str(self.ref_wav), 16000)

    def synth(self, text: str, out_wav: Path) -> None:
        self._load()
        import torchaudio  # noqa: E402

        if self.use_instruct or not self.ref_text:
            it = self._cv.inference_instruct2(
                text, self.instruct, self._prompt, stream=False)
        else:
            it = self._cv.inference_zero_shot(
                text, self.ref_text, self._prompt, stream=False)

        # CosyVoice yields chunks; for non-streaming there's typically just
        # one.  Concatenate any chunks and write a single 24 kHz mono wav.
        import torch  # noqa: E402
        chunks = [j["tts_speech"] for j in it]
        speech = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)
        torchaudio.save(str(out_wav), speech, self._cv.sample_rate)


# ---------------------------------------------------------------------------
# macOS `say` wrapper (uses the bundled "Sinji" Hong Kong Cantonese voice)
#
# This is a much lighter-weight alternative to CosyVoice2-Yue: no model
# download, no GPU, no Python deps; just Apple's built-in TTS.  Quality is
# clearly below CosyVoice2 (more robotic prosody), but it's perfect for a
# quick end-to-end render or when you don't have a Cantonese reference clip.
# ---------------------------------------------------------------------------

class MacOSSaySynth:
    """Synthesize Cantonese with macOS `say -v Sinji`."""

    def __init__(self, voice: str = "Sinji", rate: Optional[int] = None):
        self.voice = voice
        self.rate = rate
        if not have("say"):
            raise RuntimeError("macOS `say` command not found "
                               "(this mode only works on macOS)")

    def synth(self, text: str, out_wav: Path) -> None:
        # `say` writes AIFF natively; the WAVE writer in macOS often emits
        # an empty container, so we go through AIFF and convert with ffmpeg.
        aiff = out_wav.with_suffix(".aiff")
        cmd = ["say", "-v", self.voice]
        if self.rate is not None:
            cmd += ["-r", str(self.rate)]
        cmd += ["-o", str(aiff), text]
        run(cmd)
        run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(aiff),
            "-ar", "24000", "-ac", "1",
            str(out_wav),
        ])
        aiff.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Mock synthesizer for --dry-run mode (no model, just speech-rate silence)
# ---------------------------------------------------------------------------

class MockSynth:
    """Generates silence sized to a believable speech rate per character.

    Useful for validating timing / muxing without installing CosyVoice.
    Cantonese narration runs roughly 5.5–6.5 chars/second; we use 6.0 as
    a conservative estimate (real CosyVoice tends to read slightly faster).
    """
    def __init__(self, chars_per_second: float = 6.0):
        self.cps = chars_per_second

    def synth(self, text: str, out_wav: Path) -> None:
        # Skip whitespace and pure-ASCII punctuation when estimating length.
        units = sum(1 for c in text
                    if c.strip() and not c.isspace() and c not in ",.，。、；：")
        seconds = max(0.5, units / self.cps)
        write_silence(out_wav, seconds, sr=24000)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def find_cosyvoice_repo(start: Path) -> Optional[Path]:
    """Look for a sibling `CosyVoice/` checkout in a few common locations."""
    candidates = [
        start.parent / "CosyVoice",
        start.parent.parent / "CosyVoice",
        Path.home() / "workspace" / "CosyVoice",
    ]
    for p in candidates:
        if (p / "cosyvoice" / "cli" / "cosyvoice.py").exists():
            return p
    return None

def main(argv: List[str]) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", default=str(here / "tutorial.mp4"),
                    help="input video produced by make_video.py")
    ap.add_argument("--out",   default=str(here / "tutorial_yue.mp4"),
                    help="output video with Cantonese audio")
    ap.add_argument("--narration-wav", default=str(here / "narration.wav"),
                    help="intermediate full-length narration track")
    ap.add_argument("--workdir", default=str(here / "_audio"),
                    help="per-scene wav scratch directory")
    ap.add_argument("--ref-wav", type=str, default=None,
                    help="reference Cantonese clip (5–10 s, mono)")
    ap.add_argument("--ref-text", type=str, default=None,
                    help="transcript of --ref-wav (enables zero-shot mode)")
    ap.add_argument("--repo-dir", type=str, default=None,
                    help="path to CosyVoice repo checkout "
                         "(default: auto-detect sibling)")
    ap.add_argument("--model-dir", type=str, default=None,
                    help="CosyVoice2-Yue model dir "
                         "(default: pretrained_models/Cosyvoice2-Yue inside repo)")
    ap.add_argument("--instruct", default="用粤语说这句话",
                    help="instruction prompt when no --ref-text given")
    ap.add_argument("--zoeng-jyut-gaai", action="store_true",
                    help="use the ZoengJyutGaai narration fine-tune instead "
                         "of the base Cosyvoice2-Yue")
    ap.add_argument("--macos-say", action="store_true",
                    help="use macOS `say -v Sinji` instead of CosyVoice "
                         "(quick path: no model download, no reference wav)")
    ap.add_argument("--say-voice", default="Sinji",
                    help="voice name for --macos-say (default: Sinji, "
                         "the built-in Hong Kong Cantonese voice)")
    ap.add_argument("--say-rate", type=int, default=None,
                    help="words-per-minute rate for --macos-say "
                         "(default: voice's natural rate)")
    ap.add_argument("--dry-run", action="store_true",
                    help="skip CosyVoice; replace narration with sized silence "
                         "(use to validate timing & muxing)")
    ap.add_argument("--keep-workdir", action="store_true",
                    help="don't delete _audio/ after a successful run")
    args = ap.parse_args(argv)

    if not have("ffmpeg"):
        sys.stderr.write("error: ffmpeg not found in PATH\n")
        return 1

    video = Path(args.video)
    if not video.exists():
        sys.stderr.write(f"error: {video} not found "
                         f"(run `python3 make_video.py` first)\n")
        return 1

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    # ---- pick a synthesizer ----
    if args.dry_run:
        synth = MockSynth()
        sys.stderr.write("dry-run mode: using silence in place of CosyVoice "
                         "(audio track will be silent, timing will match)\n")
    elif args.macos_say:
        synth = MacOSSaySynth(voice=args.say_voice, rate=args.say_rate)
        sys.stderr.write(f"macOS-say mode: voice={args.say_voice}"
                         + (f", rate={args.say_rate}" if args.say_rate else "")
                         + "\n")
    else:
        if not args.ref_wav:
            sys.stderr.write(
                "error: --ref-wav <path-to-cantonese-reference.wav> is "
                "required (5–10 s of clear Cantonese speech).  "
                "Or pass --dry-run to validate the timing pipeline.\n")
            return 2
        ref = Path(args.ref_wav).resolve()
        if not ref.exists():
            sys.stderr.write(f"error: {ref} not found\n")
            return 2

        repo = Path(args.repo_dir) if args.repo_dir \
               else find_cosyvoice_repo(here)
        if repo is None or not (repo / "cosyvoice" / "cli" / "cosyvoice.py").exists():
            sys.stderr.write(
                "error: cannot find CosyVoice repo. Pass --repo-dir or "
                "clone it next to this project:\n"
                "  git clone --recursive "
                "https://github.com/FunAudioLLM/CosyVoice ../CosyVoice\n")
            return 2

        if args.model_dir:
            model_dir = Path(args.model_dir)
        else:
            sub = "Cosyvoice2-Yue-ZoengJyutGaai" if args.zoeng_jyut_gaai \
                  else "Cosyvoice2-Yue"
            model_dir = repo / "pretrained_models" / sub
        if not model_dir.exists():
            sys.stderr.write(
                f"error: model dir {model_dir} does not exist. "
                f"Download with:\n"
                f"  python3 -c \"from huggingface_hub import snapshot_download; "
                f"snapshot_download('ASLP-lab/{model_dir.name}', "
                f"local_dir='{model_dir}')\"\n")
            return 2

        synth = CosyVoiceYue(repo, model_dir, ref,
                             ref_text=args.ref_text,
                             use_instruct=args.ref_text is None,
                             instruct=args.instruct)

    # ---- per-scene synth + fit ----
    fitted: List[Path] = []
    log = []
    for i, sc in enumerate(NARRATION):
        raw = workdir / f"scene_{i + 1:02d}_raw.wav"
        fit = workdir / f"scene_{i + 1:02d}_fit.wav"
        sys.stderr.write(f"[{i + 1}/9] {sc.title}  "
                         f"({sc.duration_s:.1f}s)\n")
        sys.stderr.write(f"        text: {sc.text}\n")
        synth.synth(sc.text, raw)
        status = fit_to_duration(raw, fit, sc.duration_s)
        sys.stderr.write(f"        {status}\n")
        fitted.append(fit)
        log.append({
            "scene": sc.title,
            "duration_s": sc.duration_s,
            "audio_s": wav_duration(raw),
            "status": status,
        })

    narration = Path(args.narration_wav)
    concat_wavs(fitted, narration)
    nd = wav_duration(narration)
    target = sum(s.duration_s for s in NARRATION)
    sys.stderr.write(f"\nnarration.wav = {nd:.2f}s  "
                     f"(target {target:.2f}s, tutorial.mp4 ≈ 146s)\n")

    out = Path(args.out)
    sys.stderr.write(f"muxing → {out} ...\n")
    mux(video, narration, out)

    sys.stderr.write(f"\nwrote {out} ({out.stat().st_size / 1024 / 1024:.1f} MiB)\n")
    sys.stderr.write(json.dumps(log, ensure_ascii=False, indent=2) + "\n")

    if not args.keep_workdir:
        shutil.rmtree(workdir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
