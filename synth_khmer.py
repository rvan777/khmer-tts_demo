"""
Khmer TTS batch synthesizer using Meta's MMS-TTS (facebook/mms-tts-khm).
Outputs one WAV per sentence into out_wavs/.

Usage:
    python synth_khmer.py chunks/chunk_01.txt
"""

import json
import re
import sys
import hashlib
from pathlib import Path

import torch
import soundfile as sf
from transformers import VitsModel, AutoTokenizer

# Khmer text processing
import khmernormalizer
import tha.normalize
import tha.datetime
import tha.cardinals
import tha.decimals

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_ID = "facebook/mms-tts-khm" # original Facebook
OUT_DIR = Path("out_wavs")
PROGRESS_FILE = Path("progress.json")
CHECKPOINT_EVERY = 25            # save progress.json every N sentences
MAX_SENT_LEN = 220               # split sentences longer than this many chars

# Speech style knobs (tweak to taste)
SPEAKING_RATE = 0.95             # 1.0 default; lower = slower
NOISE_SCALE = 0.55               # 0.667 default; lower = more monotone/stable

# ---------------------------------------------------------------------------
# Device selection (M1: prefer MPS, fall back to CPU)
# ---------------------------------------------------------------------------
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"
print(f"🖥  Using device: {DEVICE}")

# ---------------------------------------------------------------------------
# Resolve khmernormalizer's normalize function across versions
# ---------------------------------------------------------------------------
_norm = None
for candidate in (
    getattr(khmernormalizer, "normalize", None),
    getattr(khmernormalizer, "normalize_text", None),
    getattr(getattr(khmernormalizer, "normalizer", None), "normalize", None),
):
    if callable(candidate):
        _norm = candidate
        break
if _norm is None:
    raise ImportError(
        "khmernormalizer: no normalize function found. "
        f"Available attrs: {dir(khmernormalizer)}"
    )

# ---------------------------------------------------------------------------
# Load model + tokenizer once
# ---------------------------------------------------------------------------
print(f"⬇  Loading model {MODEL_ID} …")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = VitsModel.from_pretrained(MODEL_ID).to(DEVICE)
model.eval()
model.speaking_rate = SPEAKING_RATE
model.noise_scale = NOISE_SCALE
SR = model.config.sampling_rate
print(f"✓ Model loaded. Sample rate = {SR} Hz")

OUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Text preparation
# ---------------------------------------------------------------------------
def normalize_text(text: str) -> str:
    """Apply unicode + verbalization normalization."""
    text = _norm(text)
    text = tha.normalize.processor(text)
    text = tha.datetime.date_processor(text)
    text = tha.cardinals.processor(text)
    text = tha.decimals.processor(text)
    return text


def split_sentences(text: str) -> list[str]:
    """Split on Khmer/ASCII sentence terminators and newlines."""
    parts = re.split(r"(?<=[។?!\n])\s*", text)
    return [p.strip() for p in parts if p.strip()]


def split_long(sentence: str, limit: int = MAX_SENT_LEN) -> list[str]:
    """VITS gets unstable on very long inputs; split on commas if needed."""
    if len(sentence) <= limit:
        return [sentence]
    chunks, buf = [], ""
    for piece in re.split(r"(?<=[,،៖])\s*", sentence):
        if len(buf) + len(piece) <= limit:
            buf += piece
        else:
            if buf:
                chunks.append(buf)
            buf = piece
    if buf:
        chunks.append(buf)
    return chunks


def prepare(text: str) -> list[str]:
    text = normalize_text(text)
    sentences = split_sentences(text)
    final = []
    for s in sentences:
        final.extend(split_long(s))
    return final


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------
def synth_one(sentence: str, idx: int) -> Path:
    inputs = tokenizer(sentence, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        wav = model(**inputs).waveform.squeeze().cpu().numpy()
    path = OUT_DIR / f"{idx:05d}.wav"
    sf.write(path, wav, SR)
    return path


# ---------------------------------------------------------------------------
# Progress (resume-safe, hash-based so edits invalidate stale entries)
# ---------------------------------------------------------------------------
def load_progress() -> dict:
    if PROGRESS_FILE.exists():
        try:
            return json.loads(PROGRESS_FILE.read_text())
        except json.JSONDecodeError:
            print("⚠  progress.json is corrupt; starting fresh.")
    return {}


def save_progress(done: dict) -> None:
    PROGRESS_FILE.write_text(json.dumps(done, ensure_ascii=False, indent=2))


def key_for(input_file: str, idx: int, sentence: str) -> str:
    h = hashlib.md5(sentence.encode("utf-8")).hexdigest()[:8]
    return f"{input_file}:{idx}:{h}"


# ---------------------------------------------------------------------------
# Main batch loop
# ---------------------------------------------------------------------------
def run(input_file: str) -> None:
    src = Path(input_file)
    if not src.is_file():
        sys.exit(f"❌ File not found: {input_file}")

    text = src.read_text(encoding="utf-8")
    sentences = prepare(text)
    total = len(sentences)
    print(f"📝 {total} sentences to synthesize from {input_file}")

    done = load_progress()
    skipped = 0

    for i, s in enumerate(sentences):
        k = key_for(input_file, i, s)
        if k in done:
            skipped += 1
            continue
        try:
            synth_one(s, i)
            done[k] = True
        except Exception as e:
            print(f"  ⚠ sentence {i} failed: {e!r}")
            print(f"     text: {s[:80]}…")
            continue

        if (i + 1) % CHECKPOINT_EVERY == 0:
            save_progress(done)
            print(f"  …{i + 1}/{total}")

    save_progress(done)
    print(f"✅ Done. Synthesized {total - skipped} new, skipped {skipped} cached.")
    print(f"   WAVs are in: {OUT_DIR.resolve()}")

# ✅ CORRECT
if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python synth_khmer.py <path/to/chunk.txt>")
    run(sys.argv[1])