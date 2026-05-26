"""
Stitch per-sentence WAVs into a single MP3 with natural pauses.

Usage:
    python stitch.py chunk_01                 # → output/chunk_01.mp3
    python stitch.py chunk_01 --gap 0.35      # custom 350ms gap
    python stitch.py chunk_01 --polish        # EQ + loudness normalization
    python stitch.py chunk_01 --bitrate 128k  # higher quality MP3
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

WAV_DIR = Path("out_wavs")
OUT_DIR = Path("output")
SILENCE = Path(".silence.wav")
SAMPLE_RATE = 16000  # MMS-Khmer is 16 kHz mono


def ensure_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        sys.exit("❌ ffmpeg not found. Install with:  brew install ffmpeg")


def build_silence(duration: float) -> None:
    if SILENCE.exists():
        SILENCE.unlink()
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi",
            "-i", f"anullsrc=r={SAMPLE_RATE}:cl=mono",
            "-t", str(duration),
            "-c:a", "pcm_s16le",
            str(SILENCE),
        ],
        check=True,
    )


def write_concat_list(wavs: list[Path], list_file: Path, gap: float) -> None:
    with list_file.open("w", encoding="utf-8") as f:
        for i, w in enumerate(wavs):
            f.write(f"file '{w.resolve()}'\n")
            if gap > 0 and i < len(wavs) - 1:
                f.write(f"file '{SILENCE.resolve()}'\n")


def stitch(name: str, gap: float, polish: bool, bitrate: str) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    wavs = sorted(WAV_DIR.glob("*.wav"))
    if not wavs:
        sys.exit(f"❌ No .wav files found in {WAV_DIR}/")

    print(f"🎙  Stitching {len(wavs)} sentences with {gap*1000:.0f}ms gaps…")

    if gap > 0:
        build_silence(gap)

    list_file = Path(".concat_list.txt")    
    write_concat_list(wavs, list_file, gap)

    out_path = OUT_DIR / f"{name}.mp3"

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0",
        "-i", str(list_file),
        "-ar", str(SAMPLE_RATE), "-ac", "1",
    ]

    if polish:
        # highpass: remove rumble below 80Hz
        # lowpass:  tame hiss above 8kHz (MMS is 16kHz so 8kHz is Nyquist-safe)
        # loudnorm: target -16 LUFS, podcast/audiobook standard
        cmd += ["-af",
                "highpass=f=80,lowpass=f=8000,"
                "loudnorm=I=-16:TP=-1.5:LRA=11"]

    cmd += ["-c:a", "libmp3lame", "-b:a", bitrate, str(out_path)]

    subprocess.run(cmd, check=True)

    list_file.unlink(missing_ok=True)
    if SILENCE.exists():
        SILENCE.unlink()

    size_mb = out_path.stat().st_size / 1_048_576
    print(f"✅ Wrote {out_path} ({size_mb:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stitch sentence WAVs into one MP3.")
    ap.add_argument("name", help="Output filename stem, e.g. 'chunk_01'")
    ap.add_argument("--gap", type=float, default=0.25,
                    help="Silence between sentences in seconds (default 0.25)")
    ap.add_argument("--polish", action="store_true",
                    help="Apply EQ + loudness normalization")
    ap.add_argument("--bitrate", default="96k",
                    help="MP3 bitrate (default 96k; try 128k for higher quality)")
    args = ap.parse_args()

    ensure_ffmpeg()
    stitch(args.name, args.gap, args.polish, args.bitrate)


if __name__ == "__main__":
    main()