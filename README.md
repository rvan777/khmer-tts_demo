# Khmer Text-to-Speech (TTS) Pipeline

A low-budget, fully open-source pipeline for converting Khmer text to natural-sounding speech, optimized for Apple Silicon (M1/M2/M3) Macs. Uses Meta's MMS-TTS Khmer model and runs entirely offline on your laptop.

## Features

- 🇰🇭 **Khmer-native text processing** with proper unicode normalization, number verbalization, and sentence segmentation
- 🆓 **100% free and offline** after the initial model download (~150 MB)
- 🍎 **Apple Silicon accelerated** via PyTorch MPS backend
- 💾 **Resume-safe checkpointing** survives crashes, Ctrl+C, and laptop sleep
- 🎚 **Audio polishing** with EQ and loudness normalization for podcast-quality output
- 📦 **Batch processing** with per-chunk MP3 output

## Requirements

| Component | Minimum |
|-----------|---------|
| OS | macOS 12+ (Apple Silicon recommended) |
| Python | 3.10 or newer |
| RAM | 8 GB (16 GB comfortable) |
| Disk | 2 GB free |
| Internet | Only for first run (model download) |

## License Notice

This project uses Meta's `facebook/mms-tts-khm` model, which is licensed under **CC-BY-NC 4.0** (non-commercial). This pipeline is intended for **personal and research use only**. Do not use the audio output commercially without obtaining a different model license.

## Installation

### 1. Clone or create the project

```bash
mkdir -p ~/khmer-tts && cd ~/khmer-tts
mkdir -p chunks out_wavs output
```

### 2. Install system dependencies

```bash
# Homebrew packages
brew install python@3.11 ffmpeg
```

### 3. Create a virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 4. Install Python packages

Create `requirements.txt`:

```text
torch>=2.2
torchaudio>=2.2
transformers>=4.40
accelerate
scipy
soundfile
numpy
khmercut
khmernormalizer
tha
```

Install:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Verify the installation

```bash
python -c "import torch, transformers, khmercut, khmernormalizer, tha; print('OK')"
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

Expected output:

```text
OK
MPS available: True
```

## Project Structure

```text
khmer-tts/
├── .venv/                  # virtual environment
├── chunks/                 # input text files (UTF-8)
│   ├── chunk_01.txt
│   ├── chunk_02.txt
│   └── chunk_03.txt
├── out_wavs/               # per-sentence WAVs (auto-created)
├── output/                 # final MP3 files (auto-created)
├── requirements.txt
├── synth_khmer.py          # synthesizes WAVs from text
├── stitch.py               # combines WAVs into one MP3
├── progress.json           # resume checkpoint (auto-created)
└── README.md
```

## Quick Start

### Step 1: Prepare your input text

Place your Khmer text into one or more UTF-8 files in `chunks/`. For 15,000 words, splitting into three ~5,000-word files is recommended:

```text
chunks/chunk_01.txt
chunks/chunk_02.txt
chunks/chunk_03.txt
```

If you have a single large source file, split it automatically:

```bash
python - <<'EOF'
from pathlib import Path
src = Path("source.txt").read_text(encoding="utf-8")
words = src.split()
size = len(words) // 3 + 1
for i in range(3):
    chunk = " ".join(words[i*size:(i+1)*size])
    Path(f"chunks/chunk_{i+1:02d}.txt").write_text(chunk, encoding="utf-8")
    print(f"chunk_{i+1:02d}.txt → {len(chunk.split())} words")
EOF
```

### Step 2: Synthesize a chunk

```bash
source .venv/bin/activate
python synth_khmer.py chunks/chunk_01.txt
```

This will:

1. Download the model on first run (~150 MB, cached afterward)
2. Normalize and split the text into sentences
3. Synthesize one WAV per sentence into `out_wavs/`
4. Save progress to `progress.json` every 25 sentences

Expected runtime on M1: ~10–15 minutes per 5,000-word chunk.

### Step 3: Stitch into a single MP3

```bash
python stitch.py chunk_01 --polish
```

This produces `output/chunk_01.mp3` with:

- 250 ms silence between sentences
- High-pass / low-pass EQ
- Loudness normalized to -16 LUFS (audiobook standard)

### Step 4: Reset and process the next chunk

```bash
rm -f out_wavs/*.wav progress.json
python synth_khmer.py chunks/chunk_02.txt
python stitch.py chunk_02 --polish
```

### Step 5: Combine all chunks (optional)

```bash
cd output
printf "file 'chunk_01.mp3'\nfile 'chunk_02.mp3'\nfile 'chunk_03.mp3'\n" > final_list.txt
ffmpeg -f concat -safe 0 -i final_list.txt -c copy final_book.mp3
rm final_list.txt
cd ..
```

You'll get `output/final_book.mp3`, approximately 1.5–2 hours of audio at ~96 kbps.