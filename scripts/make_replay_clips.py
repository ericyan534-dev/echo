"""Build the recorded demonstrations the app replays when no microphone is used.

Each clip is synthesized speech (macOS `say`, voice Samantha) assembled from
segments with exact silences, so the word timings and the stall are known.
Writes, for each clip, a 16 kHz mono FLAC (lossless, so the browser's
acoustic detector sees the same samples the Python one does) and a manifest
with the words, their times and the conversation context.

Usage:  python scripts/make_replay_clips.py
Output: web/public/replay/<id>.flac, web/public/replay/clips.json
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "public" / "replay"
SR = 16_000
VOICE = "Samantha"

# (kind, value): "say" speaks text and contributes its words to the
# transcript; "filler" speaks a sound the transcript never shows (browser
# recognizers drop "um"); "quiet" is silence in milliseconds.
CLIPS = [
    {
        "id": "breakfast",
        "title": "Breakfast",
        "cue": "A pause in the middle of a sentence",
        "context": ["What did you have for breakfast this morning?"],
        "segments": [("say", "I made some toast in the"), ("quiet", 2600)],
    },
    {
        "id": "holiday",
        "title": "A trip",
        "cue": "An um that the transcript never shows",
        "context": ["You said you are going to Japan next month. Where exactly?"],
        "segments": [("say", "We are flying into the biggest city, it's"),
                     ("quiet", 250), ("filler", "ummm"), ("quiet", 2200)],
    },
    {
        "id": "plumber",
        "title": "The leak",
        "cue": "Describing the word instead of saying it",
        "context": ["Did you sort out the leak under the sink?"],
        "segments": [("say", "I need to call the man who fixes pipes, what's it called"),
                     ("quiet", 2400)],
    },
    {
        "id": "daughter",
        "title": "Family",
        "cue": "A name mentioned earlier in the conversation",
        "context": ["My daughter Priya moved to Boston last spring.",
                    "Are you going anywhere for the holidays?"],
        "segments": [("say", "I am going to visit Priya in"), ("quiet", 250),
                     ("filler", "uhhh"), ("quiet", 2200)],
    },
]

LEAD_MS = 400
GAP_MS = 120


def synth(text: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "seg.wav"
        subprocess.run(["say", "-v", VOICE, "-r", "160", "-o", str(path),
                        "--file-format=WAVE", f"--data-format=LEI16@{SR}", text], check=True)
        with wave.open(str(path)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)
    x /= 32768.0
    # Trim the synthesizer's own leading and trailing silence.
    env = np.abs(x) > 0.01
    idx = np.flatnonzero(env)
    return x[idx[0]: idx[-1] + 1] if idx.size else x


def syllables(word: str) -> int:
    return max(1, len(re.findall(r"[aeiouy]+", word.lower())))


def word_times(text: str, start_ms: float, dur_ms: float) -> list[dict]:
    words = text.replace(",", "").split()
    weights = [syllables(w) + 0.5 for w in words]
    total = sum(weights)
    out, t = [], start_ms
    for w, wt in zip(words, weights):
        d = dur_ms * wt / total
        out.append({"text": w, "start_ms": round(t), "end_ms": round(t + d * 0.9)})
        t += d
    return out


def build(clip: dict) -> dict:
    parts = [np.zeros(int(SR * LEAD_MS / 1000), np.float32)]
    words: list[dict] = []
    t_ms = LEAD_MS
    for kind, value in clip["segments"]:
        if kind == "quiet":
            seg = np.zeros(int(SR * value / 1000), np.float32)
        else:
            seg = synth(value)
            if kind == "say":
                words += word_times(value, t_ms, len(seg) * 1000 / SR)
            seg = np.concatenate([seg, np.zeros(int(SR * GAP_MS / 1000), np.float32)])
        parts.append(seg)
        t_ms += len(seg) * 1000 / SR
    audio = np.concatenate(parts)
    peak = float(np.abs(audio).max()) or 1.0
    audio = audio * (0.7 / peak)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "clip.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm.tobytes())
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav),
                        "-c:a", "flac", "-compression_level", "12",
                        str(OUT / f"{clip['id']}.flac")], check=True)
    return {
        "id": clip["id"],
        "title": clip["title"],
        "cue": clip["cue"],
        "context": clip["context"],
        "audio": f"/replay/{clip['id']}.flac",
        "duration_ms": round(len(pcm) * 1000 / SR),
        "words": words,
        "transcript": " ".join(w["text"] for w in words),
    }


def main() -> None:
    if sys.platform != "darwin":
        raise SystemExit("make_replay_clips.py uses the macOS `say` voice.")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"voice": f"macOS {VOICE} (synthesized speech)", "clips": [build(c) for c in CLIPS]}
    (OUT / "clips.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for c in manifest["clips"]:
        print(f"{c['id']:10} {c['duration_ms']:6} ms  {c['transcript']}")


if __name__ == "__main__":
    main()
