"""Export the acoustic channel for the browser, and the fixtures that prove it.

Writes to web/public/models/:
  fillernet.onnx  one second of 16 kHz PCM in, FillerNet logits out (the
                  log-mel front end is inside the graph)
  envelope.onnx   one 50 ms frame in, the 64-bin log-mel envelope the
                  prolongation rule compares, out
  silero_vad.onnx Silero VAD v5 (16 kHz, opset 15), copied from the
                  silero-vad package (MIT)

and web/src/engine/__fixtures__/acoustic_expected.json: the events the
Python AcousticStream emits on each replay clip with the live server's
settings. The browser engine's tests must reproduce them.

Usage:  python scripts/export_onnx.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.acoustic.features import logmel  # noqa: E402
from backend.acoustic.model import load_checkpoint  # noqa: E402
from backend.acoustic.stream import AcousticStream  # noqa: E402
from backend.config import get_settings  # noqa: E402

MODELS = ROOT / "web" / "public" / "models"
FIXTURES = ROOT / "web" / "src" / "engine" / "__fixtures__"
CLIPS = ROOT / "web" / "public" / "replay"


class FillerE2E(torch.nn.Module):
    def __init__(self, net: torch.nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, pcm: torch.Tensor) -> torch.Tensor:
        return self.net(logmel(pcm).unsqueeze(1))


class Envelope(torch.nn.Module):
    def forward(self, pcm: torch.Tensor) -> torch.Tensor:
        return logmel(pcm).mean(dim=-1)


def export(module: torch.nn.Module, example: torch.Tensor, path: Path) -> None:
    import onnxruntime as ort

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(module, example, str(path), input_names=["pcm"],
                          output_names=["out"], opset_version=18, dynamo=True,
                          external_data=False)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"pcm": example.numpy()})[0]
    with torch.no_grad():
        want = module(example).numpy()
    err = float(np.abs(got - want).max())
    print(f"{path.name:16} {path.stat().st_size / 1024:6.0f} KB  max |torch - onnx| {err:.1e}")
    assert err < 1e-3, err


def clip_pcm(clip_id: str) -> bytes:
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(CLIPS / f"{clip_id}.flac"),
                           "-f", "s16le", "-"], capture_output=True, check=True).stdout


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    s = get_settings()
    net = load_checkpoint(ROOT / "models" / "fillernet.pt")
    torch.manual_seed(0)
    export(FillerE2E(net).eval(), torch.randn(1, 16000) * 0.1, MODELS / "fillernet.onnx")
    export(Envelope().eval(), torch.randn(1, 800) * 0.1, MODELS / "envelope.onnx")
    import silero_vad
    src = Path(silero_vad.__file__).parent / "data" / "silero_vad_16k_op15.onnx"
    shutil.copyfile(src, MODELS / "silero_vad.onnx")

    expected = {"settings": {"conf_thresh": s.acoustic_conf,
                             "min_voiced_ms": s.acoustic_min_voiced_ms,
                             "refractory_ms": s.acoustic_refractory_ms},
                "clips": {}}
    for clip in json.loads((CLIPS / "clips.json").read_text())["clips"]:
        stream = AcousticStream(model_path=s.acoustic_model, conf_thresh=s.acoustic_conf,
                                min_voiced_ms=s.acoustic_min_voiced_ms,
                                refractory_ms=s.acoustic_refractory_ms)
        raw = clip_pcm(clip["id"])
        events = []
        for i in range(0, len(raw), 3200):
            events += [{"kind": e.kind, "at_ms": e.at_ms, "confidence": e.confidence}
                       for e in stream.feed(raw[i:i + 3200])]
        expected["clips"][clip["id"]] = events
        print(f"{clip['id']:10} {events}")
    (FIXTURES / "acoustic_expected.json").write_text(json.dumps(expected, indent=2) + "\n")


if __name__ == "__main__":
    main()
