"""Record what the live model answers for the replay clips.

Plays each clip in web/public/replay/clips.json through the same path a
replay session takes in the browser: the clip's context lines, its words at
their times, the acoustic detector's events, and a silence tick every 250 ms.
The pipeline runs with the configured live predictor wrapped in a recorder,
and every fragment the model was asked about is saved with its answer to
backend/replay/recorded.json. Replay sessions answer from that file.

Usage:  python scripts/record_replay.py          (needs GEMINI_API_KEY)
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.acoustic.stream import AcousticStream  # noqa: E402
from backend.config import get_settings  # noqa: E402
from backend.predictor.base import WordPredictor  # noqa: E402
from backend.predictor.recorded import recorded_key  # noqa: E402
from backend.session import EchoSession, make_predictor  # noqa: E402
from backend.schemas import AcousticEvent, SilenceTick, Word  # noqa: E402

CLIPS = ROOT / "web" / "public" / "replay" / "clips.json"
OUT = ROOT / "backend" / "replay" / "recorded.json"


class Recorder(WordPredictor):
    def __init__(self, inner: WordPredictor) -> None:
        self.inner = inner
        self.answers: dict[str, list[dict]] = {}

    async def predict(self, context, fragment, excluded=None, entities=None, already_served=None):
        out = await self.inner.predict(context, fragment, excluded=excluded, entities=entities,
                                       already_served=already_served)
        self.answers[recorded_key(fragment, excluded)] = [
            {"word": c.word, "confidence": round(c.confidence, 3)} for c in out]
        return out


def acoustic_events(clip_id: str) -> list[AcousticEvent]:
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i",
                          str(CLIPS.parent / f"{clip_id}.flac"), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    s = get_settings()
    stream = AcousticStream(model_path=s.acoustic_model, conf_thresh=s.acoustic_conf,
                            min_voiced_ms=s.acoustic_min_voiced_ms,
                            refractory_ms=s.acoustic_refractory_ms)
    events: list[AcousticEvent] = []
    for i in range(0, len(raw), 3200):
        events += stream.feed(raw[i:i + 3200])
    return events


async def play(clip: dict, recorder: Recorder) -> list:
    sess = EchoSession(get_settings(), predictor=recorder)
    sent = []

    async def capture(payload):
        sent.append(payload)

    sess.broadcast_ui = capture
    for line in clip["context"]:
        sess.pipeline.conversation.add_turn(line)
    timeline = [(w["end_ms"], "word", w) for w in clip["words"]]
    timeline += [(e.at_ms, "acoustic", e) for e in acoustic_events(clip["id"])]
    first = clip["words"][0]["end_ms"]
    timeline += [(t, "tick", None) for t in range(first + 250, clip["duration_ms"], 250)]
    timeline.sort(key=lambda x: (x[0], x[1] != "word"))
    clock = 0
    for at, kind, item in timeline:
        await asyncio.sleep((at - clock) / 1000)
        clock = at
        if kind == "word":
            await sess.pipeline.handle(Word(text=item["text"], start_ms=item["start_ms"],
                                            end_ms=item["end_ms"]))
        elif kind == "acoustic":
            await sess.pipeline.handle(item)
        else:
            await sess.pipeline.handle(SilenceTick(at_ms=at))
    await asyncio.sleep(1.0)
    preds = [p for p in sent if p.get("type") == "prediction" and p["final"]]
    # A visitor may answer "No" during a replay: record the next guesses too.
    for p in preds[-1:]:
        rejected = [c["word"] for c in p["candidates"][:1]]
        if rejected:
            await sess.pipeline.reject(rejected)
            await asyncio.sleep(0.5)
    return [p for p in sent if p.get("type") == "prediction"]


async def main() -> None:
    recorder = Recorder(make_predictor(get_settings()))
    clips = json.loads(CLIPS.read_text())["clips"]
    for clip in clips:
        preds = await play(clip, recorder)
        for p in preds:
            print(f"{clip['id']:10} {p['trigger']:16} {p['served']:9} final={p['final']} "
                  f"{[c['word'] for c in p['candidates']]}  <- {p['fragment']!r}")
    s = get_settings()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "provider": s.predictor_provider,
        "model": s.gemini_model if s.predictor_provider == "gemini" else s.predictor_provider,
        "answers": recorder.answers,
    }, indent=2) + "\n")
    print("wrote", OUT.relative_to(ROOT), len(recorder.answers), "answers")
    # The word each clip ends on, shown on the resting card before anything plays.
    from backend.predictor.recorded import RecordedPredictor
    replay = RecordedPredictor(OUT)
    manifest = json.loads(CLIPS.read_text())
    for clip in manifest["clips"]:
        found = await replay.predict(clip["context"], clip["transcript"])
        clip["found"] = found[0].word if found else ""
    CLIPS.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
