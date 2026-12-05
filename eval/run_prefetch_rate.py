"""How many model calls does a minute of speech cost, and how fast is the word?

Drives EchoPipeline with a simulated speaker: words at a given rate, short
gaps between words, a phrase pause of 250 to 900 ms every five to nine words, a sentence end
(a 2.6 s pause, then turn_end) every twelve to eighteen words, and a
word-finding stall (1.8 s of silence mid-sentence) at a fixed rate. Silence
ticks arrive every 250 ms, as the page sends them. The predictor counts calls
and answers after a fixed delay.

Runs both prefetch modes on the same seeded speech and reports, per minute:
model calls, stalls served, calls per stall, and the stall-to-word latency
(0 when the answer was already cached).

Usage:  python eval/run_prefetch_rate.py
Output: eval/results/prefetch_rate.json
"""
from __future__ import annotations

import asyncio
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.pipeline import EchoPipeline  # noqa: E402
from backend.predictor.base import WordPredictor  # noqa: E402
from backend.schemas import Candidate, SilenceTick, TurnEnd, Word  # noqa: E402
from backend.stall_detector import StallDetector  # noqa: E402
from backend.timeline import Timeline  # noqa: E402

SPEED = 20.0  # simulated time runs this many times faster than real time
TEXT = ("yesterday we went to the park with the kids and had lunch near the lake then my "
        "daughter wanted ice cream so we walked over to the little shop on the corner and "
        "after that we drove home because it started raining and the dog was getting tired "
        "later my sister called about the birthday party next weekend and we talked about "
        "who is bringing the cake and the drinks").split()


class Counting(WordPredictor):
    def __init__(self, delay_ms: float) -> None:
        self.calls = 0
        self.delay_ms = delay_ms

    async def predict(self, context, fragment, **kw):
        self.calls += 1
        await asyncio.sleep(self.delay_ms / 1000 / SPEED)
        return [Candidate(word="x", confidence=0.9)]


def speech(wpm: int, seconds: int, stalls_per_min: float, seed: int):
    """Yield (kind, at_ms, payload) events for a simulated speaker."""
    rng = random.Random(seed)
    word_ms = 60000 / wpm
    t = 0.0
    n = 0
    next_phrase = rng.randint(5, 9)
    next_sentence = rng.randint(12, 18)
    since_sentence = 0
    stall_every = 60000 / stalls_per_min if stalls_per_min else float("inf")
    next_stall = stall_every / 2
    while t < seconds * 1000:
        w = TEXT[n % len(TEXT)]
        n += 1
        since_sentence += 1
        dur = word_ms * 0.75
        yield ("word", t, (w, int(t), int(t + dur)))
        end = t + dur
        if since_sentence >= next_sentence:
            gap, kind = 2600.0, "sentence"
            since_sentence = 0
            next_sentence = rng.randint(12, 18)
        elif t >= next_stall and since_sentence >= 3:
            gap, kind = 1800.0, "stall"
            next_stall += stall_every
        elif n % next_phrase == 0:
            gap, kind = rng.uniform(250, 900), "phrase"
            next_phrase = rng.randint(5, 9)
        else:
            gap, kind = word_ms * 0.25, "word"
        tick = end + 250
        while tick < end + gap:
            yield ("tick", tick, None)
            tick += 250
        if kind == "sentence":
            yield ("turn_end", end + gap, None)
        t = end + gap


async def run(mode: str, wpm: int, delay_ms: float, stalls_per_min: float, seed: int = 7,
              pause_ms: int = 500):
    pred = Counting(delay_ms)
    pipe = EchoPipeline(StallDetector(pause_ms=1300, min_gap_ms=4000, timeline=Timeline()),
                        pred, prefetch=True, prefetch_every=3, prefetch_mode=mode,
                        prefetch_pause_ms=pause_ms)
    lat: list[float] = []
    served: dict[str, int] = {}
    clock = 0.0
    for kind, at, payload in speech(wpm, 60, stalls_per_min, seed):
        await asyncio.sleep(max(0.0, at - clock) / 1000 / SPEED)
        clock = at
        if kind == "word":
            text, s, e = payload
            p = await pipe.handle(Word(text=text, start_ms=s, end_ms=e))
        elif kind == "tick":
            p = await pipe.handle(SilenceTick(at_ms=int(at)))
        else:
            p = await pipe.handle(TurnEnd())
        if p is not None:
            # Pipeline latency is wall time; scale it back to simulated ms.
            lat.append(p.latency_ms * SPEED)
            served[p.served] = served.get(p.served, 0) + 1
    await asyncio.sleep(delay_ms / 1000 / SPEED * 2)
    stalls = sum(served.values())
    return {
        "mode": mode if mode == "words" else f"pause@{pause_ms}", "wpm": wpm, "llm_ms": delay_ms, "stalls_per_min": stalls_per_min,
        "calls": pred.calls, "stalls": stalls,
        "calls_per_stall": round(pred.calls / stalls, 2) if stalls else None,
        "served": served,
        "word_latency_ms_median": round(statistics.median(lat)) if lat else None,
        "word_latency_ms_max": round(max(lat)) if lat else None,
    }


async def main() -> list[dict]:
    rows = []
    for wpm in (90, 150):
        for delay in (700, 1500):
            rows.append(await run("words", wpm, delay, stalls_per_min=3))
            for pause_ms in (500, 700):
                rows.append(await run("pause", wpm, delay, stalls_per_min=3, pause_ms=pause_ms))
    return rows


if __name__ == "__main__":
    rows = asyncio.run(main())
    print(f"{'mode':9} {'wpm':>4} {'llm':>5} {'calls/min':>9} {'stalls':>6} {'calls/stall':>11} "
          f"{'median ms':>9} {'max ms':>7}  served")
    for r in rows:
        print(f"{r['mode']:9} {r['wpm']:>4} {r['llm_ms']:>5.0f} {r['calls']:>9} {r['stalls']:>6} "
              f"{str(r['calls_per_stall']):>11} {str(r['word_latency_ms_median']):>9} "
              f"{str(r['word_latency_ms_max']):>7}  {r['served']}")
    out = ROOT / "eval" / "results" / "prefetch_rate.json"
    out.write_text(json.dumps({"speed": SPEED, "rows": rows}, indent=2) + "\n")
    print("wrote", out.relative_to(ROOT))
