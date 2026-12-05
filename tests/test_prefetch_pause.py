"""Prefetch on pause onset, joining an in-flight call, and the streamed first word."""
from __future__ import annotations

import asyncio

from backend.pipeline import EchoPipeline
from backend.predictor.base import WordPredictor
from backend.schemas import Candidate, Prediction, SilenceTick, Word
from backend.stall_detector import StallDetector
from backend.timeline import Timeline


class Counting(WordPredictor):
    def __init__(self, delay: float = 0.0) -> None:
        self.calls = 0
        self.delay = delay

    async def predict(self, context, fragment, **kw):
        self.calls += 1
        await asyncio.sleep(self.delay)
        return [Candidate("toaster", 0.9), Candidate("oven", 0.5)]


def _pipe(pred, sink=None, **kw):
    return EchoPipeline(
        StallDetector(pause_ms=1300, min_gap_ms=4000, timeline=Timeline()), pred,
        prefetch=True, prefetch_mode="pause", prefetch_pause_ms=500,
        on_prediction=sink, **kw)


async def _say(pipe, words, t=0, gap=300):
    for w in words:
        await pipe.handle(Word(text=w, start_ms=t, end_ms=t + gap - 50))
        t += gap
    return t


def test_fluent_speech_makes_no_speculative_calls():
    async def run():
        pred = Counting()
        pipe = _pipe(pred)
        t = 0
        for _ in range(20):
            t = await _say(pipe, ["we", "walked", "over", "to", "the", "shop"], t)
            # ticks inside the gaps between words never reach 500 ms of quiet
            await pipe.handle(SilenceTick(at_ms=t - 100))
        await asyncio.sleep(0.01)
        return pred.calls
    assert asyncio.run(run()) == 0


def test_one_call_per_pause_and_the_stall_is_served_from_it():
    async def run():
        pred = Counting()
        pipe = _pipe(pred)
        t = await _say(pipe, ["I", "made", "some", "toast", "in", "the"])
        last_end = t - 50
        for at in range(last_end + 250, last_end + 1600, 250):
            p = await pipe.handle(SilenceTick(at_ms=at))
            await asyncio.sleep(0)
            if p is not None:
                return pred.calls, p
        return pred.calls, None
    calls, p = asyncio.run(run())
    assert p is not None and p.served == "prefetch"
    assert p.candidates[0].word == "toaster"
    assert calls == 1


def test_a_stall_joins_the_call_already_in_flight():
    async def run():
        pred = Counting(delay=0.2)
        pipe = _pipe(pred)
        t = await _say(pipe, ["I", "made", "some", "toast", "in", "the"])
        last_end = t - 50
        await pipe.handle(SilenceTick(at_ms=last_end + 600))   # starts the call
        p = await pipe.handle(SilenceTick(at_ms=last_end + 1400))  # fires at once
        return pred.calls, p
    calls, p = asyncio.run(run())
    assert calls == 1
    assert p.served == "prefetch"
    assert p.candidates[0].word == "toaster"


class Streaming(WordPredictor):
    async def predict(self, context, fragment, **kw):
        return [Candidate("toaster", 0.9), Candidate("oven", 0.5)]

    async def predict_stream(self, context, fragment, **kw):
        yield [Candidate("toaster", 0.9)]
        await asyncio.sleep(0.01)
        yield [Candidate("toaster", 0.9), Candidate("oven", 0.5)]


def test_streamed_first_word_goes_out_before_the_full_list():
    sent: list[Prediction] = []

    async def sink(p):
        sent.append(p)

    async def run():
        pipe = EchoPipeline(StallDetector(pause_ms=1300, timeline=Timeline()), Streaming(),
                            prefetch=False, on_prediction=sink)
        t = await _say(pipe, ["I", "made", "some", "toast", "in", "the"])
        return await pipe.handle(SilenceTick(at_ms=t + 1500))
    final = asyncio.run(run())
    assert [p.final for p in sent] == [False, True]
    assert [c.word for c in sent[0].candidates] == ["toaster"]
    assert [c.word for c in final.candidates] == ["toaster", "oven"]


