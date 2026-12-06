"""On-request help and the Yes / No / tap-to-hear feedback change the
visitor's own session, and only theirs."""
from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.pipeline import EchoPipeline
from backend.predictor.mock import MockPredictor
from backend.schemas import SilenceTick, Word
from backend.stall_detector import StallDetector
from backend.timeline import Timeline


def _pipe():
    return EchoPipeline(StallDetector(pause_ms=1300, min_gap_ms=4000, timeline=Timeline()),
                        MockPredictor(), prefetch=False)


async def _say(pipe, words, t=0):
    for w in words:
        await pipe.handle(Word(text=w, start_ms=t, end_ms=t + 250))
        t += 300
    return t


def test_help_predicts_now_and_past_the_gap():
    async def run():
        pipe = _pipe()
        t = await _say(pipe, ["I", "made", "some", "toast", "in", "the"])
        first = await pipe.handle(SilenceTick(at_ms=t + 1500))
        assert first.trigger == "pause"
        # Inside the 4 s gap the automatic triggers are quiet; a request is not.
        again = await pipe.request_help()
        assert again.trigger == "request"
        assert again.candidates[0].word == "toaster"
    asyncio.run(run())


def test_help_with_nothing_said_returns_none():
    assert asyncio.run(_pipe().request_help()) is None


def test_accept_completes_the_sentence_in_the_conversation():
    async def run():
        pipe = _pipe()
        t = await _say(pipe, ["I", "made", "some", "toast", "in", "the"])
        await pipe.handle(SilenceTick(at_ms=t + 1500))
        assert pipe.accept("toaster")
        assert pipe.conversation.turns[-1] == "I made some toast in the toaster"
        assert pipe.feedback == [("toaster", "yes")]
        assert pipe.detector.fragment == ""
        assert not pipe.accept("toaster"), "nothing open to accept twice"
    asyncio.run(run())


def test_reject_and_heard_are_recorded():
    async def run():
        pipe = _pipe()
        t = await _say(pipe, ["I", "made", "some", "toast", "in", "the"])
        await pipe.handle(SilenceTick(at_ms=t + 1500))
        pipe.note_heard("toaster")
        await pipe.reject(["toaster"])
        assert pipe.feedback == [("toaster", "heard"), ("toaster", "no")]
    asyncio.run(run())


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("PREDICTOR_PROVIDER", "mock")
    monkeypatch.setenv("PREFETCH", "off")
    monkeypatch.delenv("EDGE_SECRET", raising=False)
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    app = create_app()
    return app, TestClient(app)


def _open(client):
    tok = client.post("/api/session", json={"mode": "live"}).json()["token"]
    return client.websocket_connect(f"/ws?token={tok}")


def test_over_the_socket_and_only_for_that_visitor(client):
    app, c = client
    with _open(c) as a, _open(c) as b:
        for i, w in enumerate(["I", "made", "some", "toast", "in", "the"]):
            a.send_json({"type": "word", "text": w, "start_ms": i * 300, "end_ms": i * 300 + 250})
        a.send_json({"type": "help"})
        pred = a.receive_json()
        assert pred["type"] == "prediction" and pred["trigger"] == "request"
        a.send_json({"type": "heard", "word": "toaster"})
        assert a.receive_json() == {"type": "noted", "action": "heard", "word": "toaster"}
        a.send_json({"type": "accept", "word": "toaster"})
        assert a.receive_json() == {"type": "noted", "action": "accept", "word": "toaster"}
        b.send_json({"type": "help"})
        assert b.receive_json() == {"type": "need_words"}
        sessions = list(app.state.registry._live.values())
        fa = [s.session.pipeline.feedback for s in sessions]
        assert sorted(map(len, fa)) == [0, 2]
        turns = [s.session.pipeline.conversation.turns for s in sessions]
        assert ["I made some toast in the toaster"] in turns and [] in turns


def test_undo_a_yes_reopens_the_search():
    async def run():
        pipe = _pipe()
        t = await _say(pipe, ["I", "made", "some", "toast", "in", "the"])
        await pipe.handle(SilenceTick(at_ms=t + 1500))
        assert pipe.accept("toaster")
        assert not pipe.unaccept("oven"), "only the last Yes can be taken back"
        assert pipe.unaccept("toaster")
        assert pipe.conversation.turns == []
        assert pipe.feedback == []
        again = await pipe.reject(["toaster"])
        assert again is not None and again.candidates[0].word == "oven"
        assert not pipe.unaccept("toaster"), "a Yes is taken back once"
    asyncio.run(run())


def test_undo_over_the_socket(client):
    app, c = client
    with _open(c) as a:
        for i, w in enumerate(["I", "made", "some", "toast", "in", "the"]):
            a.send_json({"type": "word", "text": w, "start_ms": i * 300, "end_ms": i * 300 + 250})
        a.send_json({"type": "help"})
        a.receive_json()
        a.send_json({"type": "accept", "word": "toaster"})
        a.receive_json()
        a.send_json({"type": "unaccept", "word": "toaster"})
        assert a.receive_json() == {"type": "noted", "action": "unaccept", "word": "toaster"}
        live = next(iter(app.state.registry._live.values()))
        assert live.session.pipeline.conversation.turns == []
