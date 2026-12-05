"""My words as hints, the pause threshold, server transcription of speech
segments, and a public status that names no model or vendor."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.stt.segments import pcm_to_wav, words_from_text


class FakeTranscriber:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[tuple[int, list[str]]] = []

    async def transcribe(self, pcm16: bytes, vocabulary: list[str]) -> str:
        self.calls.append((len(pcm16), list(vocabulary)))
        return self.text


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("PREDICTOR_PROVIDER", "mock")
    monkeypatch.setenv("PREFETCH", "off")
    for k in ("EDGE_SECRET", "ALLOWED_ORIGINS", "DAILY_LLM_CALLS", "SESSION_AUDIO_S"):
        monkeypatch.delenv(k, raising=False)
    return create_app


def _open(client, mode="live"):
    tok = client.post("/api/session", json={"mode": mode}).json()["token"]
    return client.websocket_connect(f"/ws?token={tok}")


def test_status_names_no_model_or_vendor(app):
    body = TestClient(app()).get("/api/status").json()
    assert set(body) >= {"status", "version", "live", "replay", "acoustic"}
    assert "provider" not in body and "model" not in body
    assert "gemini" not in str(body).lower() and "mock" not in str(body).lower()


def test_my_words_reach_the_predictor_as_hints(app):
    c = TestClient(app())
    with _open(c) as ws:
        ws.send_json({"type": "hints", "words": ["Priya", "Boston", "x" * 500]})
        for i, w in enumerate(["I", "am", "going", "to", "visit", "my"]):
            ws.send_json({"type": "word", "text": w, "start_ms": i * 300, "end_ms": i * 300 + 250})
        ws.send_json({"type": "help"})
        pred = ws.receive_json()
    # The mock answers from the hints when nothing in the sentence matches.
    assert [x["word"] for x in pred["candidates"]][:2] == ["Priya", "Boston"]


def test_pause_threshold_is_tunable_within_bounds(app):
    application = app()
    c = TestClient(application)
    with _open(c) as ws:
        ws.send_json({"type": "tuning", "pause_ms": 2200})
        ws.send_json({"type": "ping"})
        ws.receive_json()
        live = next(iter(application.state.registry._live.values()))
        assert live.session.pipeline.detector.pause_ms == 2200
        ws.send_json({"type": "tuning", "pause_ms": 50})
        ws.send_json({"type": "ping"})
        ws.receive_json()
        assert live.session.pipeline.detector.pause_ms == 800


def test_a_speech_segment_becomes_words_and_a_stall(app):
    application = app()
    fake = FakeTranscriber("i made some toast in the")
    application.state.transcriber = fake
    c = TestClient(application)
    with _open(c) as ws:
        ws.send_json({"type": "hints", "words": ["Priya"]})
        ws.send_json({"type": "segment", "start_ms": 1000})
        ws.send_bytes(b"\x00\x00" * 16000 * 2)          # two seconds of speech
        msg = ws.receive_json()
        assert msg == {"type": "transcript", "ok": True,
                       "words": ["i", "made", "some", "toast", "in", "the"]}
        ws.send_json({"type": "silence", "at_ms": 3000 + 1500, "speech_end_ms": 3000})
        pred = ws.receive_json()
    assert pred["type"] == "prediction" and pred["candidates"][0]["word"] == "toaster"
    assert fake.calls == [(64000, ["Priya"])]


def test_segments_are_capped_per_session_and_refused_in_replay(app, monkeypatch):
    monkeypatch.setenv("SESSION_AUDIO_S", "1")
    application = app()
    fake = FakeTranscriber("hello there")
    application.state.transcriber = fake
    c = TestClient(application)
    with _open(c) as ws:
        ws.send_json({"type": "segment", "start_ms": 0})
        ws.send_bytes(b"\x00\x00" * 16000 * 2)
        assert ws.receive_json() == {"type": "transcript_limit"}
    with _open(c, mode="replay") as ws:
        ws.send_json({"type": "segment", "start_ms": 0})
        ws.send_bytes(b"\x00\x00" * 8000)
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}
    assert fake.calls == []


def test_segments_spend_the_daily_budget(app, monkeypatch):
    monkeypatch.setenv("DAILY_LLM_CALLS", "0")
    application = app()
    application.state.transcriber = FakeTranscriber("hi")
    c = TestClient(application)
    tok = c.post("/api/session", json={"mode": "replay"}).json()["token"]
    assert tok  # live is refused when the budget is spent; replay is not
    assert c.post("/api/session", json={"mode": "live"}).json()["state"] == "budget_exhausted"


def test_words_are_spread_across_the_segment():
    words = words_from_text("Um, the THING you know", 1000, 2000)
    assert [w.text for w in words] == ["Um", "the", "THING", "you", "know"]
    assert words[0].start_ms == 1000 and words[-1].end_ms == 3000
    assert words_from_text("", 0, 1000) == []


def test_wav_header():
    wav = pcm_to_wav(b"\x00\x00" * 160)
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE" and len(wav) == 44 + 320
