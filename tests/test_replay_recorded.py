"""Replay sessions answer from the recorded model output and spend nothing."""
from __future__ import annotations

import asyncio
import json

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.predictor.recorded import RecordedPredictor, recorded_key


def _write(tmp_path, answers):
    p = tmp_path / "rec.json"
    p.write_text(json.dumps({"answers": answers}))
    return p


def test_exact_prefix_and_rejected_lookups(tmp_path):
    path = _write(tmp_path, {
        "I made some toast in the": [{"word": "toaster", "confidence": 1.0},
                                     {"word": "oven", "confidence": 0.8}],
        recorded_key("I made some toast in the", ["toaster"]): [
            {"word": "broiler", "confidence": 0.8}],
    })
    rp = RecordedPredictor(path)
    run = asyncio.run
    assert [c.word for c in run(rp.predict([], "i made  some toast in the"))] == ["toaster", "oven"]
    assert [c.word for c in run(rp.predict([], "I made some toast in the morning"))] == \
        ["toaster", "oven"]
    assert [c.word for c in run(rp.predict([], "I made some toast in the", excluded=["toaster"]))] \
        == ["broiler"]
    assert run(rp.predict([], "something else entirely")) == []


def test_shipped_recording_covers_every_clip():
    clips = json.load(open("web/public/replay/clips.json"))["clips"]
    rp = RecordedPredictor()
    for clip in clips:
        out = asyncio.run(rp.predict(clip["context"], clip["transcript"]))
        assert out, clip["id"]


def test_replay_session_does_not_touch_the_daily_budget(monkeypatch):
    monkeypatch.setenv("PREDICTOR_PROVIDER", "mock")
    monkeypatch.setenv("DAILY_LLM_CALLS", "0")
    app = create_app()
    client = TestClient(app)
    assert client.post("/api/session", json={"mode": "live"}).json()["state"] == "budget_exhausted"
    tok = client.post("/api/session", json={"mode": "replay"}).json()["token"]
    with client.websocket_connect(f"/ws?token={tok}") as ws:
        t = 0
        for w in ["I", "made", "some", "toast", "in", "the"]:
            ws.send_json({"type": "word", "text": w, "start_ms": t, "end_ms": t + 250})
            t += 300
        ws.send_json({"type": "silence", "at_ms": t + 1500})
        msg = ws.receive_json()
    assert msg["type"] == "prediction"
    assert msg["candidates"][0]["word"] == "toaster"
    assert app.state.registry.budget.used == 0
