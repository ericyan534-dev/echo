"""Public hosting: per-visitor sessions, signed pairing tokens, limits.

Every test builds a fresh app with create_app() after setting the
environment, so limits and secrets are read exactly as a deployed server
reads them. TestClient is used without the context manager so the lifespan
pre-warm never runs.
"""
from __future__ import annotations

import logging
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.app import create_app
from backend.security import sign_token, verify_token

STALL_WORDS = ["I", "made", "some", "toast", "in", "the"]


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("PREDICTOR_PROVIDER", "mock")
    monkeypatch.setenv("PREFETCH", "off")
    monkeypatch.setenv("SESSION_SECRET", "test-secret")
    for k in ("EDGE_SECRET", "ALLOWED_ORIGINS", "ECHO_KILL_SWITCH", "DAILY_LLM_CALLS",
              "SESSION_MAX_S", "SESSION_IDLE_S", "MAX_SESSIONS", "SESSIONS_PER_IP_HOUR",
              "ECHO_ENV", "ECHO_HARDWARE"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def _client(**env) -> TestClient:
    return TestClient(create_app())


def _token(client: TestClient, mode: str = "live") -> str:
    r = client.post("/api/session", json={"mode": mode})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["state"] == "ready"
    return body["token"]


def _speak_until_stall(ws) -> dict:
    t = 0
    for w in STALL_WORDS:
        ws.send_json({"type": "word", "text": w, "start_ms": t, "end_ms": t + 280})
        t += 400
    ws.send_json({"type": "silence", "at_ms": t + 1500})
    return ws.receive_json()


# --- tokens --------------------------------------------------------------

def test_token_round_trip_and_tamper():
    tok = sign_token({"sid": "abc", "mode": "live"}, "k", ttl_s=60)
    assert verify_token(tok, "k")["sid"] == "abc"
    assert verify_token(tok, "other-key") is None
    head, sig = tok.rsplit(".", 1)
    assert verify_token(head + "." + sig[::-1], "k") is None
    assert verify_token("garbage", "k") is None


def test_expired_token_is_refused():
    tok = sign_token({"sid": "abc", "mode": "live"}, "k", ttl_s=-1)
    assert verify_token(tok, "k") is None


# --- isolation -------------------------------------------------------------

def test_two_visitors_share_nothing(env):
    client = _client()
    ta, tb = _token(client), _token(client)
    assert ta != tb
    with client.websocket_connect(f"/ws?token={ta}") as a, \
            client.websocket_connect(f"/ws?token={tb}") as b:
        pred = _speak_until_stall(a)
        assert pred["type"] == "prediction"
        assert pred["fragment"] == "I made some toast in the"
        # B said nothing. The next frame B sees must be the answer to its own
        # ping, never A's prediction.
        b.send_json({"type": "ping"})
        assert b.receive_json() == {"type": "pong"}
        # B speaking now starts from an empty sentence of its own.
        b.send_json({"type": "word", "text": "toast", "start_ms": 0, "end_ms": 200})
        b.send_json({"type": "word", "text": "please", "start_ms": 300, "end_ms": 500})
        b.send_json({"type": "silence", "at_ms": 2500})
        own = b.receive_json()
        assert own["type"] == "prediction"
        assert own["fragment"] == "toast please"


def test_state_is_destroyed_on_disconnect(env):
    app = create_app()
    client = TestClient(app)
    tok = _token(client)
    with client.websocket_connect(f"/ws?token={tok}") as a:
        _speak_until_stall(a)
        assert app.state.registry.active_count() == 1
    deadline = time.time() + 2
    while app.state.registry.active_count() and time.time() < deadline:
        time.sleep(0.01)
    assert app.state.registry.active_count() == 0
    # The token is spent: reconnecting with it is refused rather than
    # resuming the old sentence.
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(f"/ws?token={tok}") as again:
            again.receive_json()
    assert exc.value.code == 4401


def test_socket_without_or_with_bad_token_is_refused(env):
    client = _client()
    for path in ("/ws", "/ws?token=nope", "/ws/audio", "/ws/audio?token=nope"):
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect(path) as ws:
                ws.receive_json()
        assert exc.value.code == 4401, path


def test_audio_socket_pairs_only_with_its_own_open_session(env):
    client = _client()
    ta, tb = _token(client), _token(client)
    # B's session is not open yet: its audio socket has nothing to pair with.
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(f"/ws/audio?token={tb}") as ws:
            ws.receive_json()
    assert exc.value.code == 4404
    with client.websocket_connect(f"/ws?token={ta}") as a:
        a.send_json({"type": "ping"})
        assert a.receive_json() == {"type": "pong"}
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect(f"/ws/audio?token={tb}") as ws:
                ws.receive_json()
        assert exc.value.code == 4404


# --- edge and origin ---------------------------------------------------------

def test_edge_secret_guards_api_but_not_health(env):
    env.setenv("EDGE_SECRET", "s3")
    client = _client()
    assert client.get("/healthz").status_code == 200
    assert client.get("/api/status").status_code == 200
    assert client.post("/api/session", json={"mode": "live"}).status_code == 403
    ok = client.post("/api/session", json={"mode": "live"}, headers={"x-edge-secret": "s3"})
    assert ok.status_code == 200
    tok = ok.json()["token"]
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(f"/ws?token={tok}") as ws:
            ws.receive_json()
    assert exc.value.code == 4403
    with client.websocket_connect(f"/ws?token={tok}", headers={"x-edge-secret": "s3"}) as ws:
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}


def test_origin_check(env):
    env.setenv("ALLOWED_ORIGINS", "https://echo.liqianyan.com")
    client = _client()
    tok = _token(client)
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(f"/ws?token={tok}",
                                      headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()
    assert exc.value.code == 4403
    tok = _token(client)
    with client.websocket_connect(f"/ws?token={tok}",
                                  headers={"origin": "https://echo.liqianyan.com"}) as ws:
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}


def test_production_fails_fast_without_secrets(env):
    env.setenv("ECHO_ENV", "production")
    env.setenv("PREDICTOR_PROVIDER", "gemini")
    env.delenv("GEMINI_API_KEY", raising=False)
    env.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(RuntimeError) as exc:
        create_app()
    msg = str(exc.value)
    for name in ("GEMINI_API_KEY", "EDGE_SECRET", "ALLOWED_ORIGINS"):
        assert name in msg


def test_missing_key_is_an_error_not_a_silent_mock(env):
    env.setenv("PREDICTOR_PROVIDER", "gemini")
    env.delenv("GEMINI_API_KEY", raising=False)
    env.delenv("GOOGLE_API_KEY", raising=False)
    from backend.session import make_predictor
    from backend.config import get_settings
    with pytest.raises(RuntimeError):
        make_predictor(get_settings())


# --- limits ----------------------------------------------------------------

def test_kill_switch_stops_live_sessions_but_not_replay(env):
    env.setenv("ECHO_KILL_SWITCH", "on")
    client = _client()
    r = client.post("/api/session", json={"mode": "live"})
    assert r.status_code == 200 and r.json()["state"] == "paused"
    assert _token(client, mode="replay")
    assert client.get("/api/status").json()["live"] is False


def test_daily_budget_runs_out_into_a_plain_state(env):
    env.setenv("DAILY_LLM_CALLS", "1")
    client = _client()
    tok = _token(client)
    with client.websocket_connect(f"/ws?token={tok}") as ws:
        first = _speak_until_stall(ws)
        assert first["type"] == "prediction" and first["candidates"]
        ws.send_json({"type": "reject", "rejected": ["toaster"]})
        msg = ws.receive_json()
        assert msg == {"type": "budget_exhausted"}
    r = client.post("/api/session", json={"mode": "live"})
    assert r.json()["state"] == "budget_exhausted"
    assert client.get("/api/status").json()["live"] is False
    assert _token(client, mode="replay")


def test_concurrency_ceiling(env):
    env.setenv("MAX_SESSIONS", "1")
    client = _client()
    tok = _token(client)
    with client.websocket_connect(f"/ws?token={tok}") as ws:
        ws.send_json({"type": "ping"})
        ws.receive_json()
        r = client.post("/api/session", json={"mode": "live"})
        assert r.json()["state"] == "busy"


def test_per_address_session_limit(env):
    env.setenv("SESSIONS_PER_IP_HOUR", "2")
    client = _client()
    _token(client)
    _token(client)
    r = client.post("/api/session", json={"mode": "live"})
    assert r.status_code == 429
    assert r.json()["state"] == "rate_limited"


def test_session_time_cap(env):
    env.setenv("SESSION_MAX_S", "0.3")
    client = _client()
    tok = _token(client)
    with client.websocket_connect(f"/ws?token={tok}") as ws:
        msg = ws.receive_json()
        assert msg == {"type": "session_end", "reason": "time"}


def test_idle_cap(env):
    env.setenv("SESSION_IDLE_S", "0.3")
    client = _client()
    tok = _token(client)
    with client.websocket_connect(f"/ws?token={tok}") as ws:
        msg = ws.receive_json()
        assert msg == {"type": "session_end", "reason": "idle"}


def test_a_paused_page_keeps_its_session_by_pinging(env):
    env.setenv("SESSION_IDLE_S", "0.5")
    client = _client()
    tok = _token(client)
    with client.websocket_connect(f"/ws?token={tok}") as ws:
        for _ in range(6):
            time.sleep(0.2)
            ws.send_json({"type": "ping"})
            assert ws.receive_json() == {"type": "pong"}


def test_oversized_and_flooding_messages_are_bounded(env):
    client = _client()
    tok = _token(client)
    with client.websocket_connect(f"/ws?token={tok}") as ws:
        # One huge word is clipped, a huge context is dropped, and neither
        # kills the socket.
        ws.send_json({"type": "word", "text": "x" * 5000, "start_ms": 0, "end_ms": 10})
        ws.send_json({"type": "context", "lines": ["y" * 50_000] * 500})
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}
    tok = _token(client)
    with client.websocket_connect(f"/ws?token={tok}") as ws:
        with pytest.raises(WebSocketDisconnect) as exc:
            for _ in range(2000):
                ws.send_json({"type": "ping"})
            for _ in range(2000):
                ws.receive_json()
        assert exc.value.code == 4429


def test_no_user_speech_in_logs(env, caplog):
    caplog.set_level(logging.DEBUG)
    client = _client()
    tok = _token(client)
    with client.websocket_connect(f"/ws?token={tok}") as ws:
        _speak_until_stall(ws)
        ws.send_json({"type": "word", "text": "zebracrossing", "start_ms": "bad"})
        ws.send_json({"type": "ping"})
        ws.receive_json()
    text = caplog.text.lower()
    for w in ("toast", "zebracrossing", "made some"):
        assert w not in text


def test_failover_logs_carry_no_fragment(caplog):
    import asyncio

    from backend.predictor.base import WordPredictor
    from backend.predictor.failover import FailoverPredictor
    from backend.schemas import Candidate

    class Empty(WordPredictor):
        async def predict(self, context, fragment, **kw):
            return []

    class Ok(WordPredictor):
        async def predict(self, context, fragment, **kw):
            return [Candidate("toaster", 0.9)]

    caplog.set_level(logging.DEBUG)
    out = asyncio.run(FailoverPredictor([("a", Empty()), ("b", Ok())]).predict(
        [], "my secret sentence"))
    assert out[0].word == "toaster"
    assert "secret" not in caplog.text
    out = asyncio.run(FailoverPredictor([("a", Empty())], timeout_s=0.05).predict(
        [], "my secret sentence"))
    assert "secret" not in caplog.text
