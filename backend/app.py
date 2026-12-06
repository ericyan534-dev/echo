"""FastAPI app: one session per visitor, two optional sockets per session.

  POST /api/session   {"mode": "live" | "replay"} -> a signed token, or a
                      plain state ("paused", "budget_exhausted", "busy",
                      "rate_limited") the page can show in words.
  /ws?token=...       the page's JSON protocol (docs/PROTOCOL.md): word /
                      silence / turn_end / acoustic / context / reject / ping
                      in; prediction / budget_exhausted / session_end / pong
                      out.
  /ws/audio?token=... optional binary PCM16 @ 16 kHz for server-side acoustic
                      detection (needs the acoustic extra, i.e. torch). The
                      public app runs detection in the browser and never
                      opens it.
  /api/status         public: is live listening available right now.
  /healthz            liveness for the host.

Start with:  uvicorn backend.app:create_app --factory
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketState

from . import __version__
from .config import Settings, get_settings
from .predictor.recorded import RecordedPredictor
from .registry import LiveSession, Registry
from .schemas import AcousticEvent, SilenceTick, TurnEnd, Word
from .security import TokenBucket, client_address, secret_matches, verify_token
from .session import make_predictor
from .stt.segments import GeminiSegmentTranscriber, words_from_text

log = logging.getLogger("echo")

ROOT = Path(__file__).resolve().parent.parent
CONSOLE_DIR = ROOT / "console"
WEB_DIR = ROOT / "web" / "dist"

# Input bounds. A word is one token from a speech recognizer; nothing real is
# longer than this. Context lines are the visitor's own "my words" hints.
MAX_MESSAGE_CHARS = 16_384
MAX_WORD_CHARS = 48
MAX_CONTEXT_LINES = 12
MAX_CONTEXT_CHARS = 200
MAX_AUDIO_FRAME = 16_000              # bytes: half a second of PCM16 @ 16 kHz
MSG_RATE, MSG_BURST = 40.0, 120.0     # messages per second per socket
MAX_SEGMENT_BYTES = 8 * 32_000        # eight seconds of PCM16 @ 16 kHz
MAX_HINTS, MAX_HINT_CHARS = 50, 40
AUDIO_RATE, AUDIO_BURST = 30.0, 60.0  # audio frames per second per socket
ACOUSTIC_KINDS = ("filler", "prolongation")

# WebSocket close codes the page understands.
CLOSE_UNAUTHORIZED = 4401
CLOSE_FORBIDDEN = 4403
CLOSE_NOT_PAIRED = 4404
CLOSE_RATE = 4429
CLOSE_NO_ACOUSTIC = 4501


def _missing_for_production(s: Settings) -> list[str]:
    missing = []
    keys = {"gemini": s.gemini_api_key, "claude": s.claude_api_key,
            "deepseek": s.deepseek_api_key}
    names = {"gemini": "GEMINI_API_KEY", "claude": "ANTHROPIC_API_KEY",
             "deepseek": "DEEPSEEK_API_KEY"}
    if s.predictor_provider in keys and not keys[s.predictor_provider]:
        missing.append(names[s.predictor_provider])
    if s.predictor_provider in ("mock", "stub"):
        missing.append("PREDICTOR_PROVIDER (mock is for tests)")
    for name, value in (("EDGE_SECRET", s.edge_secret),
                        ("SESSION_SECRET", s.session_secret),
                        ("ALLOWED_ORIGINS", s.allowed_origins)):
        if not value:
            missing.append(name)
    return missing


def _acoustic_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _opt_conf(raw: object) -> float | None:
    """Parse the optional `wearer_conf` hint off a `word` message.

    Absent, null, unparseable, or non-finite -> None, which means "unknown" and
    never suppresses. Out-of-range values are clamped rather than trusted.
    """
    if raw is None:
        return None
    try:
        val = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return min(max(val, 0.0), 1.0)


def create_app() -> FastAPI:
    settings = get_settings()
    if settings.env == "production":
        missing = _missing_for_production(settings)
        if missing:
            raise RuntimeError("Echo cannot start in production without: " + ", ".join(missing))
    live_predictor = make_predictor(settings)
    replay_predictor = RecordedPredictor(max_candidates=settings.max_candidates)
    registry = Registry(settings, live_predictor, replay_predictor)
    acoustic_ok = _acoustic_available()
    transcriber = _make_transcriber(settings)
    log.info("Echo %s: predictor %s (%s), transcription %s", __version__,
             settings.predictor_provider, _model_name(settings),
             settings.stt_model if transcriber else "off")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if acoustic_ok:
            async def prewarm() -> None:
                try:
                    from .acoustic.stream import warm_vad
                    await asyncio.to_thread(warm_vad)
                except Exception as exc:  # noqa: BLE001 - lazy load still applies
                    log.warning("Pre-warm failed (%s); models load on first use.",
                                type(exc).__name__)
            app.state.prewarm_task = asyncio.create_task(prewarm())
        yield

    app = FastAPI(title="Echo", version=__version__, lifespan=lifespan)
    app.state.registry = registry
    app.state.settings = settings
    app.state.transcriber = transcriber

    def edge_ok(headers) -> bool:
        return not settings.edge_secret or secret_matches(
            headers.get("x-edge-secret"), settings.edge_secret)

    @app.middleware("http")
    async def guard_api(request: Request, call_next):
        path = request.url.path
        if path.startswith("/api/") and path != "/api/status" and not edge_ok(request.headers):
            return JSONResponse({"detail": "forbidden"}, status_code=403)
        return await call_next(request)

    # --- HTTP -----------------------------------------------------------
    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "version": __version__}

    @app.get("/api/status")
    def api_status():
        state = registry.live_state()
        return {
            "status": "ok",
            "version": __version__,
            "live": state == "ready",
            "live_state": state,
            "replay": True,
            "transcription": app.state.transcriber is not None,
            "acoustic": "browser" + ("+server" if acoustic_ok else ""),
            "active_sessions": registry.active_count(),
        }

    @app.post("/api/session")
    async def api_session(request: Request):
        try:
            body = await request.json()
        except (json.JSONDecodeError, ValueError):
            body = {}
        mode = str(body.get("mode", "live")) if isinstance(body, dict) else "live"
        address = client_address(request.headers,
                                 request.client.host if request.client else None)
        status, payload = registry.issue(mode, address)
        return JSONResponse(payload, status_code=status)

    @app.get("/api/config")
    def api_config():
        """Who owns the transcript, and the detector's timing. Served over
        HTTP rather than as a socket greeting so /ws keeps its request and
        response shape."""
        return {
            "asr_provider": settings.asr_provider,
            "asr_mode": settings.asr_mode,
            "asr_model": settings.asr_model,
            "predictor": settings.predictor_provider,
            "stall_pause_ms": settings.pause_ms,
            "stall_min_gap_ms": settings.stall_min_gap_ms,
            "wearer_gate": settings.wearer_gate,
            "server_acoustic": acoustic_ok,
        }

    if settings.hardware_extras:
        from extras.hardware.routes import router as hardware_router
        app.include_router(hardware_router)

    # --- sockets --------------------------------------------------------
    async def admit(websocket: WebSocket) -> dict | None:
        """Accept, then check edge, origin and token; close with a code the
        page understands if any fails."""
        await websocket.accept()
        if not edge_ok(websocket.headers):
            await websocket.close(code=CLOSE_FORBIDDEN)
            return None
        origin = (websocket.headers.get("origin") or "").rstrip("/")
        if settings.allowed_origins and origin not in settings.allowed_origins:
            await websocket.close(code=CLOSE_FORBIDDEN)
            return None
        claims = verify_token(websocket.query_params.get("token"), registry.secret)
        if claims is None:
            await websocket.close(code=CLOSE_UNAUTHORIZED)
            return None
        return claims

    async def watchdog(websocket: WebSocket, live: LiveSession) -> None:
        while True:
            await asyncio.sleep(0.1)
            now = time.monotonic()
            reason = None
            if now - live.started >= settings.session_max_s:
                reason = "time"
            elif now - live.last_input >= settings.session_idle_s:
                reason = "idle"
            if reason:
                try:
                    await websocket.send_json({"type": "session_end", "reason": reason})
                    await websocket.close(code=1000)
                except Exception:  # noqa: BLE001 - already gone
                    pass
                return

    @app.websocket("/ws")
    async def ws_ui(websocket: WebSocket):
        claims = await admit(websocket)
        if claims is None:
            return
        live = registry.open(claims, on_exhausted=None)
        if live is None:
            await websocket.close(code=CLOSE_UNAUTHORIZED)
            return
        sess = live.session
        sess.attach_ui(websocket)
        bucket = TokenBucket(MSG_RATE, MSG_BURST)
        guard = asyncio.create_task(watchdog(websocket, live))
        try:
            while True:
                frame = await websocket.receive()
                if frame.get("type") == "websocket.disconnect":
                    break
                if not bucket.take():
                    await websocket.close(code=CLOSE_RATE)
                    break
                data = frame.get("bytes")
                if data is not None:
                    await _handle_segment(websocket, live, data)
                    continue
                raw = frame.get("text") or ""
                if len(raw) > MAX_MESSAGE_CHARS:
                    continue
                try:
                    msg = json.loads(raw)
                    if not isinstance(msg, dict):
                        continue
                    if await _handle_ui(websocket, live, msg):
                        live.touch()
                except WebSocketDisconnect:
                    raise
                except Exception as exc:  # noqa: BLE001 - one bad message never kills the socket
                    log.warning("ws message ignored (%s)", type(exc).__name__)
                    if websocket.client_state != WebSocketState.CONNECTED:
                        break
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            guard.cancel()
            sess.detach_ui(websocket)
            if live.audio is not None:
                try:
                    await live.audio.close(code=1000)
                except Exception:  # noqa: BLE001
                    pass
            registry.close(live.sid)

    async def _handle_ui(websocket: WebSocket, live: LiveSession, msg: dict) -> bool:
        """Route one message. True when it resets the idle timer: speech input,
        or a ping from a paused page."""
        sess = live.session
        pipeline = sess.pipeline
        kind = msg.get("type")
        if kind == "word":
            text = str(msg.get("text", ""))[:MAX_WORD_CHARS]
            raw_end = int(msg.get("end_ms", 0))
            raw_start = int(msg.get("start_ms", 0))
            end_ms = sess.ui_to_session(raw_end)
            start_ms = end_ms - max(0, raw_end - raw_start)
            await pipeline.handle(Word(
                text=text, start_ms=start_ms, end_ms=end_ms,
                is_final=bool(msg.get("is_final", True)),
                wearer_conf=_opt_conf(msg.get("wearer_conf")),
            ))
            return True
        if kind == "silence":
            speech_end = msg.get("speech_end_ms")
            await pipeline.handle(SilenceTick(
                at_ms=sess.ui_to_session(int(msg.get("at_ms", 0))),
                speech_end_ms=(sess.ui_to_session(int(speech_end))
                               if isinstance(speech_end, (int, float)) else None)))
            return False
        if kind == "hints":
            words = msg.get("words", [])
            if isinstance(words, list):
                clean = [str(w).strip()[:MAX_HINT_CHARS] for w in words[:MAX_HINTS]]
                pipeline.user_hints = [w for w in clean if w]
            return False
        if kind == "tuning":
            pause = msg.get("pause_ms")
            if isinstance(pause, (int, float)):
                pipeline.detector.pause_ms = int(min(max(pause, 800), 4000))
            return False
        if kind == "segment":
            # The header for the next binary frame: where the speech started
            # on the page clock.
            live.segment_start = int(msg.get("start_ms", 0))
            return False
        if kind == "turn_end":
            await pipeline.handle(TurnEnd())
            return True
        if kind == "acoustic":
            ev_kind = str(msg.get("kind", ""))
            if ev_kind not in ACOUSTIC_KINDS:
                return False
            conf = _opt_conf(msg.get("confidence"))
            await pipeline.handle(AcousticEvent(
                kind=ev_kind, at_ms=sess.ui_to_session(int(msg.get("at_ms", 0))),
                confidence=1.0 if conf is None else conf))
            return True
        if kind == "context":
            lines = msg.get("lines", [])
            if isinstance(lines, list) and len(lines) <= MAX_CONTEXT_LINES:
                for line in lines:
                    text = str(line)[:MAX_CONTEXT_CHARS]
                    if text.strip():
                        pipeline.conversation.add_turn(text)
            return True
        if kind == "reject":
            raw = msg.get("rejected")
            rejected = [str(w)[:MAX_WORD_CHARS] for w in raw[:6] if str(w).strip()] \
                if isinstance(raw, list) else []
            if rejected:
                await pipeline.reject(rejected)
            return True
        if kind == "help":
            if await pipeline.request_help() is None:
                await websocket.send_json({"type": "need_words"})
            return True
        if kind == "accept":
            word = str(msg.get("word", ""))[:MAX_WORD_CHARS]
            ok = pipeline.accept(word)
            await websocket.send_json({"type": "noted", "action": "accept", "word": word if ok else ""})
            return True
        if kind == "unaccept":
            word = str(msg.get("word", ""))[:MAX_WORD_CHARS]
            ok = pipeline.unaccept(word)
            await websocket.send_json({"type": "noted", "action": "unaccept", "word": word if ok else ""})
            return True
        if kind == "heard":
            word = str(msg.get("word", ""))[:MAX_WORD_CHARS]
            pipeline.note_heard(word)
            await websocket.send_json({"type": "noted", "action": "heard", "word": word})
            return True
        if kind == "ping":
            # A paused page pings to keep its session; the session cap still
            # ends it, so an abandoned tab cannot hold one open for long.
            await websocket.send_json({"type": "pong"})
            return True
        return False

    async def _handle_segment(websocket: WebSocket, live: LiveSession, pcm: bytes) -> None:
        """One stretch of speech from a browser without speech recognition."""
        start = live.segment_start
        live.segment_start = None
        if (start is None or not pcm or len(pcm) > MAX_SEGMENT_BYTES
                or live.mode != "live" or app.state.transcriber is None):
            return
        seconds = len(pcm) / 32000
        if live.audio_seconds + seconds > settings.session_audio_s:
            await websocket.send_json({"type": "transcript_limit"})
            return
        if registry.live_state() != "ready" or not registry.budget.take():
            await websocket.send_json({"type": "budget_exhausted"})
            return
        live.audio_seconds += seconds
        live.touch()
        async with live.segment_lock:   # words arrive in the order they were spoken
            try:
                text = await asyncio.wait_for(
                    app.state.transcriber.transcribe(pcm, live.session.pipeline.user_hints),
                    timeout=8.0)
            except Exception as exc:  # noqa: BLE001 - a lost segment never kills the socket
                log.warning("transcription failed (%s)", type(exc).__name__)
                await websocket.send_json({"type": "transcript", "words": [], "ok": False})
                return
            sess = live.session
            words = words_from_text(text, start, int(seconds * 1000))
            await websocket.send_json({"type": "transcript", "ok": True,
                                       "words": [w.text for w in words]})
            for w in words:
                end = sess.ui_to_session(w.end_ms)
                await sess.pipeline.handle(Word(text=w.text, start_ms=end - (w.end_ms - w.start_ms),
                                                end_ms=end))

    @app.websocket("/ws/audio")
    async def ws_audio(websocket: WebSocket):
        claims = await admit(websocket)
        if claims is None:
            return
        live = registry.get(str(claims.get("sid", "")))
        if live is None or live.audio is not None:
            await websocket.close(code=CLOSE_NOT_PAIRED)
            return
        if not acoustic_ok:
            await websocket.close(code=CLOSE_NO_ACOUSTIC)
            return
        live.audio = websocket
        sess = live.session
        channels = sess.new_audio_channels()
        bucket = TokenBucket(AUDIO_RATE, AUDIO_BURST)
        try:
            while registry.get(live.sid) is live:
                pcm = await websocket.receive_bytes()
                if not bucket.take():
                    await websocket.close(code=CLOSE_RATE)
                    break
                if len(pcm) > MAX_AUDIO_FRAME:
                    continue
                live.touch()
                try:
                    await sess.handle_audio_events(channels, pcm)
                except Exception as exc:  # noqa: BLE001
                    log.warning("ws/audio frame ignored (%s)", type(exc).__name__)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            channels.close()
            if live.audio is websocket:
                live.audio = None

    # --- static ---------------------------------------------------------
    if CONSOLE_DIR.is_dir():
        app.mount("/console", StaticFiles(directory=str(CONSOLE_DIR), html=True), name="console")
    if WEB_DIR.is_dir():
        app.mount("/", _SinglePageFiles(directory=str(WEB_DIR), html=True), name="web")
    return app


class _SinglePageFiles(StaticFiles):
    """The built page: unknown paths such as /listen get index.html."""

    async def get_response(self, path: str, scope):
        from starlette.exceptions import HTTPException as StarletteHTTPException

        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if (exc.status_code != 404 or "." in path.rsplit("/", 1)[-1]
                    or path.startswith(("api/", "ws"))):
                raise
            return await super().get_response("index.html", scope)


def _make_transcriber(s: Settings):
    """Server transcription needs a Gemini key; without one the page offers typing."""
    if not s.gemini_api_key:
        return None
    try:
        return GeminiSegmentTranscriber(s.gemini_api_key, s.stt_model)
    except Exception as exc:  # noqa: BLE001 - the SDK is part of requirements.txt
        log.warning("transcription unavailable (%s)", type(exc).__name__)
        return None


def _model_name(s: Settings) -> str:
    return {"gemini": s.gemini_model, "claude": s.claude_model,
            "deepseek": s.deepseek_model, "local": s.local_llm_model}.get(
        s.predictor_provider, s.predictor_provider)
