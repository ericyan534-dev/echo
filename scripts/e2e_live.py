"""End-to-end live test against a running Echo with the real Gemini predictor.

Drives the browser's JSON protocol over real WebSockets (session token,
context, words, silence ticks) and checks that the model's words are
sensible, that a stall after a pause is served from the speculative call,
and, against a local server with the acoustic extra, that a real "um"
streamed to /ws/audio triggers a suggestion.

    python -m scripts.e2e_live                          # starts a local server (needs GEMINI_API_KEY)
    python -m scripts.e2e_live --url https://echo.liqianyan.com   # the deployed app, through its edge

Each case is one live session, so a run makes about eight model calls.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import websockets

ROOT = Path(__file__).resolve().parent.parent

CASES = [
    {
        "name": "toaster (pause stall)",
        "context": ["So what did you have for breakfast?"],
        "words": ["I", "made", "some", "toast", "in", "the"],
        "accept": {"toaster", "oven"},
    },
    {
        "name": "Maria (name from context)",
        "context": ["My sister Maria visited yesterday.", "She wants me to call her."],
        "words": ["I", "need", "to", "call", "um", "the"],
        "accept": {"maria", "sister"},
    },
    {
        "name": "Tokyo (place from fragment)",
        "context": ["Where are you traveling next month?"],
        "words": ["we're", "flying", "to", "the", "big", "city", "in", "Japan", "called"],
        "accept": {"tokyo"},
    },
    {
        "name": "plumber (description)",
        "context": ["Did you sort out the leak?"],
        "words": ["I", "need", "to", "call", "the", "man", "who", "fixes", "pipes"],
        "accept": {"plumber"},
    },
]


class Target:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")
        self.ws_base = self.base.replace("https://", "wss://").replace("http://", "ws://")
        self.origin = self.base

    def token(self) -> str:
        r = httpx.post(f"{self.base}/api/session", json={"mode": "live"},
                       headers={"origin": self.origin}, timeout=10)
        body = r.json()
        assert body.get("state") == "ready", f"no session: {body}"
        return body["token"]

    def connect(self, path: str = "/ws"):
        return websockets.connect(f"{self.ws_base}{path}?token={self.token()}",
                                  origin=self.origin, open_timeout=15)


async def recv_prediction(ws, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=max(0.1, deadline - time.monotonic()))
        msg = json.loads(raw)
        if msg.get("type") == "prediction" and msg.get("final", True):
            return msg


async def say(ws, words: list[str], pace_s: float = 0.0) -> int:
    t = 0
    for w in words:
        await ws.send(json.dumps({"type": "word", "text": w, "start_ms": t, "end_ms": t + 280}))
        t += 400
        if pace_s:
            await asyncio.sleep(pace_s)
    return t


async def run_case(target: Target, case: dict) -> bool:
    async with target.connect() as ws:
        await ws.send(json.dumps({"type": "context", "lines": case["context"]}))
        t = await say(ws, case["words"])
        t0 = time.perf_counter()
        await ws.send(json.dumps({"type": "silence", "at_ms": t + 1500}))
        msg = await recv_prediction(ws)
        wall_ms = (time.perf_counter() - t0) * 1000
    words = [c["word"].lower() for c in msg["candidates"]]
    hit = any(any(a in w for a in case["accept"]) for w in words)
    print(f"  [{'PASS' if hit else 'FAIL'}] {case['name']}")
    print(f"         fragment : {msg['fragment']!r}  (trigger={msg['trigger']}, served={msg['served']})")
    print(f"         predicted: {[(c['word'], c['confidence']) for c in msg['candidates']]}")
    print(f"         latency  : model={msg['latency_ms']:.0f} ms, round trip={wall_ms:.0f} ms")
    return hit


async def run_prefetch(target: Target) -> bool:
    """Pause onset starts the speculative call; the stall 600 ms later is
    served from it, close to instantly."""
    async with target.connect() as ws:
        await ws.send(json.dumps({"type": "context", "lines": ["What did you have for breakfast?"]}))
        t = await say(ws, ["I", "made", "some", "toast", "in", "the"], pace_s=0.1)
        last_end = t - 400 + 280
        await ws.send(json.dumps({"type": "silence", "at_ms": last_end + 750}))  # pause onset
        await asyncio.sleep(1.5)                                                # the model answers meanwhile
        t0 = time.perf_counter()
        await ws.send(json.dumps({"type": "silence", "at_ms": last_end + 1400}))  # the stall
        msg = await recv_prediction(ws)
        wall_ms = (time.perf_counter() - t0) * 1000
    ok = msg["served"] == "prefetch"
    print(f"  [{'PASS' if ok else 'FAIL'}] prefetch on pause onset (served={msg['served']}, "
          f"pipeline {msg['latency_ms']} ms, round trip {wall_ms:.0f} ms)")
    print(f"         predicted: {[(c['word'], c['confidence']) for c in msg['candidates']]}")
    return ok


async def run_help_and_feedback(target: Target) -> bool:
    """On request: the word comes without waiting for a pause; Yes completes
    the sentence on the server, and the next request uses it."""
    async with target.connect() as ws:
        await ws.send(json.dumps({"type": "context", "lines": ["What are you cooking?"]}))
        await say(ws, ["I", "am", "boiling", "water", "in", "the"])
        t0 = time.perf_counter()
        await ws.send(json.dumps({"type": "help"}))
        msg = await recv_prediction(ws)
        wall_ms = (time.perf_counter() - t0) * 1000
        word = msg["candidates"][0]["word"] if msg["candidates"] else ""
        await ws.send(json.dumps({"type": "accept", "word": word}))
        noted = json.loads(await asyncio.wait_for(ws.recv(), 5))
    ok = msg["trigger"] == "request" and bool(word) and noted == {
        "type": "noted", "action": "accept", "word": word}
    print(f"  [{'PASS' if ok else 'FAIL'}] help on request, then Yes (word={word!r}, "
          f"round trip {wall_ms:.0f} ms, server noted the Yes: {noted.get('action') == 'accept'})")
    print(f"         predicted: {[(c['word'], c['confidence']) for c in msg['candidates']]}")
    return ok


async def run_acoustic(target: Target) -> bool:
    """The recorded "um" clip streamed to /ws/audio: the server's own detector
    must fire. Local servers with the acoustic extra only."""
    clip = ROOT / "web" / "public" / "replay" / "holiday.flac"
    pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(clip), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    manifest = json.loads((clip.parent / "clips.json").read_text())
    words = next(c for c in manifest["clips"] if c["id"] == "holiday")["words"]
    token = target.token()
    async with websockets.connect(f"{target.ws_base}/ws?token={token}", origin=target.origin) as ui, \
            websockets.connect(f"{target.ws_base}/ws/audio?token={token}", origin=target.origin) as au:
        await ui.send(json.dumps({"type": "context",
                                  "lines": ["You said you are going to Japan next month. Where exactly?"]}))
        sent = 0
        for i in range(0, len(pcm), 3200):
            await au.send(pcm[i:i + 3200])
            pos_ms = (i + 3200) // 32
            while sent < len(words) and words[sent]["end_ms"] <= pos_ms:
                w = words[sent]
                await ui.send(json.dumps({"type": "word", "text": w["text"],
                                          "start_ms": w["start_ms"], "end_ms": w["end_ms"]}))
                sent += 1
            await asyncio.sleep(0.1)
        try:
            msg = await recv_prediction(ui, timeout=8)
        except asyncio.TimeoutError:
            msg = None
    ok = bool(msg) and msg["trigger"] in ("filler_acoustic", "prolongation")
    print(f"  [{'PASS' if ok else 'FAIL'}] server-side acoustic channel "
          f"(trigger={msg['trigger'] if msg else 'none'})")
    if msg:
        print(f"         predicted: {[(c['word'], c['confidence']) for c in msg['candidates']]}")
    return ok


def start_local(port: int) -> subprocess.Popen:
    env = {**os.environ, "ECHO_ENV": "development", "PREFETCH_MODE": "pause"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.app:create_app", "--factory",
         "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(80):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    proc.terminate()
    raise SystemExit("local server never became ready")


async def run(target: Target, local: bool) -> list[bool]:
    status = httpx.get(f"{target.base}/api/status", timeout=10).json()
    print(f"/api/status: provider={status['provider']} model={status['model']} live={status['live']}")
    assert status["live"], "live sessions are not available"
    results = []
    print("\nLive cases:")
    for case in CASES:
        results.append(await run_case(target, case))
    print("\nPrefetch:")
    ok = await run_prefetch(target)
    if not ok:
        print("  (retrying once: one slow model round can miss the window)")
        ok = await run_prefetch(target)
    results.append(ok)
    print("\nOn request and feedback:")
    results.append(await run_help_and_feedback(target))
    if local and "server" in status.get("acoustic", ""):
        print("\nAcoustic:")
        results.append(await run_acoustic(target))
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--url", help="a running Echo (default: start one locally)")
    ap.add_argument("--port", type=int, default=4535)
    args = ap.parse_args()
    proc = None
    if args.url:
        target = Target(args.url)
    else:
        proc = start_local(args.port)
        target = Target(f"http://127.0.0.1:{args.port}")
    try:
        results = asyncio.run(run(target, local=proc is not None))
    finally:
        if proc:
            proc.terminate()
    print(f"\n{sum(results)}/{len(results)} live e2e cases passed.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
