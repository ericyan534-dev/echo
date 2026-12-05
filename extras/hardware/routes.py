"""Operator routes for the HackMIT hardware set-up (DJI Mic 2S on the speaker).

Mounted only when ECHO_HARDWARE=on. The public app never uses them: it
captures from whatever microphone the visitor's browser offers.

  GET  /api/audio/sources  the known capture profiles and their constraints
  POST /api/audio/source   the operator's page reports which device it chose
  GET  /api/audio/source   what was last reported
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from .audio_sources import AudioSource, profiles_payload

router = APIRouter()
_last_source: dict[str, AudioSource] = {}


@router.get("/api/audio/sources")
async def audio_sources() -> dict:
    return profiles_payload()


@router.post("/api/audio/source")
async def report_audio_source(body: dict) -> dict:
    try:
        source = AudioSource.from_report(body if isinstance(body, dict) else {})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _last_source["current"] = source
    return source.to_dict()


@router.get("/api/audio/source")
async def current_audio_source() -> dict | None:
    source = _last_source.get("current")
    return source.to_dict() if source else None
