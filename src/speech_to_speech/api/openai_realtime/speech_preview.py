"""Private, bounded read-only preview; never allocate a Live or pipeline."""
from __future__ import annotations

import asyncio
import base64
import hmac
import ipaddress
import json
import os
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from speech_to_speech.pipeline.speech_chunks import simulate_ready_segments

_MAX_BODY = 2 * 1024 * 1024


def reply(status: int, code: str):
    return JSONResponse({"error": code}, status_code=status, headers={"Cache-Control": "no-store"})

def _authorize(request: Request):
    expected = os.environ.get("AIVOICEAGENT_SPEECH_PREVIEW_TOKEN", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}", expected):
        return reply(503, "SPEECH_PREVIEW_NOT_CONFIGURED")
    try:
        address = ipaddress.ip_address(request.client.host if request.client else "")
        loopback = address.is_loopback or bool(getattr(address, "ipv4_mapped", None) and address.ipv4_mapped.is_loopback)
    except ValueError:
        loopback = False
    authorization = request.headers.get("authorization", "")
    if not loopback or not hmac.compare_digest(authorization.encode("utf-8"), ("Bearer " + expected).encode("ascii")):
        return reply(401, "SPEECH_PREVIEW_UNAUTHORIZED")
    return None


def mount_speech_preview(app: FastAPI, *, audition=None) -> None:
    # One worker at a time, including after a caller disconnects. Shield the
    # background normalization so cancellation cannot release the permit early.
    active: asyncio.Task | None = None

    @app.get("/v1/internal/speech-frontend/capabilities")
    async def capabilities_endpoint(request: Request):
        rejection = _authorize(request)
        if rejection is not None:
            return rejection
        if audition is None or not audition.capabilities:
            return reply(503, "SPEECH_TTS_CAPABILITY_UNAVAILABLE")
        return JSONResponse({**audition.capabilities, "audition_enabled": audition.enabled},
                            headers={"Cache-Control": "no-store"})

    @app.post("/v1/internal/speech-frontend/preview")
    async def preview_endpoint(request: Request):
        nonlocal active

        rejection = _authorize(request)
        if rejection is not None:
            return rejection
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
            return reply(415, "SPEECH_PREVIEW_CONTENT_TYPE")
        if active is not None and not active.done():
            return reply(429, "SPEECH_PREVIEW_BUSY")
        try:
            raw = bytearray()
            async for chunk in request.stream():
                if len(raw) + len(chunk) > _MAX_BODY:
                    return reply(413, "SPEECH_PREVIEW_BODY_LIMIT")
                raw.extend(chunk)
            body = json.loads(raw)
            required = {"snapshot", "text", "mode"}
            allowed = required | {"simulate_enabled", "voice", "processing_mode"}
            if not isinstance(body, dict) or not required <= set(body) <= allowed:
                return reply(400, "SPEECH_PREVIEW_FIELDS")
        except (ValueError, UnicodeError, RecursionError):
            return reply(400, "SPEECH_PREVIEW_JSON")
        # Reading the body yielded to other requests; recheck before claiming.
        if active is not None and not active.done():
            return reply(429, "SPEECH_PREVIEW_BUSY")

        mode = body["mode"]
        simulate = body.get("simulate_enabled", False)
        voice = body.get("voice", "")
        if type(simulate) is not bool or not isinstance(voice, str) or len(voice) > 80:
            return reply(400, "SPEECH_PREVIEW_FIELDS")
        if mode not in ("batch", "stream", "audition-original", "audition-processed"):
            return reply(400, "SPEECH_PREVIEW_MODE")
        if audition is not None and not audition.capabilities:
            return reply(503, "SPEECH_TTS_CAPABILITY_UNAVAILABLE")
        provider = audition.capabilities["provider"] if audition is not None else None
        listening = mode.startswith("audition-")
        processing_mode = body.get("processing_mode", "stream" if listening else mode)
        if processing_mode not in ("batch", "stream") or not listening and processing_mode != mode:
            return reply(400, "SPEECH_PREVIEW_PROCESSING_MODE")
        if listening and (audition is None or not audition.enabled):
            return reply(503, "SPEECH_AUDITION_UNAVAILABLE")
        if listening and (not isinstance(body["text"], str) or not 1 <= len(body["text"]) <= 150 or not voice):
            return reply(400, "SPEECH_AUDITION_TEXT_OR_VOICE")

        async def run():
            from aivoiceagent_speech_frontend.preview import preview
            from aivoiceagent_speech_frontend.config import Snapshot
            source = body["snapshot"]
            original = mode == "audition-original"
            if original:
                # Bypass all TN/phoneme/text-rewrite rules for a true A/B baseline.
                source = {**source, "enabled": False}
            result = await asyncio.to_thread(preview, source, body["text"],
                                             processing_mode,
                                             provider=provider, simulate_enabled=simulate and not original)
            if original:
                result["enabled"] = body["snapshot"]["enabled"]
                result["normalization_bypassed"] = True
            if audition is not None:
                result["capabilities"] = {**audition.capabilities, "audition_enabled": audition.enabled}
            if listening:
                snapshot = Snapshot.parse(body["snapshot"])
                prosody = snapshot.prosody if snapshot.enabled or simulate else None
                # A/B uses the same normalizer/stream and queue assembly as live.
                # Simulated timing: first speakable chunk immediately, remainder ready.
                segments = simulate_ready_segments((item["speech_text"] for item in result["segments"]),
                                                   prosody.max_merge_chars if prosody else 120,
                                                   first_immediate=processing_mode == "stream")
                if not segments or sum(map(len, segments)) > 512:
                    raise ValueError("SPEECH_AUDITION_TEXT_LIMIT")
                wav, metadata = await audition.run(segments, voice, prosody)
                result.update(mode=mode, processing_mode=processing_mode, tts_segments=list(segments),
                              queue_simulation="first_immediate_then_ready" if processing_mode == "stream" else "batch",
                              audio_wav_base64=base64.b64encode(wav).decode("ascii"), audio_metadata=metadata)
            return result

        def observe(task):
            if not task.cancelled():
                task.exception()

        active = asyncio.create_task(run())
        active.add_done_callback(observe)
        try:
            result = await asyncio.shield(active)
            return JSONResponse(result, headers={"Cache-Control": "no-store"})
        except ImportError:
            return reply(503, "SPEECH_PREVIEW_PLUGIN_MISSING")
        except InterruptedError:
            return reply(409, "SPEECH_AUDITION_CANCELLED")
        except TimeoutError:
            return reply(503, "SPEECH_AUDITION_TIMEOUT")
        except (ValueError, TypeError, KeyError) as exc:
            if str(exc) == "SPEECH_SNAPSHOT_WIRE_LIMIT":
                return reply(413, "SPEECH_SNAPSHOT_WIRE_LIMIT")
            return reply(400, "SPEECH_PREVIEW_INVALID")
        except Exception as exc:
            from speech_to_speech.api.openai_realtime.speech_audition import AuditionBusy
            if isinstance(exc, AuditionBusy):
                return reply(429, "SPEECH_AUDITION_BUSY")
            return reply(503, "SPEECH_PREVIEW_FAILED")
