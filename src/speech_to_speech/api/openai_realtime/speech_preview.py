"""Private, bounded read-only preview; never allocate a Live or pipeline."""
from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import os
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

_MAX_BODY = 2 * 1024 * 1024


def mount_speech_preview(app: FastAPI) -> None:
    # One worker at a time, including after a caller disconnects. Shield the
    # background normalization so cancellation cannot release the permit early.
    active: asyncio.Task | None = None

    @app.post("/v1/internal/speech-frontend/preview")
    async def preview_endpoint(request: Request):
        nonlocal active

        def reply(status: int, code: str):
            return JSONResponse({"error": code}, status_code=status, headers={"Cache-Control": "no-store"})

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
            if not isinstance(body, dict) or set(body) != {"snapshot", "text", "mode"}:
                return reply(400, "SPEECH_PREVIEW_FIELDS")
        except (ValueError, UnicodeError, RecursionError):
            return reply(400, "SPEECH_PREVIEW_JSON")
        # Reading the body yielded to other requests; recheck before claiming.
        if active is not None and not active.done():
            return reply(429, "SPEECH_PREVIEW_BUSY")

        def run():
            from aivoiceagent_speech_frontend.preview import preview
            return preview(body["snapshot"], body["text"], body["mode"])

        def observe(task):
            if not task.cancelled():
                task.exception()

        active = asyncio.create_task(asyncio.to_thread(run))
        active.add_done_callback(observe)
        try:
            result = await asyncio.shield(active)
            return JSONResponse(result, headers={"Cache-Control": "no-store"})
        except ImportError:
            return reply(503, "SPEECH_PREVIEW_PLUGIN_MISSING")
        except (ValueError, TypeError, KeyError):
            return reply(400, "SPEECH_PREVIEW_INVALID")
        except Exception:
            return reply(503, "SPEECH_PREVIEW_FAILED")
