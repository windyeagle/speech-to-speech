"""Exclusive idle-model lease for short, opt-in management auditions."""
from __future__ import annotations

import asyncio
import os
from threading import Event
from time import monotonic
from typing import Any


class AuditionBusy(RuntimeError):
    pass


class SpeechAudition:
    def __init__(self, pool):
        self.pool = pool
        self._unit = None
        self._active: asyncio.Task | None = None
        self._cancel = Event()
        handlers = []
        for unit in pool:
            matches = [h for h in unit.handlers if callable(getattr(h, "speech_capabilities", None))]
            if len(matches) != 1:
                self.capabilities = None
                self._handlers = []
                return
            handlers.append(matches[0])
        self._handlers = handlers
        try:
            caps = [h.speech_capabilities() for h in handlers]
        except Exception:
            # Unknown/uninitialized Handler: do not infer a capability or
            # prevent the rest of the realtime service from starting.
            caps = []
        self.capabilities = caps[0] if caps and all(c == caps[0] for c in caps) else None

    @property
    def active(self):
        return self._active is not None and not self._active.done()

    def reserved(self, unit):
        return self.active and self._unit is unit

    def cancel_for_live(self):
        if self.active:
            self._cancel.set()

    async def wait_for_release(self, timeout: float):
        if self.active:
            try:
                await asyncio.wait_for(asyncio.shield(self._active), timeout)
            except Exception:
                pass

    @property
    def enabled(self):
        return bool(self.capabilities and self.capabilities.get("audition") and
                    os.environ.get("AIVOICEAGENT_SPEECH_AUDITION_ENABLED") == "1")

    async def run(self, text: str | tuple[str, ...], voice: str, prosody):
        # No awaits between check and lease acquisition. Same event loop as
        # websocket/SDP admission. Never use a busy/draining/quarantined unit.
        if not self.enabled:
            raise ValueError("SPEECH_AUDITION_UNAVAILABLE")
        if self.active or any(u.session is not None for u in self.pool):
            raise AuditionBusy("SPEECH_AUDITION_BUSY")
        self._unit = self.pool[0]
        handler = self._handlers[0]
        self._cancel = Event()
        cancellation = self._cancel
        deadline = monotonic() + 45
        def cancelled():
            return cancellation.is_set() or monotonic() >= deadline
        def work():
            return handler.speech_audition(text, voice, prosody, cancelled)
        task = asyncio.create_task(asyncio.to_thread(work))
        self._active = task
        def observe(task):
            if not task.cancelled():
                task.exception()
        task.add_done_callback(observe)
        try:
            return await asyncio.wait_for(asyncio.shield(task), 45)
        except (TimeoutError, asyncio.CancelledError):
            cancellation.set()
            raise
        finally:
            # Shielded worker retains its lease even after client disconnect.
            # Only a completed worker makes reserved() false.
            if self._active is task and task.done():
                self._unit = None
