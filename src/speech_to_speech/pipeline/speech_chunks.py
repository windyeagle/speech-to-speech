"""The same no-wait synthesis text assembly for live Qwen and offline audition.

Live chooses only items already queued for the same response/language. Offline
replay models first segment immediate, later segments already ready. Queue
arrival timing is intentionally not claimed to be identical to a real call.
"""
from __future__ import annotations
from collections.abc import Iterable


class SpeechChunkAccumulator:
    def __init__(self, text: str, *, verbatim: bool, limit: int | None):
        self.verbatim = verbatim
        self.limit = limit
        self.separator = "" if verbatim else " "
        first = text if verbatim else text.strip()
        self.parts = [first] if first else []
        self.length = len(first)

    def append_ready(self, text: str) -> bool:
        candidate = text if self.verbatim else text.strip()
        if not candidate:
            return True
        added = len(candidate) + (len(self.separator) if self.parts else 0)
        if self.limit is not None and self.length + added > self.limit:
            return False
        self.parts.append(candidate)
        self.length += added
        return True

    @property
    def text(self) -> str:
        return self.separator.join(self.parts).strip()


def simulate_ready_segments(segments: Iterable[str], limit: int, *, first_immediate: bool) -> tuple[str, ...]:
    """No timer/model dependency. Never split a protected input to meet a soft cap."""
    result: list[str] = []
    pending: SpeechChunkAccumulator | None = None
    for segment in segments:
        if pending is None:
            pending = SpeechChunkAccumulator(segment, verbatim=True, limit=limit)
        elif not pending.append_ready(segment):
            if pending.text:
                result.append(pending.text)
            pending = SpeechChunkAccumulator(segment, verbatim=True, limit=limit)
        if first_immediate and not result and pending.text:
            result.append(pending.text)
            pending = None
    if pending is not None and pending.text:
        result.append(pending.text)
    return tuple(result)
