"""Admission and cancellation contract without loading a real TTS model."""
import asyncio
from types import SimpleNamespace
from threading import Event

import pytest

from speech_to_speech.api.openai_realtime.speech_audition import AuditionBusy, SpeechAudition


class FakeHandler:
    def __init__(self):
        self.started = Event()
        self.release = Event()

    def speech_capabilities(self):
        return {"provider": "QWEN3_TTS", "audition": True}

    def speech_audition(self, text, voice, prosody, cancelled):
        self.started.set()
        if not self.release.wait(5):
            raise AssertionError("test did not release fake generator")
        if cancelled():
            raise InterruptedError("cancelled")
        return b"audio", {"speaker": voice}


@pytest.mark.asyncio
async def test_live_cancels_but_does_not_reuse_reserved_handler(monkeypatch):
    monkeypatch.setenv("AIVOICEAGENT_SPEECH_AUDITION_ENABLED", "1")
    handler = FakeHandler()
    unit = SimpleNamespace(handlers=[handler], session=None)
    audition = SpeechAudition([unit])
    task = asyncio.create_task(audition.run("test", "Vivian", None))
    try:
        assert await asyncio.to_thread(handler.started.wait, 2)
        assert audition.reserved(unit)
        with pytest.raises(AuditionBusy):
            await audition.run("test", "Vivian", None)
        audition.cancel_for_live()
        await audition.wait_for_release(0.01)
        assert audition.reserved(unit)
        handler.release.set()
        with pytest.raises(InterruptedError):
            await task
        assert not audition.reserved(unit)
    finally:
        handler.release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_busy_live_and_disabled_audition(monkeypatch):
    handler = FakeHandler()
    unit = SimpleNamespace(handlers=[handler], session=object())
    audition = SpeechAudition([unit])
    monkeypatch.delenv("AIVOICEAGENT_SPEECH_AUDITION_ENABLED", raising=False)
    with pytest.raises(ValueError):
        await audition.run("test", "Vivian", None)
    monkeypatch.setenv("AIVOICEAGENT_SPEECH_AUDITION_ENABLED", "1")
    with pytest.raises(AuditionBusy):
        await audition.run("test", "Vivian", None)
    assert not handler.started.is_set()
