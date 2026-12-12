from fastapi import FastAPI
import httpx
import pytest

from speech_to_speech.api.openai_realtime.speech_preview import mount_speech_preview


@pytest.mark.asyncio
async def test_preview_requires_private_token_and_loopback(monkeypatch):
    app = FastAPI()
    mount_speech_preview(app)
    path = "/v1/internal/speech-frontend/preview"
    monkeypatch.delenv("AIVOICEAGENT_SPEECH_PREVIEW_TOKEN", raising=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 1234)), base_url="http://test") as client:
        assert (await client.post(path, json={})).status_code == 503
        monkeypatch.setenv("AIVOICEAGENT_SPEECH_PREVIEW_TOKEN", "a" * 43)
        assert (await client.post(path, json={})).status_code == 401
        headers = {"Authorization": "Bearer " + "a" * 43}
        assert (await client.post(path, json={}, headers=headers)).status_code == 400
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("192.0.2.1", 1234)), base_url="http://test") as client:
        assert (await client.post(path, json={}, headers=headers)).status_code == 401

@pytest.mark.asyncio
@pytest.mark.parametrize("processing_mode,expected", [("stream", ("甲。", "乙。")), ("batch", ("甲。乙。",))])
async def test_audition_uses_requested_processing_mode(monkeypatch, processing_mode, expected):
    import sys
    from types import SimpleNamespace, ModuleType
    # Fake only the model and installed frontend. Exercise real HTTP endpoint
    # and the shared ready-queue planner.
    monkeypatch.setenv("AIVOICEAGENT_SPEECH_PREVIEW_TOKEN", "a" * 43)
    package = ModuleType("aivoiceagent_speech_frontend")
    package.__path__ = []
    preview_module = ModuleType("aivoiceagent_speech_frontend.preview")
    config_module = ModuleType("aivoiceagent_speech_frontend.config")
    def preview(snapshot, text, mode, **kwargs):
        assert mode == processing_mode
        pieces = ["甲。", "乙。"] if mode == "stream" else ["甲。乙。"]
        return {"speech_text": text, "segments": [{"speech_text": piece} for piece in pieces]}
    preview_module.preview = preview
    config_module.Snapshot = SimpleNamespace(parse=lambda source: SimpleNamespace(enabled=True, prosody=None))
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, preview_module.__name__, preview_module)
    monkeypatch.setitem(sys.modules, config_module.__name__, config_module)
    class Audition:
        enabled = True
        capabilities = {"provider": "QWEN3_TTS"}
        async def run(self, segments, voice, prosody):
            assert segments == expected
            return b"fake-wav", {}
    app = FastAPI()
    mount_speech_preview(app, audition=Audition())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("127.0.0.1",1234)), base_url="http://test") as client:
        response = await client.post("/v1/internal/speech-frontend/preview", headers={"Authorization": "Bearer " + "a" * 43},
            json={"snapshot": {"enabled": True}, "text": "甲。乙。", "mode": "audition-processed", "voice": "Vivian", "processing_mode": processing_mode})
        assert response.status_code == 200, response.text
        assert response.json()["tts_segments"] == list(expected)
        assert response.json()["processing_mode"] == processing_mode
