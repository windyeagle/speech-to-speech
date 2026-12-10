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
