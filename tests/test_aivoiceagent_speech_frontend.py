"""Exercise S2S's new first-TTS latency gate without a real model or private package."""
from types import SimpleNamespace
from unittest.mock import MagicMock

from openai.types.realtime import RealtimeSessionCreateRequest

from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.LLM.lm_output_processor import LMOutputProcessor
from speech_to_speech.pipeline.events import AssistantOutputEvent
from speech_to_speech.pipeline.messages import EndOfResponse, LLMResponseChunk, TTSInput


def test_frontend_buffer_counts_first_tts_only_when_text_is_released():
    processor = LMOutputProcessor.__new__(LMOutputProcessor)
    processor.setup()
    binding = object()
    config = RuntimeConfig(session=RealtimeSessionCreateRequest(type="realtime"))
    config.aivoiceagent_speech_frontend = binding
    tracker = MagicMock()
    processor.turn_latency_store = SimpleNamespace(get_response=lambda _key: tracker)
    buffer = MagicMock()
    buffer.accepts.return_value = True
    buffer.feed.return_value = ()
    processor._aivoiceagent_speech_buffer = buffer

    outputs = list(processor.process(
        LLMResponseChunk(text="请拨打12345热线", runtime_config=config, response_key="r1")
    ))
    assert any(isinstance(item, AssistantOutputEvent) and item.text == "请拨打12345热线" for item in outputs)
    assert not any(isinstance(item, TTSInput) for item in outputs)
    tracker.record_llm_first_tts.assert_not_called()
    assert not processor._forwarded_audio_tts

    original = buffer.feed.call_args.args[0]
    buffer.finish.return_value = (original.model_copy(update={"text": "请拨打一二三四五热线"}),)
    final = list(processor.process(EndOfResponse(response_key="r1")))
    assert [item.text for item in final if isinstance(item, TTSInput)] == ["请拨打一二三四五热线"]
    tracker.record_llm_first_tts.assert_called_once()
    assert original.text == "请拨打12345热线"


def test_frontend_binding_is_not_serialized_with_runtime_config():
    config = RuntimeConfig(session=RealtimeSessionCreateRequest(type="realtime"))
    config.aivoiceagent_token = "synthetic-token"
    config.aivoiceagent_speech_frontend = object()
    dumped = config.model_dump()
    assert "aivoiceagent_token" not in dumped
    assert "aivoiceagent_speech_frontend" not in dumped
