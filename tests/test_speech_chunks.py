from speech_to_speech.pipeline.speech_chunks import SpeechChunkAccumulator, simulate_ready_segments


def test_ready_queue_preserves_inner_spaces_and_rejects_over_cap():
    acc = SpeechChunkAccumulator("Hello", verbatim=True, limit=12)
    assert acc.append_ready(" ")
    assert acc.append_ready("World")
    assert not acc.append_ready("another")
    assert acc.text == "Hello World"


def test_stream_simulation_has_immediate_first_segment_and_no_blank_synthesis():
    assert simulate_ready_segments(["请联系。", "\n", "办理业务。", " ", "继续。"], 120,
                                  first_immediate=True) == ("请联系。", "办理业务。 继续。")
    assert simulate_ready_segments(["\n", "  "], 120, first_immediate=True) == ()


def test_oversized_protected_segment_stays_whole():
    assert simulate_ready_segments(["甲" * 30, "乙" * 150, "丙" * 20], 120,
                                   first_immediate=True) == ("甲" * 30, "乙" * 150, "丙" * 20)
