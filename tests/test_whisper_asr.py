"""Unit tests for WhisperTranscriber short-form and long-form (> 30s) handling."""

from __future__ import annotations

import numpy as np

from talknet2.whisper_asr import WhisperTranscriber


class _StubPipe:
    def __init__(self, response: dict):
        self.response = response
        self.calls: list[dict] = []

    def __call__(self, inputs, return_timestamps=False, generate_kwargs=None):
        self.calls.append(
            {
                "inputs": inputs,
                "return_timestamps": return_timestamps,
                "generate_kwargs": generate_kwargs,
            }
        )
        return self.response


def _make_transcriber(response: dict) -> tuple[WhisperTranscriber, _StubPipe]:
    tr = WhisperTranscriber(device="cpu", model_id="stub/whisper")
    stub = _StubPipe(response)
    tr._pipe = stub
    tr._loaded_model_id = "stub/whisper"
    return tr, stub


def test_short_clip_keeps_timestamps_false():
    tr, stub = _make_transcriber({"text": " Hello world. "})
    audio = np.zeros(5 * 16000, dtype=np.float32)

    res = tr.transcribe(audio, 16000, language="en", return_timestamps=False)

    assert len(stub.calls) == 1
    assert stub.calls[0]["return_timestamps"] is False
    assert res.raw_text == "Hello world."
    assert res.normalized_text
    assert res.chunks == []


def test_long_clip_enables_timestamps_for_whisper():
    tr, stub = _make_transcriber(
        {
            "text": "This is a long recording over thirty seconds.",
            "chunks": [{"timestamp": (0.0, 20.0), "text": "This is a long recording"}],
        }
    )
    audio = np.zeros(45 * 16000, dtype=np.float32)

    res = tr.transcribe(audio, 16000, language="en", return_timestamps=False)

    assert len(stub.calls) == 1
    assert stub.calls[0]["return_timestamps"] is True
    assert res.raw_text == "This is a long recording over thirty seconds."
    assert res.normalized_text
    assert res.chunks == []


def test_long_48k_clip_resamples_and_enables_timestamps():
    tr, stub = _make_transcriber({"text": "Long 48k audio clip."})
    audio_48k = np.zeros(35 * 48000, dtype=np.float32)

    res = tr.transcribe(audio_48k, 48000, language="en", return_timestamps=False)

    assert len(stub.calls) == 1
    assert stub.calls[0]["return_timestamps"] is True
    assert stub.calls[0]["inputs"]["sampling_rate"] == 16000
    assert abs(len(stub.calls[0]["inputs"]["array"]) - 35 * 16000) <= 64
    assert res.raw_text == "Long 48k audio clip."


def test_chunk_text_fallback_when_top_level_text_empty():
    tr, stub = _make_transcriber(
        {
            "text": "",
            "chunks": [
                {"timestamp": (0.0, 15.0), "text": "First half."},
                {"timestamp": (15.0, 32.0), "text": " Second half. "},
            ],
        }
    )
    audio = np.zeros(32 * 16000, dtype=np.float32)

    res = tr.transcribe(audio, 16000, language="en", return_timestamps=False)

    assert stub.calls[0]["return_timestamps"] is True
    assert res.raw_text == "First half. Second half."
    assert res.chunks == []
