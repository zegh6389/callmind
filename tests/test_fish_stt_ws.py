"""Tests for Fish Audio adapters (STT HTTP + live WS TTS)."""

from __future__ import annotations

import asyncio

import numpy as np
import ormsgpack
import pytest

from callmind.stt.fish import STT_RATE, FishAudioSTT, _pcm16k_to_wav
from callmind.tts.fish_ws import FishLiveTTS, SentenceBuffer

# ---------- Sentence buffering (best-practice flush points) ----------


def test_sentence_buffer_force_flush_bounds_latency():
    """Unpunctuated wall of text must flush at the cap, not starve TTS."""
    buf = SentenceBuffer(max_pending_chars=100)
    emitted = []
    for _ in range(30):
        emitted += buf.add("word")
    assert any(emitted), "cap valve never fired"
    assert max(len(x) for x in emitted) <= 104, "buffer exceeded cap by more than one delta"
    # Everything eventually accounted for (whitespace-free -> no strip loss).
    assert sum(len(x) for x in emitted) + len(buf.flush()) == 30 * len("word")


def test_start_request_carries_voice_controls_and_prosody():
    tts = FishLiveTTS(
        api_key="fa-k", temperature=0.4, top_p=0.5, speed=1.25
    )
    req = tts._start_request()["request"]
    assert req["temperature"] == 0.4
    assert req["top_p"] == 0.5
    assert req["prosody"] == {"speed": 1.25}
    # Defaults: no prosody key at all.
    plain = FishLiveTTS(api_key="fa-k")._start_request()["request"]
    assert "prosody" not in plain


def test_dial_retries_once_on_handshake_failure():
    """Docs: handle disconnections gracefully / retry logic. A refused
    handshake retries once before the turn fails."""
    attempts = []

    class _Boom:
        def __init__(self, tag):
            self.tag = tag

        async def __aenter__(self):
            attempts.append(self.tag)
            if self.tag == "first":
                raise ConnectionRefusedError("refused")
            return self

        async def __aexit__(self, *exc):
            return None

        def __aiter__(self):
            return self._agen()

        async def _agen(self):
            yield ormsgpack.packb({"event": "finish", "reason": "stop"})

        async def send(self, raw):
            pass

    seq = iter(["first", "second"])

    def connect_factory(url, headers):
        return _Boom(next(seq))

    tts = FishLiveTTS(api_key="fa-k")
    tts._connect_factory = connect_factory

    async def run():
        async for _ in tts.synthesize_stream("hello retry."):
            pass

    asyncio.run(run())
    assert attempts == ["first", "second"], f"expected retry, got {attempts}"


def test_sentence_buffer_emits_on_punctuation():
    buf = SentenceBuffer()
    assert buf.add("Hello there. ") == ["Hello there. "]
    # Fragment without a terminator stays buffered.
    assert buf.add("How are") == []
    assert buf.add(" you? Then") == ["How are you? "]  # remainder kept
    assert buf.flush() == "Then"


def test_incremental_streaming_frames_sentences_in_order():
    """Deltas -> sentence TextEvents, final flush+stop; audio passes through.

    The gated fake withholds 'finish' until the client has sent everything,
    mirroring a real server (which cannot emit audio for text it never got).
    """
    class _GatedFake(_FakeWS):
        async def _agen(self):
            for i, f in enumerate(self._frames):
                last = i == len(self._frames) - 1
                while last and len(self.sent) < 5:  # start+2 text+flush+stop
                    await asyncio.sleep(0)
                yield f

    fake = _GatedFake([
        ormsgpack.packb({"event": "audio", "audio": b"a1"}),
        ormsgpack.packb({"event": "finish", "reason": "stop"}),
    ])

    async def deltas():
        yield "First sent"
        yield "ence. Second"
        yield " sentence."

    tts = FishLiveTTS(api_key="fa-k", model="s2.1-pro-free")
    tts._connect_factory = lambda url, headers: fake

    async def collect():
        return [c async for c in tts.synthesize_incremental(deltas())]

    chunks = asyncio.run(collect())
    assert chunks == [b"a1"]
    texts = [m["text"] for m in fake.sent if m["event"] == "text"]
    assert texts == ["First sentence. ", "Second sentence."]
    events = [m["event"] for m in fake.sent]
    assert events[:2] == ["start", "text"]
    assert events[-2:] == ["flush", "stop"]


# ---------- STT ----------


class _StubASRClient:
    def __init__(self, resp):
        self.resp = resp
        self.last = None

    async def post(self, url, files=None, data=None):
        self.last = {"url": url, "files": files, "data": data}
        return self.resp

    async def aclose(self):
        pass


def _mk_resp(status=200, body=None):
    body = body if body is not None else {
        "text": "hello there", "duration": 1.0,
        "segments": [{"text": "hello there", "start": 0.0, "end": 1.0}],
        "language_code": "en",
    }
    return type("R", (), {
        "status_code": status,
        "content": b"x",
        "json": lambda self: body,
    })()


def test_asr_roundtrip_wav_and_text():
    stt = FishAudioSTT(api_key="fa-k")
    stub = _StubASRClient(_mk_resp())
    stt._client = stub  # type: ignore[assignment]
    pcm = np.zeros(STT_RATE, dtype=np.int16)
    text = asyncio.run(stt.transcribe(pcm))
    assert text == "hello there"
    wav_bytes = stub.last["files"]["audio"][1]
    assert wav_bytes[:4] == b"RIFF"
    assert stub.last["url"] == "/v1/asr"
    assert stub.last["data"]["ignore_timestamps"] == "true"


def test_asr_error_returns_empty_string_not_raise():
    """A failed remote ASR must look like silence (empty transcript),
    exactly like WhisperSTT failure handling in CallSession."""
    stt = FishAudioSTT(api_key="fa-k")
    stt._client = _StubASRClient(_mk_resp(status=402))  # type: ignore[assignment]
    text = asyncio.run(stt.transcribe(np.zeros(1600, dtype=np.int16)))
    assert text == ""


def test_pcm16k_wav_header_matches_16k_mono():
    import io
    import wave

    data = _pcm16k_to_wav(np.array([100, -100, 300], dtype=np.int16))
    with wave.open(io.BytesIO(data)) as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2


# ---------- Live WS TTS framing ----------


class _FakeWS:
    """Fake websockets connection replaying canned msgpack frames."""

    def __init__(self, frames, sent=None):
        self._frames = frames
        self.sent = sent if sent is not None else []

    async def send(self, raw):
        self.sent.append(ormsgpack.unpackb(raw))

    def __aiter__(self):
        return self._agen()

    async def _agen(self):
        for f in self._frames:
            yield f

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None


def test_live_tts_protocol_framing():
    frames = [
        ormsgpack.packb({"event": "audio", "audio": b"aaa"}),
        ormsgpack.packb({"event": "audio", "audio": b"bbb"}),
        ormsgpack.packb({"event": "finish", "reason": "stop"}),
    ]
    fake = _FakeWS(frames)

    seen: dict = {}

    def _fake_connect(url, headers):
        seen["url"] = url
        seen["headers"] = headers
        return fake

    tts = FishLiveTTS(api_key="fa-k", model="s2.1-pro-free")
    tts._connect_factory = _fake_connect

    async def collect():
        return [c async for c in tts.synthesize_stream("hi")]

    chunks = asyncio.run(collect())
    assert chunks == [b"aaa", b"bbb"]
    assert seen["url"] == "wss://api.fish.audio/v1/tts/live"
    assert seen["headers"]["model"] == "s2.1-pro-free"
    assert seen["headers"]["Authorization"].startswith("Bearer ")
    # Protocol order: start -> text -> flush -> stop.
    events = [m["event"] for m in fake.sent]
    assert events == ["start", "text", "flush", "stop"]
    start = fake.sent[0]["request"]
    assert start["format"] == "pcm"
    assert start["latency"] == "balanced"
    assert fake.sent[1]["text"] == "hi"


def test_live_tts_error_finish_raises():
    frames = [ormsgpack.packb({"event": "finish", "reason": "error"})]
    fake = _FakeWS(frames)

    tts = FishLiveTTS(api_key="fa-k")
    tts._connect_factory = lambda url, headers: fake

    async def run():
        async for _ in tts.synthesize_stream("hi"):
            pass

    with pytest.raises(RuntimeError, match="error"):
        asyncio.run(run())