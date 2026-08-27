"""Tests for the OpenRouter Fish TTS adapter."""

from __future__ import annotations

import asyncio

import pytest

from callmind.tts.openrouter import OpenRouterFishTTS


class _StubStream:
    def __init__(self, status_code: int = 200, ctype: str = "audio/pcm;rate=44100;channels=1", chunks=None):
        self.status_code = status_code
        self.headers = {"content-type": ctype}
        self._chunks = chunks or []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def aread(self) -> bytes:
        return b"boom"

    async def aiter_bytes(self):
        for c in self._chunks:
            yield c


class _StubClient:
    def __init__(self, stream: _StubStream):
        self.stream_resp = stream
        self.last_request = None

    def stream(self, method, url, **kw):
        self.last_request = {"method": method, "url": url, **kw}
        return self.stream_resp

    async def aclose(self):
        pass


def test_streams_pcm_chunks_and_parses_rate():
    stub = _StubClient(
        _StubStream(chunks=[b"\x01\x02", b"\x03\x04", b"\x05\x06"])
    )
    tts = OpenRouterFishTTS(api_key="k", base_url="http://x")
    tts._client = stub  # type: ignore[assignment]

    async def collect():
        return [c async for c in tts.synthesize_stream("hello")]

    chunks = asyncio.run(collect())
    assert chunks == [b"\x01\x02", b"\x03\x04", b"\x05\x06"]
    assert tts.sample_rate == 44100
    # Correct endpoint + payload shape for OpenRouter's audio/speech API.
    req = stub.last_request
    assert req["method"] == "POST"
    assert req["url"] == "/audio/speech"
    assert req["json"]["model"] == "fish-audio/s2.1-pro-free:free"
    assert req["json"]["response_format"] == "pcm"
    assert req["json"]["input"] == "hello"


def test_empty_text_yields_nothing():
    tts = OpenRouterFishTTS(api_key="k")
    stub = _StubClient(_StubStream())
    tts._client = stub  # type: ignore[assignment]

    async def collect():
        return [c async for c in tts.synthesize_stream("   ")]

    assert asyncio.run(collect()) == []
    assert stub.last_request is None


def test_http_error_raises():
    tts = OpenRouterFishTTS(api_key="k")
    tts._client = _StubClient(_StubStream(status_code=402))  # type: ignore[assignment]

    async def run():
        async for _ in tts.synthesize_stream("hello"):
            pass

    with pytest.raises(RuntimeError, match="OpenRouter TTS HTTP 402"):
        asyncio.run(run())


def test_rate_header_update_propagates_to_session_resample():
    """If the backend ever changes its declared rate, sample_rate must
    reflect it so CallSession resamples from the real rate, not a guess."""
    tts = OpenRouterFishTTS(api_key="k")
    tts._client = _StubClient(  # type: ignore[assignment]
        _StubStream(ctype="audio/pcm;rate=24000;channels=1", chunks=[b"ab"])
    )

    async def run():
        async for _ in tts.synthesize_stream("x"):
            pass

    asyncio.run(run())
    assert tts.sample_rate == 24000