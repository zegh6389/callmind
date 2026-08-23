"""TTS provider tests (CR-3-3)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import httpx
import pytest

from callmind.tts.minimax import MinimaxTTS


def _sse_line(payload: dict) -> bytes:
    import json

    return ("data: " + json.dumps(payload) + "\n\n").encode()


def _fake_resp(frames: list[dict]) -> httpx.Response:
    """Construct a fake httpx.Response from a list of SSE frames."""
    import json

    req = httpx.Request("POST", "http://x/y")
    body = b"\n".join([("data: " + json.dumps(f) + "\n").encode() for f in frames]) + b"data: [DONE]\n\n"
    return httpx.Response(200, content=body, request=req)


class _StubStream:
    """Fake httpx response that yields canned SSE frames."""

    def __init__(self, frames: list[dict]):
        self.frames = frames
        self.status_code = 200

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def aiter_bytes(self, chunk_size=None):
        import json

        for f in self.frames:
            yield ("data: " + json.dumps(f) + "\n").encode()
        yield b"data: [DONE]\n\n"

    async def aiter_lines(self) -> AsyncIterator[str]:
        import json

        for f in self.frames:
            yield "data: " + json.dumps(f)
        yield "data: [DONE]"


class _StubClient:
    def __init__(self, *a, **kw):
        self._frames: list[dict] = []

    def set_frames(self, frames: list[dict]) -> None:
        self._frames = frames

    def stream(self, method, url, **kw):
        return _StubStream(self._frames)

    async def aclose(self) -> None:
        pass


@pytest.mark.parametrize("final_status", [2, "2", "finished", "done", "complete"])
def test_tts_breaks_on_status(monkeypatch, final_status):
    """CR-3-3: MiniMax t2a_v2 streams integer status 2 (and the string
    aliases finished/done/complete) when synthesis is complete. All
    accepted end-of-stream signals must break the loop.
    """
    client = _StubClient()
    tts = MinimaxTTS(api_key="x", base_url="http://x")
    tts._client = client  # type: ignore[assignment]

    frames = [
        {"data": {"audio": "deadbeef", "status": 1}},
        {"data": {"audio": "cafebabe", "status": final_status}},
        {"data": {"audio": "deadbeef", "status": 1}},  # must be skipped
    ]
    client.set_frames(frames)

    chunks: list[bytes] = []
    async def collect():
        async for c in tts.synthesize_stream("hello"):
            chunks.append(c)

    asyncio.run(collect())
    assert len(chunks) == 2, (
        f"status={final_status!r}: expected 2 chunks; got {len(chunks)}. "
        "CR-3-3 regression: integer 2 was not recognized as completed."
    )
    assert chunks[0].hex() == "deadbeef"
    assert chunks[1].hex() == "cafebabe"


def test_tts_drops_duplicate_final_chunk(monkeypatch):
    """Live-call bug: MiniMax t2a_v2's final status=2 chunk re-sends the
    ENTIRE audio, so every sentence played twice. Exact full repeats of
    already-streamed audio must be dropped."""
    client = _StubClient()
    tts = MinimaxTTS(api_key="x", base_url="http://x")
    tts._client = client  # type: ignore[assignment]

    frames = [
        {"data": {"audio": "aaaa", "status": 1}},
        {"data": {"audio": "bbbb", "status": 1}},
        # Final chunk repeats everything so far -> must be dropped.
        {"data": {"audio": "aaaabbbb", "status": 2}},
    ]
    client.set_frames(frames)

    chunks: list[bytes] = []

    async def collect():
        async for c in tts.synthesize_stream("hello"):
            chunks.append(c)

    asyncio.run(collect())
    assert [c.hex() for c in chunks] == ["aaaa", "bbbb"], (
        "duplicate final chunk was played: caller would hear every sentence twice"
    )


def test_tts_keeps_incremental_final_chunk(monkeypatch):
    """If the final chunk carries NEW audio (not a repeat), keep it."""
    client = _StubClient()
    tts = MinimaxTTS(api_key="x", base_url="http://x")
    tts._client = client  # type: ignore[assignment]

    frames = [
        {"data": {"audio": "aaaa", "status": 1}},
        {"data": {"audio": "bbbb", "status": 2}},  # new audio, not a repeat
    ]
    client.set_frames(frames)

    chunks: list[bytes] = []

    async def collect():
        async for c in tts.synthesize_stream("hello"):
            chunks.append(c)

    asyncio.run(collect())
    assert [c.hex() for c in chunks] == ["aaaa", "bbbb"]