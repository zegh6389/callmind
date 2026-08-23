"""LLM provider streaming transport-error regression (CR#15).

A network blip mid-stream must surface as ProviderError so the session
layer's apology path fires. Without this, the caller hears nothing while
the gateway logs a generic 'response generation failed'.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Self

import httpx
import pytest

from callmind.config import Settings
from callmind.llm.minimax import MinimaxChat, ProviderError


@pytest.fixture
def settings(tmp_path):
    return Settings(
        memory_db_path=str(tmp_path / "callmind.db"),
        kb_dir=str(tmp_path / "kb"),
        vad_min_speech_ms=0,
        vad_preroll_frames=3,
        vad_end_frames=2,
        vad_start_frames=1,
        utterance_grace_ms=0,  # tests drive turns synchronously
        echo_gate_ms=0,  # tests exercise audio paths directly
        greeting="",
    )


class _BoomStream:
    """Fake httpx response that raises RequestError partway through."""

    def __init__(self) -> None:
        self.status_code = 200
        self._yielded = False

    async def aread(self) -> bytes:
        return b""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc) -> None:
        return None

    async def aiter_lines(self) -> AsyncIterator[str]:
        yield "data: hello"
        # Real-world: connection drops after first chunk.
        raise httpx.RemoteProtocolError("server closed connection")


class _BoomClient:
    def __init__(self, *a, **kw) -> None:
        pass

    def stream(self, method, url, **kw):
        return _BoomStream()

    async def aclose(self) -> None:
        pass


def test_stream_chat_translates_transport_error_to_provider_error(monkeypatch):
    """Mid-stream httpx.RequestError must be wrapped as ProviderError."""
    import callmind.llm.minimax as mod

    orig = mod.httpx.AsyncClient
    mod.httpx.AsyncClient = _BoomClient  # type: ignore[assignment]
    try:
        chat = MinimaxChat(api_key="x", base_url="http://x", endpoint="/chat")
        async def collect():
            out: list[str] = []
            async for d in chat.stream_chat([{"role": "user", "content": "hi"}]):
                out.append(d)
            return out

        with pytest.raises(ProviderError, match="transport error"):
            asyncio.run(collect())
    finally:
        mod.httpx.AsyncClient = orig  # type: ignore[assignment]


def test_session_catches_transport_provider_error_with_apology(settings):
    """End-to-end: a transport-error LLM still produces an apology to caller."""
    import json

    import numpy as np

    from callmind.gateway.session import CallSession

    class TransportBoomLLM:
        async def stream_chat(self, messages, temperature=None, max_tokens=None):
            raise ProviderError("MiniMax LLM transport error: connection reset")
            yield  # makes it a generator

    class _StubTTS:
        def __init__(self):
            self.spoken: list[str] = []

        async def synthesize_stream(self, text):
            self.spoken.append(text)
            yield np.zeros(160, dtype=np.int16).tobytes()

    class _StubSTT:
        def __init__(self, text):
            self.text = text

        async def transcribe(self, pcm16k):
            return self.text

    class _StubEmbeddings:
        async def embed(self, texts):
            return [[0.1] * 4 for _ in texts]

        async def close(self):
            pass

    class _StubAdapter:
        name = "stub"

        def start_message(self):
            return {"event": "start", "test": True}

        def parse(self, message):
            if isinstance(message, bytes):
                message = message.decode()
            d = json.loads(message)
            if d.get("event") == "start":
                from callmind.telephony.base import CallStart

                return CallStart(call_id="c1", stream_id="x", raw=d)
            return None

        def media_message(self, mulaw, seq):
            return {"event": "media", "seq": seq}

        def clear_message(self):
            return {"event": "clear"}

    class _FakeWS:
        def __init__(self):
            self.to_send = [
                {"event": "start", "start": {"call_control_id": "c1", "from": "+155****1111", "to": "+155****0000"}},
            ]

        async def receive(self):
            if self.to_send:
                await asyncio.sleep(0)
                return {"type": "websocket.receive", "text": json.dumps(self.to_send.pop(0))}
            return {"type": "websocket.disconnect"}

        async def send_json(self, obj):
            pass

        async def close(self, code=1000):
            pass

    def _push_audio(session):
        import audioop

        pcm = np.full(160, 8000, dtype=np.int16).tobytes()
        session._on_audio(audioop.lin2ulaw(pcm, 2))

    def _push_silence(session, n=10):
        import audioop

        pcm = np.zeros(160, dtype=np.int16).tobytes()
        mulaw = audioop.lin2ulaw(pcm, 2)
        for _ in range(n):
            session._on_audio(mulaw)

    tts = _StubTTS()
    ws = _FakeWS()
    session = CallSession(
        ws=ws, adapter=_StubAdapter(), settings=settings,
        stt=_StubSTT("hi there"), llm=TransportBoomLLM(), tts=tts,
        embeddings=_StubEmbeddings(),
    )

    async def run():
        await session._receive_loop()
        session._vad.reset()
        _push_audio(session)
        _push_silence(session)
        if session._response_task:
            try:
                await asyncio.wait_for(session._response_task, timeout=2.0)
            except TimeoutError:
                pass

    asyncio.run(run())
    spoken = " ".join(tts.spoken).lower()
    assert "sorry" in spoken or "trouble" in spoken
