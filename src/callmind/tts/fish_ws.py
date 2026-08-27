from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from collections.abc import AsyncIterator, Iterable

import ormsgpack

log = logging.getLogger("callmind.tts")

LIVE_WS_URL = "wss://api.fish.audio/v1/tts/live"


def _ws_connect(url: str, headers: dict):
    """Indirection point so tests can substitute a fake connection."""
    from websockets.asyncio.client import connect

    return connect(url, additional_headers=headers, open_timeout=20.0)


_SENTENCE_RE = re.compile(r"[^.!?]*[.!?]+\s*")

# Latency valve: if the LLM rambles past this many chars without terminal
# punctuation, ship the buffer anyway so synthesis lag stays bounded.
MAX_PENDING_CHARS = 240


class SentenceBuffer:
    """Accumulates LLM deltas and emits complete sentences.

    Follows Fish Audio's best practices: send whole words with spaces,
    use punctuation as natural flush points instead of per-token flushes.
    A hard cap bounds worst-case latency when a reply lacks punctuation.
    """

    def __init__(self, max_pending_chars: int = MAX_PENDING_CHARS) -> None:
        self._buf = ""
        self._cap = max_pending_chars

    def add(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        pos = 0
        for m in _SENTENCE_RE.finditer(self._buf):
            out.append(m.group(0))
            pos = m.end()
        self._buf = self._buf[pos:]
        # Valve: unpunctuated wall -> force-flush so TTS never starves.
        if not out and len(self._buf) >= self._cap:
            out.append(self._buf)
            self._buf = ""
        return out

    def flush(self) -> str:
        rest = self._buf.strip()
        self._buf = ""
        return rest


class FishLiveTTS:
    """Real-time TTS over Fish Audio's live WebSocket endpoint.

    Implements the MessagePack framing from
    docs.fish.audio/api-reference/endpoint/websocket/tts-live:

        -> start  {request: {...same params as HTTP /v1/tts...}}
        -> text   {text: "chunk"}   (punctuation-delimited, per best practice)
        -> flush  {}
        -> stop   {}
        <- audio  {audio: <binary pcm/mp3>}
        <- finish {reason: stop|error}

    Yields raw PCM sample chunks as they arrive so CallSession can push them
    straight onto the telephony downlink without waiting for the full clip.
    Requires a Fish Audio key (FISH_API_KEY); enable with
    CALLMIND_TTS_PROVIDER=fish.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "s2.1-pro-free",
        sample_rate: int = 24000,
        latency: str = "balanced",  # low | balanced | normal
        reference_id: str = "",
        chunk_length: int = 300,
        temperature: float = 0.7,
        top_p: float = 0.7,
        speed: float = 1.0,
    ) -> None:
        self.model = model
        self.sample_rate = sample_rate
        self.latency = latency
        self.reference_id = reference_id
        self.chunk_length = chunk_length
        self.temperature = temperature
        self.top_p = top_p
        self.speed = speed
        self._auth = f"Bearer {api_key}"

    def _start_request(self) -> dict:
        request: dict = {
            "text": "",
            "format": "pcm",
            "sample_rate": self.sample_rate,
            "latency": self.latency,
            "chunk_length": self.chunk_length,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        if self.reference_id:
            request["reference_id"] = self.reference_id
        if self.speed != 1.0:
            request["prosody"] = {"speed": self.speed}
        return {"event": "start", "request": request}

    async def _dial(self, headers: dict):
        """Open the WS, retrying a refused/unreachable handshake once.

        Only connection-stage failures are retried: once audio has started,
        a redial would replay partial audio, which callers hear as stutter.
        Returns (context_manager, ws); caller must __aexit__ the cm.
        """
        factory = getattr(self, "_connect_factory", None) or _ws_connect
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                cm = factory(LIVE_WS_URL, headers)
                ws = await cm.__aenter__()
                return cm, ws
            # Handshake failures arrive as many types (OSError, InvalidStatus,
            # TimeoutError); all are safe to redial BEFORE any audio is sent.
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt == 0:
                    log.warning("fish live WS open failed (%r); retrying once", exc)
                    await asyncio.sleep(0.4)
        raise RuntimeError(f"fish live WS connect failed: {last_exc!r}") from last_exc

    async def synthesize_incremental(
        self, deltas: AsyncIterator[str] | Iterable[str]
    ) -> AsyncIterator[bytes]:
        """Pipe live LLM tokens into the WS as they arrive; yield audio now.

        Text goes out at sentence boundaries (SentenceBuffer), then one final
        flush + stop when the source is exhausted — per Fish Audio's docs,
        speech can start before the reply finishes generating.
        """
        headers = {"Authorization": self._auth, "model": self.model}
        n_chunks = 0
        n_bytes = 0
        try:
            cm, ws = await self._dial(headers)
            try:
                await ws.send(ormsgpack.packb(self._start_request()))

                async def pump() -> None:
                    buf = SentenceBuffer()
                    async for delta in deltas:
                        for sentence in buf.add(delta):
                            await ws.send(
                                ormsgpack.packb({"event": "text", "text": sentence})
                            )
                    tail = buf.flush()
                    if tail:
                        await ws.send(ormsgpack.packb({"event": "text", "text": tail}))
                    await ws.send(ormsgpack.packb({"event": "flush"}))
                    await ws.send(ormsgpack.packb({"event": "stop"}))

                pump_task = asyncio.create_task(pump())
                try:
                    async for raw in ws:
                        try:
                            obj = ormsgpack.unpackb(raw)
                        except ValueError:
                            log.warning("fish live TTS: unparseable frame (%d B)", len(raw))
                            continue
                        event = obj.get("event")
                        if event == "audio":
                            audio = obj.get("audio")
                            if isinstance(audio, (bytes, bytearray)) and audio:
                                n_chunks += 1
                                n_bytes += len(audio)
                                yield bytes(audio)
                        elif event == "finish":
                            reason = obj.get("reason", "stop")
                            if reason != "stop":
                                raise RuntimeError(
                                    f"fish live TTS finished with reason={reason!r}"
                                )
                            break
                finally:
                    pump_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await pump_task
            finally:
                with contextlib.suppress(Exception):
                    await cm.__aexit__(None, None, None)
        except Exception as exc:
            if n_bytes == 0:
                raise RuntimeError(f"fish live TTS failed before audio: {exc!r}") from exc
            log.error("fish live TTS interrupted after %d B: %r", n_bytes, exc)
        finally:
            if n_bytes:
                log.info(
                    "fish incremental TTS done chunks=%d bytes=%d (~%.1fs @%dHz)",
                    n_chunks,
                    n_bytes,
                    n_bytes / 2 / self.sample_rate,
                    self.sample_rate,
                )

    async def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        if not text.strip():
            return
        headers = {
            "Authorization": self._auth,
            # Backend selection rides the handshake headers for this endpoint.
            "model": self.model,
        }
        n_chunks = 0
        n_bytes = 0
        try:
            cm, ws = await self._dial(headers)
            try:
                await ws.send(ormsgpack.packb(self._start_request()))
                await ws.send(ormsgpack.packb({"event": "text", "text": text}))
                await ws.send(ormsgpack.packb({"event": "flush"}))
                await ws.send(ormsgpack.packb({'event': "stop"}))
                async for raw in ws:
                    try:
                        obj = ormsgpack.unpackb(raw)
                    except ValueError:
                        log.warning("fish live TTS: unparseable frame (%d B)", len(raw))
                        continue
                    event = obj.get("event")
                    if event == "audio":
                        audio = obj.get("audio")
                        if isinstance(audio, (bytes, bytearray)) and audio:
                            n_chunks += 1
                            n_bytes += len(audio)
                            yield bytes(audio)
                    elif event == "finish":
                        reason = obj.get("reason", "stop")
                        if reason != "stop":
                            raise RuntimeError(f"fish live TTS finished with reason={reason!r}")
                        break
            finally:
                with contextlib.suppress(Exception):
                    await cm.__aexit__(None, None, None)
        except Exception as exc:
            if n_bytes == 0:
                raise RuntimeError(f"fish live TTS failed before audio: {exc!r}") from exc
            log.error("fish live TTS interrupted after %d B: %r", n_bytes, exc)
        finally:
            if n_bytes:
                log.info(
                    "fish live TTS done chunks=%d bytes=%d (~%.1fs @%dHz)",
                    n_chunks,
                    n_bytes,
                    n_bytes / 2 / self.sample_rate,
                    self.sample_rate,
                )
