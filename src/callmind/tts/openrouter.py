from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator

import httpx

log = logging.getLogger("callmind.tts")

_RATE_RE = re.compile(r"rate=(\d+)")


class OpenRouterFishTTS:
    """Streaming TTS via OpenRouter's OpenAI-compatible speech endpoint,
    backed by fish-audio/s2.1-pro-free:free.

    POST {base_url}/audio/speech with {model, input, response_format:"pcm"}
    responds `Content-Type: audio/pcm;rate=44100;channels=1` and streams raw
    little-endian int16 mono samples. The declared rate is parsed per request
    and exposed as `self.sample_rate` so CallSession resamples correctly even
    if the backend rate ever changes. MP3 is deliberately avoided: OpenRouter
    buffers MP3 responses until completion, killing the streaming benefit.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "fish-audio/s2.1-pro-free:free",
        base_url: str = "https://openrouter.ai/api/v1",
        referer: str = "",
        title: str = "CallMind Voice Gateway",
        timeout: float = 90.0,
    ) -> None:
        self.model = model
        # Declared PCM rate of the most recent synthesis. Updated from the
        # Content-Type header each call; consumers may read it live.
        self.sample_rate = 44100
        headers = {
            "Authorization": f"Bearer {api_key}",
            "X-Title": title,
        }
        if referer:
            headers["HTTP-Referer"] = referer
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout, connect=15.0),
        )

    async def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        if not text.strip():
            return
        payload = {"model": self.model, "input": text, "response_format": "pcm"}
        n_chunks = 0
        n_bytes = 0
        try:
            async with self._client.stream(
                "POST", "/audio/speech", json=payload
            ) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    raise RuntimeError(
                        f"OpenRouter TTS HTTP {resp.status_code}: {body[:500]!r}"
                    )
                ctype = resp.headers.get("content-type", "")
                m = _RATE_RE.search(ctype)
                if m:
                    self.sample_rate = int(m.group(1))
                log.info("TTS stream open model=%s ctype=%s", self.model, ctype)
                async for chunk in resp.aiter_bytes():
                    if chunk:
                        n_chunks += 1
                        n_bytes += len(chunk)
                        yield chunk
        except httpx.RequestError as exc:
            raise RuntimeError(f"OpenRouter TTS transport error: {exc!r}") from exc
        finally:
            if n_bytes:
                log.info(
                    "TTS done chunks=%d bytes=%d (~%.1fs @%dHz)",
                    n_chunks,
                    n_bytes,
                    n_bytes / 2 / self.sample_rate,
                    self.sample_rate,
                )

    async def close(self) -> None:
        await self._client.aclose()
