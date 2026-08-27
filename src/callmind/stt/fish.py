from __future__ import annotations

import io
import logging
import wave

import httpx
import numpy as np

log = logging.getLogger("callmind.stt")

STT_RATE = 16000


def _pcm16k_to_wav(pcm16k: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(STT_RATE)
        w.writeframes(pcm16k.astype(np.int16).tobytes())
    return buf.getvalue()


class FishAudioSTT:
    """Speech-to-text via Fish Audio's POST /v1/asr.

    Same async surface as WhisperSTT.transcribe(): takes 16 kHz mono int16
    numpy audio, returns the transcript string. Requires a Fish Audio API
    key (FISH_API_KEY); enable by setting CALLMIND_STT_PROVIDER=fish.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.fish.audio",
        language: str | None = None,
        ignore_timestamps: bool = True,
        timeout: float = 30.0,
    ) -> None:
        self.language = (language or None)
        self.ignore_timestamps = ignore_timestamps
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(timeout, connect=10.0),
        )

    def load(self) -> None:
        """No-op; kept for parity with WhisperSTT's startup interface."""

    def warmup(self) -> None:
        """No-op: remote ASR has no JIT/Kernels to prime."""

    async def transcribe(self, pcm16k: np.ndarray) -> str:
        wav = _pcm16k_to_wav(pcm16k)
        data = {
            "ignore_timestamps": "true" if self.ignore_timestamps else "false"
        }
        if self.language:
            data["language"] = self.language
        try:
            resp = await self._client.post(
                "/v1/asr",
                files={"audio": ("utterance.wav", wav, "audio/wav")},
                data=data,
            )
        except httpx.RequestError as exc:
            log.error("fish ASR transport error: %r", exc)
            return ""
        if resp.status_code != 200:
            log.error("fish ASR HTTP %s: %r", resp.status_code, resp.content[:300])
            return ""
        obj = resp.json()
        text = str(obj.get("text", "")).strip()
        lang = obj.get("language_code")
        log.info(
            "fish ASR %.2fs audio -> %r (lang=%s)",
            float(obj.get("duration", 0.0)),
            text[:80],
            lang,
        )
        return text

    async def close(self) -> None:
        await self._client.aclose()
