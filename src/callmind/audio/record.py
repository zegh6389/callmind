"""Dual-track call recording to WAV files.

Both legs are already int16 mono @ 8 kHz inside the gateway:
  caller leg <- mulaw_to_pcm16(MediaChunk.payload)
  agent  leg <- resampled TTS PCM
Each side streams into its own .wav so post-mortems can reconstruct the
full conversation even across barge-ins.
"""

from __future__ import annotations

import logging
import re
import threading
import uuid
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger("callmind.recording")

TELEPHONY_RATE = 8000
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


class CallRecorder:
    """Two streaming WAV writers (caller/agent). Lazily opened on first
    sample so silent legs produce no files.
    """

    def __init__(self, directory: str | Path, call_id: str) -> None:
        self.dir = Path(directory)
        self.call_id = _SAFE.sub("_", call_id)[:60] or f"call-{uuid.uuid4().hex[:12]}"
        self._lock = threading.Lock()
        self._wavs: dict[str, wave.Wave_write] = {}
        self.frames = 0

    def _writer(self, track: str):
        w = self._wavs.get(track)
        if w is None:
            self.dir.mkdir(parents=True, exist_ok=True)
            path = self.dir / f"{self.call_id}_{track}.wav"
            # Streaming writer intentionally held open across frame appends;
            # closed deterministically in close()/discard().
            w = wave.open(str(path), "wb")  # noqa: SIM115
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(TELEPHONY_RATE)
            self._wavs[track] = w
            log.info("recording %s started -> %s", track, path.name)
        return w

    def _append(self, track: str, pcm8k) -> None:
        data = pcm8k.tobytes() if isinstance(pcm8k, np.ndarray) else bytes(pcm8k)
        if not data:
            return
        with self._lock:
            try:
                self._writer(track).writeframes(data)
                self.frames += len(data) // 2
            except Exception:
                log.exception("recording %s failed", track)
                self.discard(track)

    def caller(self, pcm8k) -> None:
        self._append("caller", pcm8k)

    def agent(self, pcm8k) -> None:
        self._append("agent", pcm8k)

    def discard(self, track: str) -> None:
        w = self._wavs.pop(track, None)
        if w:
            try:
                w.close()
            except Exception:
                log.exception("closing %s track failed", track)

    def close(self) -> list[str]:
        """Close all tracks; returns saved paths for logging."""
        saved: list[str] = []
        with self._lock:
            for track, w in self._wavs.items():
                try:
                    w.close()
                    saved.append(f"{self.call_id}_{track}.wav")
                except Exception:
                    log.exception("closing %s recording failed", track)
            self._wavs.clear()
        if saved:
            log.info(
                "call recording saved (%.1fs per track): %s",
                self.frames / TELEPHONY_RATE,
                ", ".join(saved),
            )
        return saved