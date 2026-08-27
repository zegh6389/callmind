r"""Live TTFA: incremental token pipelining vs whole-text turn.

    .venv\Scripts\python.exe scripts\bench_incremental.py
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from callmind.config import Settings
from callmind.tts.fish_ws import FishLiveTTS

TEXT = (
    "Hi, thanks for calling CallMind. I can help with bookings, account "
    "questions, or connecting you to a person. What do you need today?"
)


async def token_stream(text: str, delay: float = 0.012):
    """Simulate MiniMax token arrival (~80 tok/s in ~3-char chunks)."""
    for i in range(0, len(text), 3):
        yield text[i : i + 3]
        await asyncio.sleep(delay)


async def ttfa(label: str, coro_factory) -> float | None:
    t0 = time.perf_counter()
    first = None
    total = 0
    try:
        it = coro_factory()
        if hasattr(it, "__await__"):
            it = await it
        async for ch in it:
            if first is None:
                first = time.perf_counter() - t0
            total += len(ch)
        print(f"{label:<28} ttfa={first*1000 if first else -1:6.0f}ms  bytes={total}")
        return first
    except Exception as exc:
        print(f"{label:<28} FAILED: {type(exc).__name__}: {exc}")
        return None


async def main():
    s = Settings()
    ws = FishLiveTTS(api_key=s.fish_api_key, model=s.fish_tts_model,
                     sample_rate=s.tts_sample_rate, latency=s.fish_tts_latency)

    # Warm-up connection path.
    async for _ in ws.synthesize_stream("Warm up."):
        break

    await ttfa("whole-text turn", lambda: ws.synthesize_stream(TEXT))
    inc = await ttfa(
        "incremental tokens", lambda: ws.synthesize_incremental(token_stream(TEXT))
    )
    # second pass, warmer
    inc2 = await ttfa(
        "incremental tokens warm", lambda: ws.synthesize_incremental(token_stream(TEXT))
    )


asyncio.run(main())