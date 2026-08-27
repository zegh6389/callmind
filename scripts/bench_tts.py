r"""One-shot TTS provider benchmark: OpenRouter proxy vs direct Fish Audio.

Run with the project venv:
    .venv\Scripts\python.exe scripts\bench_tts.py
Uses the real adapters so numbers reflect what CallSession will experience.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import httpx

from callmind.config import Settings
from callmind.tts.fish_ws import FishLiveTTS
from callmind.tts.openrouter import OpenRouterFishTTS

TEXT = "Hi, thanks for calling. How can I help you today?"


async def bench(name: str, make_iter):
    t0 = time.perf_counter()
    ttfa = None
    total = 0
    n = 0
    rate = 24000
    try:
        it = make_iter()
        if hasattr(it, "__await__"):
            it = await it
        async for chunk in it:
            if ttfa is None:
                ttfa = time.perf_counter() - t0
            total += len(chunk)
            n += 1
        dur = total / 2 / rate
        print(f"{name:<34} ttfa={ttfa*1000:7.0f}ms  audio={dur:5.1f}s  chunks={n}")
        return {"name": name, "ttfa": ttfa, "ok": True}
    except Exception as exc:
        el = time.perf_counter() - t0
        print(f"{name:<34} FAILED after {el:.1f}s: {type(exc).__name__}: {exc}")
        return {"name": name, "ttfa": None, "ok": False}


async def fish_http(api_key: str, latency: str):
    async def _gen():
        async with httpx.AsyncClient(timeout=90.0) as c:
            async with c.stream(
                "POST",
                "https://api.fish.audio/v1/tts",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "model": "s2.1-pro-free",
                },
                json={
                    "text": TEXT,
                    "format": "pcm",
                    "sample_rate": 24000,
                    "latency": latency,
                },
            ) as r:
                assert r.status_code == 200, f"{r.status_code} {await r.aread()}"
                async for ch in r.aiter_bytes():
                    yield ch
    return _gen()


async def main():
    s = Settings()

    # --- Direct Fish HTTP ---
    await bench("fish-direct-http balanced", lambda: fish_http(s.fish_api_key, "balanced"))
    r1 = await bench("fish-direct-http balanced warm", lambda: fish_http(s.fish_api_key, "balanced"))

    # --- Direct Fish WS via project adapter ---
    ws = FishLiveTTS(api_key=s.fish_api_key, model="s2.1-pro-free", sample_rate=24000, latency="balanced")
    await bench("fish-live-ws balanced", lambda: ws.synthesize_stream(TEXT))
    r2 = await bench("fish-live-ws balanced warm", lambda: ws.synthesize_stream(TEXT))

    # --- Direct Fish WS, low latency ---
    wslow = FishLiveTTS(api_key=s.fish_api_key, model="s2.1-pro-free", sample_rate=24000, latency="low")
    r3 = await bench("fish-live-ws low", lambda: wslow.synthesize_stream(TEXT))

    # --- OpenRouter proxy warm ---
    ortts = OpenRouterFishTTS(api_key=s.or_api_key, model=s.or_tts_model, base_url=s.or_tts_base_url)
    r4 = await bench("openrouter-proxy pcm", lambda: ortts.synthesize_stream(TEXT))
    await ortts.close()

    ok = [r for r in (r1, r2, r3, r4) if r["ok"] and r["ttfa"] is not None]
    if ok:
        best = min(ok, key=lambda r: r["ttfa"])
        print("")
        print(f"BEST: {best['name']} @ {best['ttfa']*1000:.0f}ms ttfa")

    # --- STT roundtrip sanity (validates FishAudioSTT end-to-end) ---
    try:
        from callmind.stt.fish import FishAudioSTT
        import numpy as np

        stt = FishAudioSTT(api_key=s.fish_api_key)
        chunks = []
        async for ch in ws.synthesize_stream("The quick brown fox jumps over the lazy dog."):
            chunks.append(ch)
        pcm = b"".join(chunks)
        audio = np.frombuffer(pcm, dtype=np.int16)
        text = await stt.transcribe(audio)
        print(f"stt-roundtrip -> {text!r}")
        await stt.close()
    except Exception as exc:
        print(f"stt-roundtrip FAILED: {exc}")


asyncio.run(main())