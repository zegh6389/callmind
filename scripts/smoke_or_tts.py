
import asyncio, sys, time
sys.path.insert(0, "src")
from callmind.tts.openrouter import OpenRouterFishTTS
from callmind.config import Settings

async def main():
    s = Settings()
    print("tts_provider:", s.tts_provider, "| model:", s.or_tts_model)
    tts = OpenRouterFishTTS(api_key=s.or_api_key, model=s.or_tts_model, base_url=s.or_tts_base_url, title=s.or_title)
    t0 = time.perf_counter()
    chunks = []
    first = None
    async for c in tts.synthesize_stream("Hi, thanks for calling CallMind. How can I help you today?"):
        if first is None:
            first = time.perf_counter() - t0
        chunks.append(c)
    total = sum(len(c) for c in chunks)
    dur = total / 2 / tts.sample_rate
    print(f"TTFA={first:.1f}s chunks={len(chunks)} bytes={total} audio={dur:.1f}s rate={tts.sample_rate}")
    # validate resampling path used by session.py
    import numpy as np
    from callmind.audio.codec import pcm16_to_mulaw, resample, chunk_bytes, TELEPHONY_RATE, TELEPHONY_FRAME_BYTES
    pcm = np.frombuffer(b"".join(chunks), dtype=np.int16)
    mulaw = pcm16_to_mulaw(resample(pcm, tts.sample_rate, TELEPHONY_RATE))
    frames = chunk_bytes(mulaw, TELEPHONY_FRAME_BYTES)
    print(f"downlink frames={len(frames)} (~{len(frames)*0.02:.1f}s) first_frame_bytes={len(frames[0])}")
    # write a wav for manual listening
    import wave
    with wave.open("smoke_tts.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(tts.sample_rate)
        w.writeframes(pcm.tobytes())
    await tts.close()

asyncio.run(main())
