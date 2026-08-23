"""Session behavior tests with stubbed STT/LLM/TTS/embeddings.

Drives CallSession through fake media events, asserts:
- booking intent -> BookingTool runs -> reply mentions event_id.
- account_status intent -> AccountTool runs -> reply mentions account id.
- faq intent -> no tool, normal LLM reply.
- extraction of params from user text drives the tool.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator

import numpy as np
import pytest

from callmind.config import Settings
from callmind.gateway.session import CallSession
from callmind.tools.router import ToolRouter


class StubLLM:
    """Reply queue. Each stream_chat call consumes the next entry.

    Use a list of (messages_matcher, reply_text) tuples for ordered control, or
    plain strings for "return this verbatim".
    """

    def __init__(self, replies: list, delay: float = 0.0) -> None:
        self._replies = list(replies)
        self._i = 0
        self.call_log: list[list[dict]] = []
        self.delay = delay

    async def stream_chat(self, messages, temperature=None, max_tokens=None) -> AsyncIterator[str]:
        self.call_log.append(list(messages))
        if self.delay:
            await asyncio.sleep(self.delay)
        item = self._replies[self._i % len(self._replies)]
        self._i += 1
        text = item if isinstance(item, str) else item.get("text", "")
        for word in text.split():
            yield word + " "


class StubSTT:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    async def transcribe(self, pcm16k: np.ndarray) -> str:
        self.calls += 1
        return self.text


class StubTTS:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    async def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        self.spoken.append(text)
        yield np.zeros(160, dtype=np.int16).tobytes()


class StubEmbeddings:
    async def embed(self, texts):
        return [[0.1] * 4 for _ in texts]

    async def close(self):
        pass


class StubAdapter:
    def __init__(self):
        self.name = "stub"
        self._stream = "stub-stream"
        self._start_called = False
        self.media_sent: list[bytes] = []
        self.clears: int = 0

    def start_message(self):
        return {"event": "start", "test": True}

    def parse(self, message):
        if isinstance(message, bytes):
            message = message.decode()
        d = json.loads(message)
        if d.get("event") == "start":
            self._start_called = True
            from callmind.telephony.base import CallStart

            s = d["start"]
            return CallStart(
                call_id=s.get("call_control_id", "c1"),
                stream_id=self._stream,
                from_number=s.get("from"),
                to_number=s.get("to"),
                raw=d,
            )
        if d.get("event") == "media":
            from callmind.telephony.base import MediaChunk

            return MediaChunk(payload=b"\xff" * 160, stream_id=self._stream)
        if d.get("event") == "stop":
            from callmind.telephony.base import CallStop

            return CallStop(call_id="c1")
        return None

    def media_message(self, mulaw, seq):
        self.media_sent.append(mulaw)
        return {"event": "media", "seq": seq}

    def clear_message(self):
        self.clears += 1
        return {"event": "clear"}


class FakeWS:
    def __init__(self):
        self.received: list[dict] = []
        self.to_send: list[dict] = []
        self.closed = False

    async def receive(self):
        if self.to_send:
            await asyncio.sleep(0)  # yield so scheduled tasks (e.g. greeting) advance
            return {"type": "websocket.receive", "text": json.dumps(self.to_send.pop(0))}
        return {"type": "websocket.disconnect"}

    async def send_json(self, obj):
        self.received.append(obj)

    async def close(self, code: int = 1000):
        self.closed = True


def test_utterance_parked_while_previous_response_busy(settings):
    llm = StubLLM([
        '{"intent":"smalltalk","confidence":0.9}',
        "First reply text",
        '{"intent":"smalltalk","confidence":0.9}',
        "Second reply text",
    ], delay=0.1)
    stt = StubSTT("hello agent")  # same text both utterances
    tts = StubTTS()
    ws = FakeWS()
    ws.to_send = [
        {"event": "start", "start": {"call_control_id": "c1", "from": "+15551111111", "to": "+15550000"}},
    ]
    session = CallSession(
        ws=ws, adapter=StubAdapter(), settings=settings,
        stt=stt, llm=llm, tts=tts, embeddings=StubEmbeddings(),
    )

    async def run():
        await session._receive_loop()
        session._vad.reset()
        _push_audio(session)
        _push_silence(session)
        first_task = session._response_task
        session._vad.reset()
        _push_audio(session)
        _push_silence(session)
        assert first_task is not None and not first_task.done()
        await asyncio.wait_for(first_task, timeout=2.0)
        await asyncio.sleep(0.1)  # parked utterance drains synchronously after

    asyncio.run(run())
    joined = " ".join(tts.spoken).lower()
    assert "first reply text" in joined
    assert "second reply text" in joined


def test_grace_window_merges_paused_speech_into_one_turn(tmp_path):
    """Mid-sentence pause must produce ONE LLM turn, not a second reply at
    the trailing fragment (the live-call 'everything repeats twice' bug)."""
    settings = Settings(
        memory_db_path=str(tmp_path / "callmind.db"),
        kb_dir=str(tmp_path / "kb"),
        vad_min_speech_ms=0,
        vad_preroll_frames=3,
        vad_end_frames=2,
        vad_start_frames=1,
        utterance_grace_ms=200,
        greeting="",
    )
    llm = StubLLM([
        '{"intent":"smalltalk","confidence":0.9}',
        "Single merged reply",
    ], delay=0.05)
    stt = StubSTT("hello")
    tts = StubTTS()
    session = CallSession(
        ws=FakeWS(), adapter=StubAdapter(), settings=settings,
        stt=stt, llm=llm, tts=tts, embeddings=StubEmbeddings(),
    )
    session.call_id = "c-grace"
    session.memory.start_conversation("c-grace", settings.business_id, None)

    async def run():
        _push_audio(session)
        _push_silence(session)  # SPEECH_END -> grace timer starts
        assert session._response_task is None  # not committed yet
        await asyncio.sleep(0.05)  # still inside the grace window
        _push_audio(session)
        _push_silence(session)  # resumed + paused again -> merges
        await asyncio.sleep(0.4)  # let grace expire and turn complete
        if session._response_task:
            await asyncio.wait_for(session._response_task, timeout=2.0)

    asyncio.run(run())
    # One turn = one intent call + one reply call. Unmerged would be 4.
    assert len(llm.call_log) == 2, f"expected 1 merged turn, got {len(llm.call_log)} LLM calls"
    assert stt.calls == 1, f"expected 1 STT call on merged audio, got {stt.calls}"
    assert "single merged reply" in " ".join(tts.spoken).lower()


def test_echo_gate_drops_inbound_audio_while_playing(tmp_path):
    """While agent output is queued (or within the tail), inbound frames are
    dropped so the line's echo of our voice can't trigger VAD."""
    settings = Settings(
        memory_db_path=str(tmp_path / "callmind.db"),
        kb_dir=str(tmp_path / "kb"),
        vad_min_speech_ms=0,
        vad_preroll_frames=3,
        vad_end_frames=2,
        vad_start_frames=1,
        utterance_grace_ms=0,
        echo_gate_ms=500,
        greeting="",
    )
    session = CallSession(
        ws=FakeWS(), adapter=StubAdapter(), settings=settings,
        stt=StubSTT("x"), llm=StubLLM(["y"]), tts=StubTTS(),
        embeddings=StubEmbeddings(),
    )
    # Simulate active playback: frames sitting in the send queue.
    session._send_queue.put_nowait(("media", b"\xff" * 160))
    _push_audio(session)
    _push_audio(session)
    assert not session._vad.in_speech  # gated: VAD never saw the frames
    assert len(session._speech_chunks) == 0

    # Drain + wait out the tail -> hearing returns.
    session._send_queue.get_nowait()
    session._last_send_mono = time.monotonic() - 1.0  # tail long past
    _push_silence(session, n_frames=3)
    _push_audio(session)
    assert session._vad.in_speech


def test_speech_start_captures_preroll_and_frame_once(settings):
    # Regression lock for review item #9: SPEECH_START must not duplicate
    # the trigger frame (preroll + exactly one copy of the loud frame).
    session = CallSession(
        ws=FakeWS(), adapter=StubAdapter(), settings=settings,
        stt=StubSTT(""), llm=StubLLM(["hi"]), tts=StubTTS(),
        embeddings=StubEmbeddings(),
    )
    _push_silence(session, n_frames=3)          # fill preroll (maxlen=3)
    loud = np.full(160, 8000, dtype=np.int16).tobytes()
    session._on_audio(audioop_lin2ulaw(loud))   # triggers SPEECH_START

    chunks = session._speech_chunks
    assert len(chunks) == 4                     # 3 preroll + trigger frame
    loud_frames = [np.max(c) for c in chunks]
    assert sum(1 for v in loud_frames if v > 5000) == 1


def test_barge_clear_delivered_after_pending_media(settings):
    ws = FakeWS()
    session = CallSession(
        ws=ws, adapter=StubAdapter(), settings=settings,
        stt=StubSTT(""), llm=StubLLM(["hi"]), tts=StubTTS(),
        embeddings=StubEmbeddings(),
    )

    async def run():
        session._sender_task = asyncio.create_task(session._sender_loop())
        for _ in range(2):
            await session._send_queue.put(("media", b"\xff" * 160))
        await asyncio.sleep(0.05)
        session._barge_in()
        await asyncio.sleep(0.05)

    asyncio.run(run())
    events = [m.get("event") for m in ws.received]
    assert events.count("media") >= 2
    assert events[-1] == "clear", f"clear must be last, got {events}"
    clear_index = len(events) - 1 - events[::-1].index("clear")
    assert all(e == "media" for e in events[:clear_index])


def test_greeting_before_callstart_leaves_no_orphan_rows(settings):
    # Greeting TTS can start before the provider's start frame arrives --
    # speaken fully with memory writes. Must not write call_id="" rows.
    session = CallSession(
        ws=FakeWS(), adapter=StubAdapter(), settings=settings,
        stt=StubSTT(""), llm=StubLLM(["you"]), tts=StubTTS(),
        embeddings=StubEmbeddings(),
    )

    async def run():
        session._start_response_text("Welcome to the line. ")
        await session._response_task
        await session.close()

    asyncio.run(run())
    import sqlite3

    with sqlite3.connect(settings.memory_db_path) as conn:
        n = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    assert n == 0


def test_session_uses_business_row_greeting_via_run(settings, tmp_path):
    # Full run() flow: greeting must resolve AFTER CallStart triggers
    # _resolve_business(), so per-business greeting beats global fallback.
    from callmind.admin.store import BusinessStore

    db = BusinessStore(str(tmp_path / "biz_run.db"))
    biz = db.create_business("default")
    db.update_business(biz["id"], greeting="Ahoy matey!")
    s2 = settings.model_copy(update={"business_id": biz["id"]})
    tts = StubTTS()
    ws = FakeWS()
    ws.to_send = [
        {"event": "start", "start": {"call_control_id": "c1", "from": "+15551111111", "to": "+15550000"}},
        *(
            {"event": "media", "media": {"track": "inbound", "payload": ""}}
            for _ in range(60)
        ),
    ]
    session = CallSession(
        ws=ws, adapter=StubAdapter(), settings=s2,
        stt=StubSTT(""), llm=StubLLM(["hi"]), tts=tts,
        embeddings=StubEmbeddings(), business_store=db,
    )
    asyncio.run(session.run())
    assert tts.spoken and tts.spoken[0] == "Ahoy matey!"


def test_session_zero_escalation_threshold_preserved(settings, tmp_path):
    # explicit 0.0 (must surface -> every utterance clarifies); not None.
    from callmind.admin.store import BusinessStore

    db = BusinessStore(str(tmp_path / "biz_zero.db"))
    biz = db.create_business("default")
    db.update_business(biz["id"], escalation_confidence=0.0)
    s2 = settings.model_copy(update={"business_id": biz["id"]})
    llm = StubLLM([
        '{"intent":"smalltalk","confidence":0.0}',
        "Sure.",
    ])
    tts = StubTTS()
    ws = FakeWS()
    ws.to_send = [
        {"event": "start", "start": {"call_control_id": "c1", "from": "+15551111111", "to": "+15550000"}},
    ]
    session = CallSession(
        ws=ws, adapter=StubAdapter(), settings=s2,
        stt=StubSTT("hi there"), llm=llm, tts=tts,
        embeddings=StubEmbeddings(), business_store=db,
    )

    async def run():
        await session._receive_loop()
        session._vad.reset()
        _push_audio(session)
        _push_silence(session)
        if session._response_task:
            await asyncio.wait_for(session._response_task, timeout=2.0)

    asyncio.run(run())
    assert session._escalation_threshold == 0.0


def test_session_uses_business_row_greeting(settings, tmp_path):
    from callmind.admin.store import BusinessStore

    db = BusinessStore(str(tmp_path / "biz.db"))
    biz = db.create_business("default", prompt="Talk like a pirate.", greeting="Ahoy matey!")
    s2 = settings.model_copy(update={"business_id": biz["id"]})
    tts = StubTTS()
    ws = FakeWS()
    ws.to_send = [
        {"event": "start", "start": {"call_control_id": "c1", "from": "+15551111111", "to": "+15550000"}},
        *(
            {"event": "media", "media": {"track": "inbound", "payload": ""}}
            for _ in range(60)
        ),
    ]
    session = CallSession(
        ws=ws, adapter=StubAdapter(), settings=s2,
        stt=StubSTT(""), llm=StubLLM(["hi"]), tts=tts,
        embeddings=StubEmbeddings(), business_store=db,
    )

    async def go():
        await session._receive_loop()
        if session._response_task:
            await asyncio.wait_for(session._response_task, timeout=2.0)
        await session.close()

    asyncio.run(go())
    assert tts.spoken == ["Ahoy matey!"]


def test_session_escalation_threshold_from_business(settings, tmp_path):
    from callmind.admin.store import BusinessStore

    db = BusinessStore(str(tmp_path / "biz2.db"))
    biz = db.create_business("default")
    db.update_business(biz["id"], escalation_confidence=0.95)
    s2 = settings.model_copy(update={"business_id": biz["id"]})
    # faq with conf 0.8: global threshold 0.55 would answer directly;
    # business threshold 0.95 must route to the clarify path instead.
    llm = StubLLM([
        '{"intent":"faq","confidence":0.8}',
        "I can help with that.",
    ])
    tts = StubTTS()
    ws = FakeWS()
    ws.to_send = [
        {"event": "start", "start": {"call_control_id": "c1", "from": "+15551111111", "to": "+15550000"}},
    ]
    session = CallSession(
        ws=ws, adapter=StubAdapter(), settings=s2,
        stt=StubSTT("what are your hours"), llm=llm, tts=tts,
        embeddings=StubEmbeddings(), business_store=db,
    )

    async def run():
        await session._receive_loop()
        session._vad.reset()
        _push_audio(session)
        _push_silence(session)
        if session._response_task:
            await asyncio.wait_for(session._response_task, timeout=2.0)

    asyncio.run(run())
    assert "rephrase" in " ".join(tts.spoken).lower()


def test_session_closes_websocket_when_done(settings):
    ws = FakeWS()
    session = CallSession(
        ws=ws, adapter=StubAdapter(), settings=settings,
        stt=StubSTT(""), llm=StubLLM(["hi"]), tts=StubTTS(),
        embeddings=StubEmbeddings(),
    )
    asyncio.run(session.run())
    assert ws.closed


def test_barge_in_does_not_lose_followup_utterance(settings):
    # Regression lock for CR#14: when VAD detects SPEECH_START and SPEECH_END
    # while a previous _response_task is still running, the new utterance
    # must be answered (not silently dropped). The old code cancelled the
    # task without awaiting it; the new utterance parked into
    # _parked_utterance, but the canceled task skipped the parked-drain
    # because _cancel was already set.
    class SlowLLM:
        def __init__(self):
            self.call_count = 0

        async def stream_chat(self, messages, temperature=None, max_tokens=None):
            self.call_count += 1
            # Yield slowly so the response task is still alive when we barge in.
            for word in ["first", "reply"]:
                yield word + " "
                await asyncio.sleep(0.05)

        async def _synthetic(self, text):  # pragma: no cover - unused
            for ch in text:
                yield ch

    tts = StubTTS()
    ws = FakeWS()
    ws.to_send = [
        {"event": "start", "start": {"call_control_id": "c1", "from": "+155****1111", "to": "+155****0000"}},
    ]
    llm = SlowLLM()
    session = CallSession(
        ws=ws, adapter=StubAdapter(), settings=settings,
        stt=StubSTT("ignored-text-doesnt-matter"), llm=llm, tts=tts,
        embeddings=StubEmbeddings(),
    )

    async def drive():
        await session._receive_loop()
        session._vad.reset()
        # First utterance -> kicks off the slow response task.
        _push_audio(session)
        _push_silence(session)
        await asyncio.sleep(0.02)  # let the response task start streaming
        # Now barge in: SPEECH_START during 'responding' state, then end.
        session.state = "responding"  # force barge-in path
        _push_audio(session)
        _push_silence(session)
        # Wait for both the original task and any followup to settle.
        if session._response_task:
            try:
                await asyncio.wait_for(session._response_task, timeout=2.0)
            except (TimeoutError, asyncio.CancelledError):
                pass
        # Allow followup (if started) to finish.
        await asyncio.sleep(0.2)

    asyncio.run(drive())
    # The first call fired. The barge-in should have triggered a SECOND
    # LLM call for the followup utterance. If we still see only 1 call,
    # the new utterance was lost.
    assert llm.call_count >= 2, (
        f"barge-in lost followup utterance: llm called {llm.call_count}x, expected >=2"
    )


def test_embeddings_batches_large_input():
    """Large input must be split by config.embedding_batch_size.

    CR-3-6 (stale CR#16 variant): vectors must be distinguishable per
    input text and the assertion must compare exact order. The previous
    implementation returned [0.1]*4 for every text, so a reordered
    batch response still passed this test.
    """

    from callmind.llm.embeddings import MinimaxEmbeddings

    seen: list[tuple[str, ...]] = []

    class FakeResp:
        # Counter is class-level so successive batches know their
        # starting index in the original input list.
        counter = 0

        def __init__(self, batch):
            self._batch = batch
            self._start = FakeResp.counter
            FakeResp.counter += len(batch)
            self.status_code = 200

        def json(self):
            # Per-text distinguishable vectors: vector[i] = [i, i, i, i]
            # so reversed order is detectable.
            return {
                "base_resp": {"status_code": 0},
                "vectors": [
                    [float(self._start + i)] * 4
                    for i in range(len(self._batch))
                ],
            }

    class FakeClient:
        def __init__(self, *a, **kw):
            self.batches = []
            FakeResp.counter = 0  # reset for each test

        async def post(self, url, json):
            seen.append(tuple(json["texts"]))
            return FakeResp(json["texts"])

        async def aclose(self):
            pass

    # Replace AsyncClient factory at the module level.
    from callmind.llm import embeddings as mod

    orig = mod.httpx.AsyncClient
    mod.httpx.AsyncClient = FakeClient  # type: ignore[assignment]
    try:
        emb = MinimaxEmbeddings(api_key="x", base_url="http://x", batch_size=3)
        out = asyncio.run(emb.embed([f"text{i}" for i in range(7)]))
        # Exact order: vector[i] should be [i, i, i, i] for text-i.
        expected = [[float(i)] * 4 for i in range(7)]
        assert out == expected, (
            f"output order must match input order; got {out}, expected {expected}. "
            "CR-3-6 regression: indistinguishable vectors would mask reordering."
        )
        assert [len(b) for b in seen] == [3, 3, 1]
    finally:
        mod.httpx.AsyncClient = orig  # type: ignore[assignment]


def test_embeddings_rejects_mismatched_batch_size():
    # CR-3-2: if the embeddings endpoint returns a different number of
    # vectors than the texts sent, raise rather than silently aligning
    # the wrong vector with the wrong text.
    from callmind.llm.embeddings import MinimaxEmbeddings

    class FakeResp:
        def __init__(self, batch, n_return):
            self._batch = batch
            self.status_code = 200

        def json(self):
            # Pretend the endpoint only returned 1 vector for a 3-text batch.
            return {
                "base_resp": {"status_code": 0},
                "vectors": [[0.1] * 4] * 1,
            }

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def post(self, url, json):
            return FakeResp(json["texts"], n_return=len(json["texts"]))

        async def aclose(self):
            pass

    from callmind.llm import embeddings as mod

    orig = mod.httpx.AsyncClient
    mod.httpx.AsyncClient = FakeClient  # type: ignore[assignment]
    try:
        emb = MinimaxEmbeddings(api_key="x", base_url="http://x", batch_size=3)
        with pytest.raises(RuntimeError, match="batch size mismatch"):
            asyncio.run(emb.embed(["a", "b", "c"]))
    finally:
        mod.httpx.AsyncClient = orig  # type: ignore[assignment]


def test_embeddings_rejects_runaway_batch_size():
    # CR-3-2: also reject responses that return MORE vectors than asked.
    from callmind.llm.embeddings import MinimaxEmbeddings

    class FakeResp:
        def __init__(self, batch):
            self.status_code = 200

        def json(self):
            # Return 3 vectors for a 1-text batch.
            return {
                "base_resp": {"status_code": 0},
                "vectors": [[0.1] * 4] * 3,
            }

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def post(self, url, json):
            return FakeResp(json["texts"])

        async def aclose(self):
            pass

    from callmind.llm import embeddings as mod

    orig = mod.httpx.AsyncClient
    mod.httpx.AsyncClient = FakeClient  # type: ignore[assignment]
    try:
        emb = MinimaxEmbeddings(api_key="x", base_url="http://x", batch_size=3)
        with pytest.raises(RuntimeError, match="batch size mismatch"):
            asyncio.run(emb.embed(["only-one"]))
    finally:
        mod.httpx.AsyncClient = orig  # type: ignore[assignment]


def test_embeddings_batches_fail_atomically():
    """If any batch fails, no partial result is returned."""

    from callmind.llm.embeddings import MinimaxEmbeddings

    class FakeResp:
        def __init__(self, batch, status):
            self._batch = batch
            self.status_code = status
            self.text = "error"

        def json(self):
            return {
                "base_resp": {"status_code": 0},
                "vectors": [[0.1] * 4 for _ in self._batch],
            }

    class FlakyClient:
        def __init__(self, *a, **kw):
            self.calls = 0

        async def post(self, url, json):
            self.calls += 1
            # First batch OK, second batch fails.
            if self.calls == 2:
                return FakeResp(json["texts"], 500)
            return FakeResp(json["texts"], 200)

        async def aclose(self):
            pass

    from callmind.llm import embeddings as mod

    orig = mod.httpx.AsyncClient
    mod.httpx.AsyncClient = FlakyClient  # type: ignore[assignment]
    try:
        emb = MinimaxEmbeddings(api_key="x", base_url="http://x", batch_size=3)
        with pytest.raises(RuntimeError, match="HTTP 500"):
            asyncio.run(emb.embed([f"text{i}" for i in range(5)]))
    finally:
        mod.httpx.AsyncClient = orig  # type: ignore[assignment]


def test_llm_provider_error_falls_back_to_apology(settings):
    """MiniMax/provider error -> user hears a graceful apology, not silence."""

    class FlakyLLM:
        async def stream_chat(self, messages, temperature=None, max_tokens=None):
            from callmind.llm.minimax import ProviderError

            raise ProviderError("MiniMax LLM HTTP 503")
            yield  # unused, makes it a generator

    tts = StubTTS()
    ws = FakeWS()
    ws.to_send = [
        {"event": "start", "start": {"call_control_id": "c1", "from": "+15551111111", "to": "+15550000"}},
    ]
    session = CallSession(
        ws=ws, adapter=StubAdapter(), settings=settings,
        stt=StubSTT("hi there"), llm=FlakyLLM(), tts=tts,
        embeddings=StubEmbeddings(),
    )

    async def run():
        await session._receive_loop()
        session._vad.reset()
        _push_audio(session)
        _push_silence(session)
        if session._response_task:
            await asyncio.wait_for(session._response_task, timeout=2.0)

    asyncio.run(run())
    spoken = " ".join(tts.spoken).lower()
    assert "sorry" in spoken or "trouble" in spoken or "having" in spoken


def test_barge_in_fires_during_responding_state(settings):
    """Without this fix, caller speech overlapping the LLM streaming phase
    would not interrupt — barge-in only triggered when state == 'speaking'.

    Repro: state = 'responding' (LLM streaming, no audio yet), caller
    pushes audio via VAD. The barge-in handler must fire so the caller
    hears the interruption.
    """
    tts = StubTTS()
    ws = FakeWS()
    ws.to_send = [
        {"event": "start", "start": {"call_control_id": "c1", "from": "+15551111111", "to": "+15550000"}},
    ]
    session = CallSession(
        ws=ws, adapter=StubAdapter(), settings=settings,
        stt=StubSTT(""), llm=StubLLM(["x"]), tts=tts,
        embeddings=StubEmbeddings(),
    )

    async def run():
        await session._receive_loop()
        session.state = "responding"
        session._vad.reset()
        _push_audio(session)
        _push_silence(session)
        await asyncio.sleep(0.05)

    asyncio.run(run())
    assert session._cancel.is_set()


def test_send_queue_is_bounded():
    """_send_queue must have a maxsize to protect against OOM."""
    import tempfile

    from callmind.config import Settings
    from callmind.gateway.session import CallSession
    from callmind.tools.router import ToolRouter

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            memory_db_path=tmp + "/x.db",
            kb_dir=tmp + "/kb",
            greeting="",
        )
        session = CallSession(
            ws=FakeWS(),
            adapter=StubAdapter(),
            settings=settings,
            stt=StubSTT(""),
            llm=StubLLM(["x"]),
            tts=StubTTS(),
            embeddings=StubEmbeddings(),
            tool_router=ToolRouter(stub_mode=True),
        )
        assert session._send_queue.maxsize > 0
        assert session._send_queue.maxsize <= 512


@pytest.fixture
def settings(tmp_path):
    return Settings(
        memory_db_path=str(tmp_path / "callmind.db"),
        kb_dir=str(tmp_path / "kb"),
        vad_min_speech_ms=0,  # accept anything for tests
        vad_preroll_frames=3,
        vad_end_frames=2,
        vad_start_frames=1,
        utterance_grace_ms=0,  # tests drive turns synchronously
        echo_gate_ms=0,  # tests exercise barge-in directly
        greeting="",
    )


async def _drive(session: CallSession, ws: FakeWS):
    await session._receive_loop()


def _push_audio(session: CallSession):
    # _on_audio expects mu-law 8k bytes. Encode a "loud" int16 frame to mu-law.
    pcm = np.full(160, 8000, dtype=np.int16)
    mulaw = audioop_lin2ulaw(pcm.tobytes())
    session._on_audio(mulaw)


def _push_silence(session: CallSession, n_frames: int = 10):
    pcm = np.zeros(160, dtype=np.int16).tobytes()
    mulaw = audioop_lin2ulaw(pcm)
    for _ in range(n_frames):
        session._on_audio(mulaw)


def audioop_lin2ulaw(pcm_bytes: bytes) -> bytes:
    import audioop

    return audioop.lin2ulaw(pcm_bytes, 2)


def test_session_parse_failure_does_not_clarify_loop(settings):
    # Intent JSON malformed -> IntentChain falls back to smalltalk/0.0.
    # Old behavior: conf < 0.55 -> permanent "rephrase that" trap.
    # New: parse failure must still produce a real answer, no clarify.
    llm = StubLLM(["not json at all", "Sure, I can help with that."])
    stt = StubSTT("hi there")
    tts = StubTTS()
    ws = FakeWS()
    ws.to_send = [
        {"event": "start", "start": {"call_control_id": "c1", "from": "+15551111111", "to": "+15550000"}},
    ]
    session = CallSession(
        ws=ws, adapter=StubAdapter(), settings=settings,
        stt=stt, llm=llm, tts=tts, embeddings=StubEmbeddings(),
    )

    async def run():
        await session._receive_loop()
        session._vad.reset()
        _push_audio(session)
        _push_silence(session)
        if session._response_task:
            await asyncio.wait_for(session._response_task, timeout=2.0)

    asyncio.run(run())
    assert "rephrase" not in " ".join(tts.spoken).lower()
    # Pull-up handshake: provider requiring an explicit client 'start'
    # (Telnyx) must get it before any media flows.
    ws = FakeWS()
    adapter = StubAdapter()
    session = CallSession(
        ws=ws, adapter=adapter, settings=settings,
        stt=StubSTT(""), llm=StubLLM(["hi"]), tts=StubTTS(),
        embeddings=StubEmbeddings(),
    )

    asyncio.run(session.run())
    assert ws.received, "expected at least the start frame"
    assert ws.received[0] == {"event": "start", "test": True}


def test_session_booking_runs_tool(settings):
    llm = StubLLM([
        '{"intent":"booking","confidence":0.9}',  # intent classification
        "I have booked your appointment.",         # reply after tool ran
    ])
    stt = StubSTT("Can I book an appointment with John tomorrow at 2pm?")
    tts = StubTTS()
    ws = FakeWS()
    ws.to_send = [
        {"event": "start", "start": {"call_control_id": "c1", "from": "+15551111111", "to": "+15550000"}},
    ]
    adapter = StubAdapter()
    router = ToolRouter()

    session = CallSession(
        ws=ws, adapter=adapter, settings=settings,
        stt=stt, llm=llm, tts=tts, embeddings=StubEmbeddings(), tool_router=router,
    )

    async def run():
        # Receive loop consumes the start event, then no more -> disconnect
        await session._receive_loop()
        # Now manually drive an utterance
        session._vad.reset()
        _push_audio(session)
        _push_silence(session)
        # wait for the response task
        if session._response_task:
            try:
                await asyncio.wait_for(session._response_task, timeout=2.0)
            except TimeoutError:
                pass

    asyncio.run(run())

    # The intent classification call happens first. The second LLM call is
    # the actual reply with tool context. Look at the second call's messages.
    assert len(llm.call_log) >= 2, f"expected at least 2 LLM calls, got {len(llm.call_log)}"
    reply_messages = llm.call_log[-1]
    assert any(
        "Booked" in (m.get("content") or "")
        for m in reply_messages
        if m.get("role") == "system"
    ), f"tool summary missing from final LLM context: {reply_messages}"
    assert "booked your appointment" in " ".join(tts.spoken).lower()


def _run_session(settings, user_text, intent_json, reply_text, *, stt_text=None, tool_router=None):
    """Helper: drive a session through one utterance and return llm, tts, adapter."""
    llm = StubLLM([intent_json, reply_text])
    stt = StubSTT(stt_text or user_text)
    tts = StubTTS()
    ws = FakeWS()
    ws.to_send = [
        {"event": "start", "start": {"call_control_id": "c1", "from": "+15551111111", "to": "+15550000"}},
    ]
    adapter = StubAdapter()
    router = tool_router or ToolRouter(stub_mode=True)
    session = CallSession(
        ws=ws, adapter=adapter, settings=settings,
        stt=stt, llm=llm, tts=tts, embeddings=StubEmbeddings(), tool_router=router,
    )

    async def drive():
        await session._receive_loop()
        session._vad.reset()
        _push_audio(session)
        _push_silence(session)
        if session._response_task:
            try:
                await asyncio.wait_for(session._response_task, timeout=2.0)
            except TimeoutError:
                pass

    asyncio.run(drive())
    return llm, tts, adapter


def test_session_account_runs_tool(settings):
    llm, tts, _ = _run_session(
        settings,
        user_text="what's my balance on +15551111111?",
        intent_json='{"intent":"account_status","confidence":0.85}',
        reply_text="Your account is in good standing.",
    )
    assert len(llm.call_log) >= 2
    reply = llm.call_log[-1]
    assert any("acct_" in (m.get("content") or "") for m in reply if m.get("role") == "system"), reply
    assert "good standing" in " ".join(tts.spoken).lower()


def test_session_escalation_skips_tool_and_llm(settings):
    llm, tts, _ = _run_session(
        settings,
        user_text="this is ridiculous, get me a human",
        intent_json='{"intent":"escalation","confidence":0.95}',
        reply_text="",
    )
    # escalation -> only the intent-classification LLM call. No second LLM call,
    # TTS gets the canned ESCALATION_TEXT.
    assert len(llm.call_log) == 1
    assert any("connect you with a human" in s for s in tts.spoken)


def test_session_faq_no_tool(settings):
    llm, tts, _ = _run_session(
        settings,
        user_text="what are your opening hours?",
        intent_json='{"intent":"faq","confidence":0.8}',
        reply_text="We are open nine to five.",
    )
    # FAQ -> tool dispatch NOT triggered -> system message has no "Tool result for"
    reply = llm.call_log[-1]
    sys_msg = next((m for m in reply if m.get("role") == "system"), None)
    assert sys_msg is not None
    assert "Tool result" not in sys_msg["content"]
    assert "nine to five" in " ".join(tts.spoken).lower()


def test_tool_not_whitelisted_skipped(settings):
    llm, tts, _ = _run_session(
        settings,
        user_text="random",
        intent_json='{"intent":"smalltalk","confidence":0.9}',
        reply_text="Hi there!",
    )
    assert "hi there" in " ".join(tts.spoken).lower()
    # CR-NEW-5: smalltalk path makes exactly 2 LLM calls (intent
    # classification + final reply). The previous assertion
    # `not llm.call_log or len(...) >= 1` was a tautology (always true).
    # Pin the actual contract.
    assert len(llm.call_log) == 2, (
        f"smalltalk path should call the LLM twice (intent + reply); "
        f"got {len(llm.call_log)} calls"
    )


def test_session_account_tool_not_configured_escalates(settings):
    # Regression: account_status with stub_mode=False must NOT parrot
    # "account lookup failed" to the caller. The right behavior is to
    # escalate to a human, because the integration simply isn't wired up
    # for this business yet.
    llm = StubLLM([
        '{"intent":"account_status","confidence":0.9}',  # intent classification
        # If we fall through to the reply path, the LLM would also try.
        # Escalation path returns early so this reply is unused.
        "placeholder",
    ])
    tts = StubTTS()
    ws = FakeWS()
    ws.to_send = [
        {"event": "start", "start": {"call_control_id": "c1", "from": "+155****1111", "to": "+155****0000"}},
    ]
    # Default stub_mode=False -> AccountTool returns code="not_configured".
    router = ToolRouter(stub_mode=False)

    session = CallSession(
        ws=ws, adapter=StubAdapter(), settings=settings,
        stt=StubSTT("what is my account balance on 5551234567"), llm=llm, tts=tts,
        embeddings=StubEmbeddings(), tool_router=router,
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
    # Escalation path speaks ESCALATION_TEXT and skips the LLM reply.
    assert "connect you with a human" in spoken
    # Only the intent classification call should have happened.
    assert len(llm.call_log) == 1


def test_tool_result_codes_set_correctly():
    # Sanity: every ToolResult on the unhappy path carries a code so the
    # session layer can route without string-matching the error text.
    from callmind.tools.account import AccountTool
    from callmind.tools.booking import BookingTool

    async def go():
        booking = BookingTool()
        account = AccountTool(stub_mode=False)
        a = await booking.run({}, call_id="c", business_id="b")
        b = await account.run({}, call_id="c", business_id="b", caller_phone="5551234567")
        c = await account.run({}, call_id="c", business_id="b")  # no verified identity
        return a, b, c

    a, b, c = asyncio.run(go())
    assert a.success is False and a.code == "missing_params"
    assert b.success is False and b.code == "not_configured"
    assert c.success is False and c.code == "unverified_caller"