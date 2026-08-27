from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import logging
import time
from contextlib import asynccontextmanager

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from fastapi import FastAPI, HTTPException, Request, WebSocket

from ..admin.router import router as admin_router
from ..admin.store import BusinessStore
from ..brain.memory import MemoryStore
from ..config import get_settings
from ..llm.embeddings import MinimaxEmbeddings
from ..llm.minimax import MinimaxChat
from ..stt.engine import WhisperSTT
from ..stt.fish import FishAudioSTT
from ..telephony import create_adapter
from ..telephony.client import TelnyxAPI
from ..tools.router import ToolRouter
from ..tts.fish_ws import FishLiveTTS
from ..tts.minimax import MinimaxTTS
from ..tts.openrouter import OpenRouterFishTTS
from .session import CallSession

log = logging.getLogger("callmind.gateway")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if settings.stt_provider == "fish":
        if not settings.fish_api_key:
            raise RuntimeError("stt_provider=fish requires CALLMIND_FISH_API_KEY")
        stt: WhisperSTT | FishAudioSTT = FishAudioSTT(
            api_key=settings.fish_api_key,
            base_url=settings.fish_base_url,
            language=settings.stt_language,
        )
    else:
        stt = WhisperSTT(
            model_size=settings.stt_model_size,
            device=settings.stt_device,
            compute_type=settings.stt_compute_type,
            language=settings.stt_language,
        )
        await asyncio.to_thread(stt.load)
        # JIT CUDA kernels now, not on the caller's first word.
        await asyncio.to_thread(stt.warmup)

    llm = MinimaxChat(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        endpoint=settings.llm_endpoint,
        model=settings.llm_model,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
    )
    if settings.tts_provider == "openrouter":
        if not settings.or_api_key:
            raise RuntimeError("tts_provider=openrouter requires CALLMIND_OR_API_KEY")
        tts: OpenRouterFishTTS | MinimaxTTS | FishLiveTTS = OpenRouterFishTTS(
            api_key=settings.or_api_key,
            model=settings.or_tts_model,
            base_url=settings.or_tts_base_url,
            referer=settings.or_referer,
            title=settings.or_title,
        )
    elif settings.tts_provider == "fish":
        if not settings.fish_api_key:
            raise RuntimeError("tts_provider=fish requires CALLMIND_FISH_API_KEY")
        tts = FishLiveTTS(
            api_key=settings.fish_api_key,
            model=settings.fish_tts_model,
            sample_rate=settings.tts_sample_rate,
            latency=settings.fish_tts_latency,
            reference_id=settings.fish_reference_id,
            temperature=settings.fish_tts_temperature,
            top_p=settings.fish_tts_top_p,
            speed=settings.tts_speed,
        )
    else:
        tts = MinimaxTTS(
            api_key=settings.tts_api_key or settings.llm_api_key,
            base_url=settings.tts_base_url,
            endpoint=settings.tts_endpoint,
            model=settings.tts_model,
            voice_id=settings.tts_voice_id,
            sample_rate=settings.tts_sample_rate,
            speed=settings.tts_speed,
            volume=settings.tts_volume,
            pitch=settings.tts_pitch,
        )
    embeddings = MinimaxEmbeddings(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        endpoint=settings.embedding_endpoint,
        model=settings.embedding_model,
        embedding_type=settings.embedding_type,
        batch_size=settings.embedding_batch_size,
    )

    app.state.settings = settings
    app.state.stt = stt
    app.state.llm = llm
    app.state.tts = tts
    app.state.embeddings = embeddings
    app.state.tool_router = ToolRouter(stub_mode=settings.tool_stub_mode)
    app.state.telnyx = TelnyxAPI(
        api_key=settings.telnyx_api_key,
        base_url=settings.telnyx_api_base,
    )
    app.state.business_store = BusinessStore(settings.memory_db_path)
    app.state.memory = MemoryStore(settings.memory_db_path)
    log.info(
        "gateway ready (telephony=%s stt=%s tts=%s)",
        settings.telephony_provider,
        settings.stt_provider,
        settings.tts_provider,
    )
    yield
    await llm.close()
    await tts.close()
    await embeddings.close()
    app.state.stt.close()
    await app.state.telnyx.close()


app = FastAPI(title="CallMind Voice Gateway", lifespan=lifespan)

# Strong references to fire-and-forget background tasks (see webhook handler).
_BACKGROUND_TASKS: set[asyncio.Task] = set()

# Concurrent /ws/call session counter (cap enforced in ws_call).
_active_sessions: int = 0

# Webhook replay cache: signatures are valid for a tolerance window, so a
# captured request can be replayed inside it. Dedupe on ts|body hash.
_WEBHOOK_SEEN: dict[str, float] = {}
_WEBHOOK_TTL_SECONDS = 2 * 3600


def _webhook_seen_before(body: bytes, ts_str: str) -> bool:
    key = hashlib.sha256(f"{ts_str}|".encode() + body).hexdigest()
    now = time.time()
    # Purge expired entries (cheap: dict stays tiny under normal traffic).
    for k in [k for k, t in _WEBHOOK_SEEN.items() if now - t > _WEBHOOK_TTL_SECONDS]:
        _WEBHOOK_SEEN.pop(k, None)
    if key in _WEBHOOK_SEEN:
        return True
    _WEBHOOK_SEEN[key] = now
    return False


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


app.include_router(admin_router)


def _verify_telnyx_signature(body: bytes, sig_b64: str, ts_str: str, public_key_b64: str, tolerance: int) -> bool:
    if not (sig_b64 and ts_str and public_key_b64):
        return False
    try:
        ts = int(ts_str)
    except ValueError:
        return False
    if abs(int(time.time()) - ts) > tolerance:
        return False
    try:
        pub_bytes = base64.b64decode(public_key_b64, validate=True)
        sig = base64.b64decode(sig_b64, validate=True)
    except (binascii.Error, ValueError):
        return False
    if len(pub_bytes) != 32 or len(sig) != 64:
        return False
    try:
        pub = Ed25519PublicKey.from_public_bytes(pub_bytes)
        pub.verify(sig, f"{ts}|".encode() + body)
    except (InvalidSignature, ValueError):
        return False
    return True


@app.post("/telnyx/webhook")
async def telnyx_webhook(request: Request) -> dict:
    body = await request.body()
    settings = app.state.settings
    public_key = settings.telnyx_webhook_public_key
    if not public_key:
        log.error("telnyx_webhook_public_key not configured; rejecting webhook")
        raise HTTPException(
            503,
            "webhook not enabled: set telnyx_webhook_public_key to receive Telnyx events",
        )
    sig = request.headers.get("telnyx-signature-ed25519", "")
    ts = request.headers.get("telnyx-timestamp", "")
    if not _verify_telnyx_signature(body, sig, ts, public_key, settings.telnyx_webhook_tolerance_seconds):
        log.warning("rejected telnyx webhook: bad or missing signature")
        raise HTTPException(401, "invalid webhook signature")

    # Replay guard: Telnyx retries on timeout; a captured signed webhook is
    # also replayable within the tolerance window. Dedupe on ts|body hash.
    if _webhook_seen_before(body, ts):
        log.info("telnyx webhook replay suppressed (already processed)")
        return {"status": "ok"}

    try:
        event = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        log.warning("rejected telnyx webhook: malformed JSON body")
        raise HTTPException(400, "malformed JSON body") from None
    data = event.get("data", {}) if isinstance(event, dict) else {}
    if not isinstance(data, dict):
        data = {}
    event_type = data.get("event_type")
    payload = data.get("payload", {})
    if not isinstance(payload, dict):
        payload = {}
    log.info("telnyx webhook: %s", event_type)

    if event_type == "call.initiated":
        call_control_id = payload.get("call_control_id")
        if call_control_id and settings.public_ws_url:
            task = asyncio.create_task(
                app.state.telnyx.answer_with_stream(call_control_id, settings.public_ws_url)
            )
            # Strong ref: the event loop only holds weak references to tasks;
            # without this the fire-and-forget task can be GC'd mid-execution.
            _BACKGROUND_TASKS.add(task)

            def _on_done(t: asyncio.Task) -> None:
                _BACKGROUND_TASKS.discard(t)
                if t.cancelled():
                    return
                if exc := t.exception():
                    log.error("telnyx answer_with_stream failed: %s", exc)

            task.add_done_callback(_on_done)
        else:
            log.error("cannot answer call: missing call_control_id or public_ws_url")
    return {"status": "ok"}


@app.websocket("/ws/call")
async def ws_call(ws: WebSocket) -> None:
    global _active_sessions
    st = app.state
    settings = st.settings

    # Auth: token via query param or Bearer header. Empty config = dev mode.
    expected_token = settings.ws_auth_token
    if expected_token:
        provided = ws.query_params.get("token", "")
        if not provided:
            auth_header = ws.headers.get("authorization", "")
            if auth_header.lower().startswith("bearer "):
                provided = auth_header[7:].strip()
        if not hmac.compare_digest(provided.encode(), expected_token.encode()):
            await ws.close(code=4401)
            log.warning("rejected /ws/call: bad or missing token")
            return

    # Concurrency cap so one client can't spawn unlimited paid sessions.
    # Reserve the slot BEFORE the first await (ws.accept yields) so two
    # simultaneous connections can't both pass the check.
    if _active_sessions >= settings.ws_max_concurrent_sessions:
        await ws.close(code=4429)
        log.warning("rejected /ws/call: concurrent session limit reached (%d)", settings.ws_max_concurrent_sessions)
        return
    _active_sessions += 1

    try:
        await ws.accept()
    except Exception:
        _active_sessions -= 1
        raise
    try:
        session = CallSession(
            ws=ws,
            adapter=create_adapter(settings),
            settings=settings,
            stt=st.stt,
            llm=st.llm,
            tts=st.tts,
            embeddings=st.embeddings,
            tool_router=st.tool_router,
            business_store=st.business_store,
        )
        await session.run()
    finally:
        _active_sessions -= 1
