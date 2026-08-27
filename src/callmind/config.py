from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="CALLMIND_", extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8000

    telephony_provider: str = "telnyx"

    # --- Voice provider selection ---
    # stt: "whisper" (local faster-whisper) | "fish" (api.fish.audio /v1/asr)
    # tts: "minimax" | "openrouter" (fish s2.1-pro-free:free) | "fish" (live WS)
    stt_provider: str = "whisper"
    tts_provider: str = "minimax"

    # OpenRouter TTS (OpenAI-compatible POST {base}/audio/speech; streams
    # raw little-endian int16 mono PCM, rate declared in Content-Type).
    or_api_key: str = ""
    or_tts_base_url: str = "https://openrouter.ai/api/v1"
    or_tts_model: str = "fish-audio/s2.1-pro-free:free"
    or_referer: str = ""
    or_title: str = "CallMind Voice Gateway"

    # Fish Audio native API (requires its own FISH_API_KEY). Enables both
    # stt_provider=fish and tts_provider=fish (WebSocket /v1/tts/live).
    fish_api_key: str = ""
    fish_base_url: str = "https://api.fish.audio"
    fish_tts_model: str = "s2.1-pro-free"
    # low | balanced | normal
    fish_tts_latency: str = "balanced"
    fish_reference_id: str = ""
    # Voice controls (Fish /v1/tts params).
    fish_tts_temperature: float = 0.7
    fish_tts_top_p: float = 0.7

    telnyx_api_key: str = ""
    telnyx_api_base: str = "https://api.telnyx.com"
    telnyx_webhook_public_key: str = ""
    telnyx_webhook_tolerance_seconds: int = 300
    public_ws_url: str = ""

    stt_model_size: str = "small"
    stt_device: str = "auto"
    stt_compute_type: str = "auto"
    stt_language: str | None = None

    vad_energy_dbfs: float = -45.0
    vad_start_frames: int = 3
    vad_end_frames: int = 25
    vad_min_speech_ms: int = 200
    vad_preroll_frames: int = 15
    # After speech ends, wait this long before responding so mid-sentence
    # pauses merge into one turn. 0 disables (respond immediately).
    utterance_grace_ms: int = 400
    # Ignore inbound audio while agent output is queued/playing plus this
    # tail. Without it the line echoes our own voice back, VAD fires on it,
    # and the agent converses with itself. 0 disables (barge-in enabled).
    echo_gate_ms: int = 500

    llm_api_key: str = ""
    llm_base_url: str = "https://api.minimax.io/v1"
    llm_endpoint: str = "/text/chatcompletion_v2"
    llm_model: str = "MiniMax-Text-01"
    llm_max_tokens: int = 300
    llm_temperature: float = 0.7
    memory_window: int = 8

    embedding_model: str = "embo-01"
    embedding_endpoint: str = "/v1/embeddings"
    embedding_type: str = "db"
    embedding_dim: int = 1536
    embedding_batch_size: int = 32

    tts_api_key: str = ""
    tts_base_url: str = "https://api.minimax.io/v1"
    tts_endpoint: str = "/t2a_v2"
    tts_model: str = "speech-2.8-turbo"
    tts_voice_id: str = ""
    tts_sample_rate: int = 24000
    tts_speed: float = 1.0
    tts_volume: float = 1.0
    tts_pitch: int = 0

    greeting: str = "Hi, thanks for calling. How can I help you today?"

    # Dual-track WAV recording of every call (caller + agent legs).
    record_calls: bool = False
    recordings_dir: str = "recordings"

    memory_db_path: str = "callmind.db"
    kb_dir: str = "kb"
    retrieval_top_k: int = 3
    retrieval_min_score: float = 0.2

    business_id: str = "default"

    escalation_confidence_threshold: float = 0.55

    admin_token: str = ""

    tool_stub_mode: bool = False

    # Media socket auth: when set, /ws/call requires ?token=<ws_auth_token>
    # (or Authorization: Bearer). Empty disables auth (dev only).
    ws_auth_token: str = ""
    ws_max_concurrent_sessions: int = 5
    # Hard cap on one continuous utterance fed to STT (memory bound).
    max_utterance_seconds: float = 30.0
    stt_timeout_seconds: float = 20.0
    # Kill sessions that go silent this long (Telnyx never sent CallStop).
    session_idle_timeout_seconds: int = 300

    data_dir: str = ""

    @model_validator(mode="after")
    def _anchor_paths(self) -> Settings:
        base = self.data_dir or os.getcwd()
        if not Path(self.memory_db_path).is_absolute():
            self.memory_db_path = str(Path(base) / self.memory_db_path)
        if not Path(self.kb_dir).is_absolute():
            self.kb_dir = str(Path(base) / self.kb_dir)
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()