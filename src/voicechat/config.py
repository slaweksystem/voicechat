"""Configuration settings for both the GPU Speech Server and lightweight MCP client."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def default_state_path() -> Path:
    """Return path for persisted user preferences (e.g. default voice/speed)."""
    return Path.home() / ".config" / "voicechat" / "preferences.json"


class ServerSettings(BaseSettings):
    """Settings for the GPU Speech Server running on the RTX 5070 Ti host."""

    model_config = SettingsConfigDict(
        env_prefix="VOICECHAT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8765
    api_key: str = ""

    # STT (faster-whisper + Silero VAD)
    whisper_model: str = "large-v3-turbo"
    whisper_device: str = "cuda"
    whisper_compute_type: str = "float16"
    stt_language: str = "en"
    vad_threshold: float = 0.5
    partial_interval_ms: int = 450
    default_silence_ms: int = 2000

    # TTS (Kokoro-82M)
    tts_voice: str = "af_heart"
    tts_speed: float = 1.0
    tts_device: str = "cuda"

    preferences_path: Path = Field(default_factory=default_state_path)

    def load_persisted_preferences(self) -> dict[str, Any]:
        """Load persisted voice/speed/silence overrides if present."""
        if not self.preferences_path.exists():
            return {}
        try:
            data = json.loads(self.preferences_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    def save_persisted_preferences(
        self, voice: str, speed: float, silence_ms: int | None = None
    ) -> None:
        """Persist default voice, speed, and silence pause across server restarts."""
        self.preferences_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"tts_voice": voice, "tts_speed": speed}
        if silence_ms is not None:
            payload["silence_ms"] = silence_ms
        self.preferences_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class ClientSettings(BaseSettings):
    """Settings for the lightweight MCP bridge and monitor CLI."""

    model_config = SettingsConfigDict(
        env_prefix="VOICECHAT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    server_url: str = "http://127.0.0.1:8765"
    api_key: str = ""
    tts_voice: str = ""
    tts_speed: float | None = None
    input_device: str = ""
    output_device: str = ""
    default_silence_ms: int | None = None
    default_timeout_s: float = 0.0  # 0 = wait indefinitely while user thinks
    default_max_duration_s: float = 120.0
    post_speak_delay_ms: int = 250

    @property
    def ws_base_url(self) -> str:
        base = self.server_url.rstrip("/")
        if base.startswith("https://"):
            return "wss://" + base[len("https://") :]
        if base.startswith("http://"):
            return "ws://" + base[len("http://") :]
        return base

    @property
    def http_base_url(self) -> str:
        return self.server_url.rstrip("/")
