"""Shared audio format constants and API/WebSocket schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# Audio streaming constants
STT_SAMPLE_RATE = 16000
STT_CHANNELS = 1
STT_FRAME_SAMPLES = 512  # 32 ms @ 16 kHz (exact native frame size for Silero VAD v5)
STT_FRAME_BYTES = STT_FRAME_SAMPLES * 2  # int16 PCM = 2 bytes/sample

TTS_SAMPLE_RATE = 24000
TTS_CHANNELS = 1


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1)
    voice: str | None = None
    speed: float | None = Field(default=None, ge=0.5, le=2.0)


class VoiceDefaultUpdate(BaseModel):
    voice: str | None = Field(default=None, min_length=1)
    speed: float | None = Field(default=None, ge=0.5, le=2.0)
    silence_ms: int | None = Field(default=None, ge=500, le=10000)


class SessionControlRequest(BaseModel):
    action: Literal["pause", "resume", "toggle_pause", "send_now", "end_chat"]


class VoiceInfo(BaseModel):
    id: str
    name: str
    accent: Literal["American", "British"]
    gender: Literal["Female", "Male"]
    lang_code: Literal["a", "b"]
    note: str = ""


class VoicesResponse(BaseModel):
    active_voice: str
    active_speed: float
    silence_ms: int = 2000
    voices: list[VoiceInfo]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    whisper_model: str
    whisper_device: str
    tts_model: str = "kokoro-82m"
    tts_device: str
    active_voice: str
    active_speed: float
    silence_ms: int = 2000
    gpu_name: str | None = None
