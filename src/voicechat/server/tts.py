"""Kokoro-82M streaming TTS engine with English voice catalog and voice blending."""

from __future__ import annotations

import io
import logging
import re
import threading
import wave
from typing import Iterator

import numpy as np
import torch

from voicechat.protocol import TTS_CHANNELS, TTS_SAMPLE_RATE, VoiceInfo

logger = logging.getLogger(__name__)

# Curated Kokoro-82M English voices (American 'a' and British 'b')
VOICE_CATALOG: list[VoiceInfo] = [
    # American Female
    VoiceInfo(id="af_heart", name="Heart", accent="American", gender="Female", lang_code="a", note="Warm, natural default"),
    VoiceInfo(id="af_bella", name="Bella", accent="American", gender="Female", lang_code="a", note="Expressive, clear"),
    VoiceInfo(id="af_nicole", name="Nicole", accent="American", gender="Female", lang_code="a", note="Soft, calm"),
    VoiceInfo(id="af_sarah", name="Sarah", accent="American", gender="Female", lang_code="a", note="Balanced, conversational"),
    VoiceInfo(id="af_nova", name="Nova", accent="American", gender="Female", lang_code="a", note="Crisp, upbeat"),
    VoiceInfo(id="af_sky", name="Sky", accent="American", gender="Female", lang_code="a", note="Light, airy"),
    VoiceInfo(id="af_alloy", name="Alloy", accent="American", gender="Female", lang_code="a", note="Neutral"),
    VoiceInfo(id="af_aoede", name="Aoede", accent="American", gender="Female", lang_code="a", note="Smooth, melodic"),
    VoiceInfo(id="af_jessica", name="Jessica", accent="American", gender="Female", lang_code="a", note="Direct"),
    VoiceInfo(id="af_kore", name="Kore", accent="American", gender="Female", lang_code="a", note="Articulate"),
    VoiceInfo(id="af_river", name="River", accent="American", gender="Female", lang_code="a", note="Relaxed"),
    # American Male
    VoiceInfo(id="am_fenrir", name="Fenrir", accent="American", gender="Male", lang_code="a", note="Deep, resonant"),
    VoiceInfo(id="am_michael", name="Michael", accent="American", gender="Male", lang_code="a", note="Natural, steady"),
    VoiceInfo(id="am_puck", name="Puck", accent="American", gender="Male", lang_code="a", note="Energetic, friendly"),
    VoiceInfo(id="am_adam", name="Adam", accent="American", gender="Male", lang_code="a", note="Clear narrator"),
    VoiceInfo(id="am_echo", name="Echo", accent="American", gender="Male", lang_code="a", note="Smooth"),
    VoiceInfo(id="am_eric", name="Eric", accent="American", gender="Male", lang_code="a", note="Conversational"),
    VoiceInfo(id="am_liam", name="Liam", accent="American", gender="Male", lang_code="a", note="Warm"),
    VoiceInfo(id="am_onyx", name="Onyx", accent="American", gender="Male", lang_code="a", note="Rich, authoritative"),
    # British Female
    VoiceInfo(id="bf_emma", name="Emma", accent="British", gender="Female", lang_code="b", note="Polished, clear"),
    VoiceInfo(id="bf_isabella", name="Isabella", accent="British", gender="Female", lang_code="b", note="Warm, refined"),
    VoiceInfo(id="bf_alice", name="Alice", accent="British", gender="Female", lang_code="b", note="Crisp"),
    VoiceInfo(id="bf_lily", name="Lily", accent="British", gender="Female", lang_code="b", note="Gentle"),
    # British Male
    VoiceInfo(id="bm_george", name="George", accent="British", gender="Male", lang_code="b", note="Classic, articulate"),
    VoiceInfo(id="bm_lewis", name="Lewis", accent="British", gender="Male", lang_code="b", note="Warm, steady"),
    VoiceInfo(id="bm_daniel", name="Daniel", accent="British", gender="Male", lang_code="b", note="Modern, clear"),
    VoiceInfo(id="bm_fable", name="Fable", accent="British", gender="Male", lang_code="b", note="Storyteller"),
]

VOICE_BY_ID: dict[str, VoiceInfo] = {v.id: v for v in VOICE_CATALOG}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def split_into_chunks(text: str, max_chars: int = 260) -> list[str]:
    """Split text into sentence-sized chunks so first TTS audio plays with low latency."""
    cleaned = text.strip()
    if not cleaned:
        return []

    raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    chunks: list[str] = []
    for part in raw_parts:
        if len(part) <= max_chars:
            chunks.append(part)
        else:
            # Break very long clauses on commas/semicolons
            subparts = re.split(r"(?<=[,;:])\s+", part)
            buf = ""
            for sub in subparts:
                if buf and len(buf) + 1 + len(sub) > max_chars:
                    chunks.append(buf)
                    buf = sub
                else:
                    buf = f"{buf} {sub}".strip() if buf else sub
            if buf:
                chunks.append(buf)
    return chunks


def _parse_voice_spec(voice_spec: str) -> list[tuple[str, float]]:
    """Parse single voice ('af_heart') or weighted blend ('af_heart:60,af_bella:40' / 'af_heart+af_bella')."""
    normalized = voice_spec.strip().replace("+", ",")
    parts = [p.strip() for p in normalized.split(",") if p.strip()]
    if not parts:
        raise ValueError("Voice specification cannot be empty.")

    parsed: list[tuple[str, float]] = []
    for part in parts:
        if ":" in part:
            vid, raw_w = part.split(":", 1)
            vid = vid.strip()
            weight = float(raw_w.strip())
            if weight <= 0:
                raise ValueError(f"Voice weight must be positive: {part}")
        else:
            vid = part
            weight = 1.0
        if vid not in VOICE_BY_ID:
            valid = ", ".join(sorted(VOICE_BY_ID))
            raise ValueError(f"Unknown English voice '{vid}'. Valid voices: {valid}")
        parsed.append((vid, weight))

    total = sum(w for _, w in parsed)
    return [(vid, w / total) for vid, w in parsed]


def _float32_to_pcm16(audio: np.ndarray) -> bytes:
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


class KokoroTTSEngine:
    """Thread-safe Kokoro-82M engine sharing a single GPU model across US & UK pipelines."""

    def __init__(self, device: str = "cuda", default_voice: str = "af_heart", default_speed: float = 1.0) -> None:
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.active_voice = default_voice
        self.active_speed = default_speed
        self._lock = threading.Lock()
        self._model = None
        self._pipelines: dict[str, object] = {}

    def load(self) -> None:
        """Load shared KModel onto GPU and initialize American ('a') and British ('b') pipelines."""
        from kokoro import KModel, KPipeline

        logger.info("Loading Kokoro-82M onto %s...", self.device)
        repo_id = "hexgrad/Kokoro-82M"
        self._model = KModel(repo_id=repo_id).to(self.device).eval()
        self._pipelines = {
            "a": KPipeline(lang_code="a", repo_id=repo_id, model=self._model),
            "b": KPipeline(lang_code="b", repo_id=repo_id, model=self._model),
        }
        # Warm up default voice embedding so first request is instant
        self._resolve_voice_tensor(self.active_voice)
        logger.info("Kokoro-82M ready (default voice=%s, speed=%.2f)", self.active_voice, self.active_speed)

    def validate_voice(self, voice_spec: str) -> str:
        _parse_voice_spec(voice_spec)
        return voice_spec.strip()

    def set_defaults(self, voice: str, speed: float | None = None) -> tuple[str, float]:
        validated = self.validate_voice(voice)
        with self._lock:
            self.active_voice = validated
            if speed is not None:
                self.active_speed = float(speed)
            # Pre-cache voice pack
            if self._pipelines:
                self._resolve_voice_tensor(validated)
            return self.active_voice, self.active_speed

    def _resolve_voice_tensor(self, voice_spec: str) -> tuple[str, torch.FloatTensor]:
        """Return (lang_code, voice_embedding_tensor) supporting single or blended voices."""
        parts = _parse_voice_spec(voice_spec)
        primary_lang = VOICE_BY_ID[parts[0][0]].lang_code
        pipeline = self._pipelines[primary_lang]

        if len(parts) == 1:
            vid = parts[0][0]
            tensor = pipeline.load_single_voice(vid)  # type: ignore[attr-defined]
            return primary_lang, tensor

        blended: torch.FloatTensor | None = None
        for vid, weight in parts:
            v_lang = VOICE_BY_ID[vid].lang_code
            v_pipe = self._pipelines[v_lang]
            t = v_pipe.load_single_voice(vid)  # type: ignore[attr-defined]
            blended = t * weight if blended is None else blended + (t * weight)
        assert blended is not None
        return primary_lang, blended

    def stream_pcm16(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
    ) -> Iterator[bytes]:
        """Yield 24 kHz mono PCM16 chunks sentence-by-sentence as Kokoro synthesizes them."""
        if not self._pipelines:
            raise RuntimeError("KokoroTTSEngine has not been loaded.")

        target_voice = (voice or self.active_voice).strip()
        target_speed = float(speed if speed is not None else self.active_speed)
        chunks = split_into_chunks(text)
        if not chunks:
            return

        with self._lock:
            lang_code, voice_tensor = self._resolve_voice_tensor(target_voice)
            pipeline = self._pipelines[lang_code]

            for sentence in chunks:
                for result in pipeline(sentence, voice=voice_tensor, speed=target_speed):  # type: ignore[operator]
                    audio = result.audio
                    if audio is None:
                        continue
                    if isinstance(audio, torch.Tensor):
                        audio_np = audio.detach().cpu().numpy()
                    else:
                        audio_np = np.asarray(audio, dtype=np.float32)
                    if audio_np.size > 0:
                        yield _float32_to_pcm16(audio_np)

    def synthesize_wav(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
    ) -> bytes:
        """Synthesize full text to an in-memory 24 kHz mono WAV byte buffer."""
        pcm = b"".join(self.stream_pcm16(text=text, voice=voice, speed=speed))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(TTS_CHANNELS)
            wf.setsampwidth(2)
            wf.setframerate(TTS_SAMPLE_RATE)
            wf.writeframes(pcm)
        return buf.getvalue()
