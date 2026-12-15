"""In-memory pub/sub event bus for live transcription and speaking status."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncIterator


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class LiveEventBus:
    """Broadcasts live STT/TTS events to /ws/events subscribers (web UI & terminal monitor)."""

    def __init__(self, max_history: int = 100) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._state: str = "idle"
        self._partial_text: str = ""
        self._history: deque[dict[str, Any]] = deque(maxlen=max_history)
        self._active_voice: str = "af_heart"
        self._active_speed: float = 1.0
        self._silence_ms: int = 2000
        self._mic_paused: bool = False

    def set_voice_meta(self, voice: str, speed: float, silence_ms: int = 2000) -> None:
        self._active_voice = voice
        self._active_speed = speed
        self._silence_ms = silence_ms

    def snapshot(self) -> dict[str, Any]:
        return {
            "type": "snapshot",
            "state": self._state,
            "partial_text": self._partial_text,
            "active_voice": self._active_voice,
            "active_speed": self._active_speed,
            "silence_ms": self._silence_ms,
            "mic_paused": self._mic_paused,
            "history": list(self._history),
            "timestamp": _utc_iso(),
        }

    @asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=128)
        self._subscribers.add(queue)
        try:
            await queue.put(self.snapshot())
            yield queue
        finally:
            self._subscribers.discard(queue)

    async def publish(self, event: dict[str, Any]) -> None:
        payload = {"timestamp": _utc_iso(), **event}
        event_type = payload.get("type")

        if event_type == "state":
            self._state = str(payload.get("state", "idle"))
            if self._state not in ("listening", "paused"):
                self._partial_text = ""
        elif event_type == "partial":
            self._state = "listening"
            self._partial_text = str(payload.get("text", ""))
        elif event_type == "final":
            text = str(payload.get("text", "")).strip()
            self._partial_text = ""
            self._state = "idle"
            if text:
                self._history.append(
                    {
                        "role": "user",
                        "text": text,
                        "duration_s": payload.get("duration_s"),
                        "timestamp": payload["timestamp"],
                    }
                )
        elif event_type == "speaking":
            text = str(payload.get("text", "")).strip()
            self._state = "speaking"
            self._partial_text = ""
            if text:
                self._history.append(
                    {
                        "role": "assistant",
                        "text": text,
                        "voice": payload.get("voice"),
                        "timestamp": payload["timestamp"],
                    }
                )
        elif event_type == "voice_changed":
            self._active_voice = str(payload.get("voice", self._active_voice))
            self._active_speed = float(payload.get("speed", self._active_speed))
            if payload.get("silence_ms") is not None:
                self._silence_ms = int(payload["silence_ms"])
        elif event_type == "mic_pause_changed":
            self._mic_paused = bool(payload.get("paused", False))

        for queue in list(self._subscribers):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                pass
