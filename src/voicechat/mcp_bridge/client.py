"""Async HTTP + WebSocket client connecting the local MCP bridge to the GPU Speech Server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any
from urllib.parse import urlencode

import httpx
import websockets

from voicechat.config import ClientSettings
from voicechat.mcp_bridge.audio import MicrophoneStream, StreamingAudioPlayer, resolve_device


class VoicechatClient:
    """Talks to the remote (or localhost) GPU Speech Server for STT, TTS, and voice config."""

    def __init__(self, settings: ClientSettings | None = None) -> None:
        self.settings = settings or ClientSettings()

    def _headers(self) -> dict[str, str]:
        token = self.settings.api_key.strip()
        return {"Authorization": f"Bearer {token}"} if token else {}

    async def health(self) -> dict[str, Any]:
        async with httpx.AsyncClient(base_url=self.settings.http_base_url, headers=self._headers(), timeout=10.0) as http:
            res = await http.get("/health")
            res.raise_for_status()
            return res.json()

    async def list_voices(self) -> dict[str, Any]:
        async with httpx.AsyncClient(base_url=self.settings.http_base_url, headers=self._headers(), timeout=10.0) as http:
            res = await http.get("/voices")
            res.raise_for_status()
            return res.json()

    async def set_default_voice(
        self,
        voice: str | None = None,
        speed: float | None = None,
        silence_ms: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if voice is not None:
            payload["voice"] = voice
        if speed is not None:
            payload["speed"] = speed
        if silence_ms is not None:
            payload["silence_ms"] = silence_ms
        async with httpx.AsyncClient(base_url=self.settings.http_base_url, headers=self._headers(), timeout=15.0) as http:
            res = await http.post("/voices/default", json=payload)
            if res.status_code >= 400:
                detail = res.json().get("detail", res.text) if res.headers.get("content-type", "").startswith("application/json") else res.text
                raise ValueError(f"Server rejected voice update: {detail}")
            return res.json()

    async def speak(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
    ) -> dict[str, Any]:
        """Stream synthesized Kokoro-82M speech from the GPU server directly to local speakers."""
        out_dev = resolve_device(self.settings.output_device, "output")
        payload: dict[str, Any] = {"text": text}
        effective_voice = voice or (self.settings.tts_voice.strip() or None)
        effective_speed = speed if speed is not None else self.settings.tts_speed
        if effective_voice:
            payload["voice"] = effective_voice
        if effective_speed is not None:
            payload["speed"] = effective_speed

        player = StreamingAudioPlayer(device=out_dev)
        player.start()
        used_voice = effective_voice or "default"
        total_bytes = 0

        try:
            timeout = httpx.Timeout(connect=10.0, read=120.0, write=15.0, pool=10.0)
            async with httpx.AsyncClient(
                base_url=self.settings.http_base_url,
                headers=self._headers(),
                timeout=timeout,
            ) as http:
                async with http.stream("POST", "/tts/stream", json=payload) as res:
                    if res.status_code >= 400:
                        body = await res.aread()
                        raise RuntimeError(f"TTS failed ({res.status_code}): {body.decode('utf-8', errors='replace')}")
                    used_voice = res.headers.get("X-Voicechat-Voice", used_voice)
                    async for chunk in res.aiter_bytes(chunk_size=4096):
                        if chunk:
                            total_bytes += len(chunk)
                            await asyncio.to_thread(player.write, chunk)
        finally:
            await asyncio.to_thread(player.finish)

        duration_s = round(total_bytes / (24000 * 2), 2)
        return {"voice": used_voice, "duration_s": duration_s}

    async def listen(
        self,
        *,
        silence_ms: int | None = None,
        timeout_s: float | None = None,
        max_duration_s: float | None = None,
        on_partial: Callable[[str], None] | None = None,
        on_heartbeat: Callable[[int], Any] | None = None,
    ) -> dict[str, Any]:
        """Capture local microphone audio and stream to GPU Whisper server until speech ends."""
        in_dev = resolve_device(self.settings.input_device, "input")
        effective_silence = silence_ms if silence_ms is not None else self.settings.default_silence_ms
        effective_timeout = self.settings.default_timeout_s if timeout_s is None else timeout_s
        params: dict[str, Any] = {
            "speech_timeout_s": effective_timeout,
            "max_duration_s": max_duration_s or self.settings.default_max_duration_s,
        }
        if effective_silence is not None:
            params["silence_ms"] = effective_silence
        ws_url = f"{self.settings.ws_base_url}/ws/stt?{urlencode(params)}"

        stop_sending = asyncio.Event()
        result: dict[str, Any] = {"type": "final", "text": "", "duration_s": 0.0}

        async with websockets.connect(
            ws_url,
            additional_headers=self._headers(),
            max_size=2 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=20,
        ) as ws:
            async with MicrophoneStream(device=in_dev) as mic:

                async def _sender() -> None:
                    while not stop_sending.is_set():
                        try:
                            frame = await mic.read_frame(timeout=0.2)
                        except asyncio.TimeoutError:
                            continue
                        try:
                            await ws.send(frame)
                        except websockets.ConnectionClosed:
                            break

                async def _heartbeat() -> None:
                    if on_heartbeat is None:
                        return
                    elapsed = 0
                    while not stop_sending.is_set():
                        await asyncio.sleep(15)
                        if stop_sending.is_set():
                            break
                        elapsed += 15
                        try:
                            maybe_coro = on_heartbeat(elapsed)
                            if asyncio.iscoroutine(maybe_coro):
                                await maybe_coro
                        except Exception:  # noqa: BLE001
                            pass

                async def _receiver() -> None:
                    nonlocal result
                    async for raw in ws:
                        if not isinstance(raw, str):
                            continue
                        msg = json.loads(raw)
                        msg_type = msg.get("type")
                        if msg_type == "partial" and on_partial is not None:
                            on_partial(str(msg.get("text", "")))
                        elif msg_type in ("final", "timeout", "cancelled", "error"):
                            result = msg
                            stop_sending.set()
                            return

                sender_task = asyncio.create_task(_sender())
                heartbeat_task = asyncio.create_task(_heartbeat())
                try:
                    await _receiver()
                finally:
                    stop_sending.set()
                    for task in (sender_task, heartbeat_task):
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass

        if result.get("type") == "error":
            raise RuntimeError(f"STT server error: {result.get('detail', 'unknown error')}")
        return result
