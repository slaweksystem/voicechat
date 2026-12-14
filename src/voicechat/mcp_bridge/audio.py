"""Local microphone capture (16 kHz PCM16) and streaming speaker playback (24 kHz PCM16)."""

from __future__ import annotations

import asyncio
import queue
import threading
from typing import Any

import sounddevice as sd

from voicechat.protocol import (
    STT_CHANNELS,
    STT_FRAME_SAMPLES,
    STT_SAMPLE_RATE,
    TTS_CHANNELS,
    TTS_SAMPLE_RATE,
)


def resolve_device(spec: str, kind: str) -> int | None:
    """Resolve an audio device specification (empty=default, int index, or name substring)."""
    cleaned = spec.strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        return int(cleaned)

    needle = cleaned.lower()
    channel_key = "max_input_channels" if kind == "input" else "max_output_channels"
    for idx, dev in enumerate(sd.query_devices()):
        if dev.get(channel_key, 0) > 0 and needle in str(dev.get("name", "")).lower():
            return idx
    raise ValueError(f"No {kind} audio device matching '{spec}'.")


def get_audio_summary(input_spec: str = "", output_spec: str = "") -> dict[str, Any]:
    """Return human-readable summary of active input and output devices."""
    devices = sd.query_devices()
    default_in, default_out = sd.default.device

    in_idx = resolve_device(input_spec, "input")
    out_idx = resolve_device(output_spec, "output")
    eff_in = in_idx if in_idx is not None else default_in
    eff_out = out_idx if out_idx is not None else default_out

    def _name(idx: Any) -> str:
        if isinstance(idx, int) and 0 <= idx < len(devices):
            return f"[{idx}] {devices[idx]['name']}"
        return "none"

    return {
        "input_device": _name(eff_in),
        "output_device": _name(eff_out),
        "total_devices": len(devices),
    }


class MicrophoneStream:
    """Async context manager yielding 32 ms (512-sample) 16 kHz mono PCM16 frames from the mic."""

    def __init__(self, device: int | None = None) -> None:
        self._device = device
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=200)
        self._stream: sd.RawInputStream | None = None

    def _callback(self, indata: bytes, _frames: int, _time_info: Any, _status: Any) -> None:
        if self._loop is None:
            return
        data = bytes(indata)

        def _enqueue() -> None:
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self._queue.put_nowait(data)
            except asyncio.QueueFull:
                pass

        self._loop.call_soon_threadsafe(_enqueue)

    async def __aenter__(self) -> MicrophoneStream:
        self._loop = asyncio.get_running_loop()
        self._stream = sd.RawInputStream(
            samplerate=STT_SAMPLE_RATE,
            channels=STT_CHANNELS,
            dtype="int16",
            blocksize=STT_FRAME_SAMPLES,
            device=self._device,
            callback=self._callback,
        )
        self._stream.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None

    async def read_frame(self, timeout: float = 1.0) -> bytes:
        return await asyncio.wait_for(self._queue.get(), timeout=timeout)


class StreamingAudioPlayer:
    """Plays 24 kHz mono PCM16 audio chunks on a background thread as they stream in."""

    def __init__(self, device: int | None = None) -> None:
        self._device = device
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=64)
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None
        self._remainder = bytearray()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="voicechat-audio-out", daemon=True)
        self._thread.start()

    def write(self, pcm_bytes: bytes) -> None:
        if self._error is not None:
            raise self._error
        if not pcm_bytes:
            return
        # Ensure we always send whole int16 samples (even byte count)
        if self._remainder:
            pcm_bytes = bytes(self._remainder) + pcm_bytes
            self._remainder.clear()
        if len(pcm_bytes) % 2 == 1:
            self._remainder.append(pcm_bytes[-1])
            pcm_bytes = pcm_bytes[:-1]
        if pcm_bytes:
            self._queue.put(pcm_bytes)

    def finish(self) -> None:
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._error is not None:
            raise self._error

    def _run(self) -> None:
        try:
            with sd.RawOutputStream(
                samplerate=TTS_SAMPLE_RATE,
                channels=TTS_CHANNELS,
                dtype="int16",
                device=self._device,
            ) as stream:
                while True:
                    chunk = self._queue.get()
                    if chunk is None:
                        break
                    stream.write(chunk)
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
