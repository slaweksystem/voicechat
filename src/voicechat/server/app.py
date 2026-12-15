"""FastAPI GPU Speech Server (live Whisper STT, streaming Kokoro TTS, and live transcript UI)."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import numpy as np
import torch
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, RedirectResponse, Response, StreamingResponse

from voicechat.config import ServerSettings
from voicechat.protocol import (
    HealthResponse,
    STT_FRAME_BYTES,
    STT_SAMPLE_RATE,
    SessionControlRequest,
    TTSRequest,
    VoiceDefaultUpdate,
    VoicesResponse,
)
from voicechat.server.events import LiveEventBus
from voicechat.server.stt import SileroVADSession, WhisperSTTEngine
from voicechat.server.tts import VOICE_CATALOG, KokoroTTSEngine

logger = logging.getLogger("voicechat.server")

STATIC_DIR = Path(__file__).parent / "static"


class ServerRuntime:
    """Holds loaded GPU models, settings, active session controls, and live event bus."""

    def __init__(self, settings: ServerSettings) -> None:
        self.settings = settings
        persisted = settings.load_persisted_preferences()
        initial_voice = str(persisted.get("tts_voice") or settings.tts_voice)
        initial_speed = float(persisted.get("tts_speed") or settings.tts_speed)
        self.active_silence_ms = int(persisted.get("silence_ms") or settings.default_silence_ms)
        self.mic_paused: bool = False
        self.stt_controls: set[asyncio.Queue[str]] = set()

        self.events = LiveEventBus()
        self.events.set_voice_meta(initial_voice, initial_speed, self.active_silence_ms)

        self.stt = WhisperSTTEngine(
            model_name=settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            language=settings.stt_language,
        )
        self.tts = KokoroTTSEngine(
            device=settings.tts_device,
            default_voice=initial_voice,
            default_speed=initial_speed,
        )
        self.gpu_name: str | None = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        )

    def load_models(self) -> None:
        self.stt.load()
        self.tts.load()
        # Warm up Silero VAD weights on startup so first WebSocket connect is instant
        SileroVADSession(threshold=self.settings.vad_threshold)

    def dispatch_session_control(self, action: str) -> int:
        count = 0
        for q in list(self.stt_controls):
            try:
                q.put_nowait(action)
                count += 1
            except asyncio.QueueFull:
                pass
        return count


def create_app(settings: ServerSettings | None = None, *, load_models_on_startup: bool = True) -> FastAPI:
    cfg = settings or ServerSettings()
    runtime = ServerRuntime(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if load_models_on_startup:
            await asyncio.to_thread(runtime.load_models)
        yield

    app = FastAPI(title="Voicechat GPU Speech Server", version="0.1.0", lifespan=lifespan)
    app.state.runtime = runtime

    def verify_api_key(
        authorization: str | None = Header(default=None),
        api_key: str | None = Query(default=None),
    ) -> None:
        expected = cfg.api_key.strip()
        if not expected:
            return
        token = ""
        if authorization and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
        elif api_key:
            token = api_key.strip()
        if token != expected:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    def _ws_authorized(ws: WebSocket) -> bool:
        expected = cfg.api_key.strip()
        if not expected:
            return True
        auth = ws.headers.get("authorization", "")
        if auth.lower().startswith("bearer ") and auth[7:].strip() == expected:
            return True
        if ws.query_params.get("api_key", "").strip() == expected:
            return True
        return False

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/live")

    @app.get("/live", response_class=HTMLResponse, include_in_schema=False)
    async def live_page() -> HTMLResponse:
        html = (STATIC_DIR / "live.html").read_text(encoding="utf-8")
        return HTMLResponse(content=html)

    @app.get("/studio", response_class=HTMLResponse, include_in_schema=False)
    async def studio_page() -> HTMLResponse:
        html = (STATIC_DIR / "studio.html").read_text(encoding="utf-8")
        return HTMLResponse(content=html)

    @app.get("/health", response_model=HealthResponse, dependencies=[Depends(verify_api_key)])
    async def health() -> HealthResponse:
        return HealthResponse(
            whisper_model=runtime.stt.model_name,
            whisper_device=runtime.stt.device,
            tts_device=runtime.tts.device,
            active_voice=runtime.tts.active_voice,
            active_speed=runtime.tts.active_speed,
            silence_ms=runtime.active_silence_ms,
            gpu_name=runtime.gpu_name,
        )

    @app.get("/voices", response_model=VoicesResponse, dependencies=[Depends(verify_api_key)])
    async def list_voices() -> VoicesResponse:
        return VoicesResponse(
            active_voice=runtime.tts.active_voice,
            active_speed=runtime.tts.active_speed,
            silence_ms=runtime.active_silence_ms,
            voices=VOICE_CATALOG,
        )

    @app.post("/voices/default", response_model=VoicesResponse, dependencies=[Depends(verify_api_key)])
    async def set_default_voice(body: VoiceDefaultUpdate) -> VoicesResponse:
        target_voice = body.voice or runtime.tts.active_voice
        try:
            voice, speed = await asyncio.to_thread(runtime.tts.set_defaults, target_voice, body.speed)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if body.silence_ms is not None:
            runtime.active_silence_ms = body.silence_ms

        cfg.save_persisted_preferences(voice, speed, runtime.active_silence_ms)
        await runtime.events.publish(
            {
                "type": "voice_changed",
                "voice": voice,
                "speed": speed,
                "silence_ms": runtime.active_silence_ms,
            }
        )
        return VoicesResponse(
            active_voice=voice,
            active_speed=speed,
            silence_ms=runtime.active_silence_ms,
            voices=VOICE_CATALOG,
        )

    @app.post("/session/control", dependencies=[Depends(verify_api_key)])
    async def session_control(body: SessionControlRequest) -> dict[str, object]:
        action = body.action
        dispatch_action = action
        if action == "pause":
            runtime.mic_paused = True
            await runtime.events.publish({"type": "mic_pause_changed", "paused": True})
        elif action == "resume":
            runtime.mic_paused = False
            await runtime.events.publish({"type": "mic_pause_changed", "paused": False})
        elif action == "toggle_pause":
            runtime.mic_paused = not runtime.mic_paused
            dispatch_action = "pause" if runtime.mic_paused else "resume"
            await runtime.events.publish({"type": "mic_pause_changed", "paused": runtime.mic_paused})
        elif action == "end_chat":
            if runtime.mic_paused:
                runtime.mic_paused = False
                await runtime.events.publish({"type": "mic_pause_changed", "paused": False})

        delivered = runtime.dispatch_session_control(dispatch_action)
        return {
            "action": action,
            "active_sessions": delivered,
            "mic_paused": runtime.mic_paused,
        }

    @app.post("/tts", dependencies=[Depends(verify_api_key)])
    async def synthesize_wav(body: TTSRequest, publish: bool = Query(default=False)) -> Response:
        voice = (body.voice or runtime.tts.active_voice).strip()
        speed = float(body.speed if body.speed is not None else runtime.tts.active_speed)
        try:
            runtime.tts.validate_voice(voice)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if publish:
            await runtime.events.publish({"type": "speaking", "text": body.text, "voice": voice})
        try:
            wav_bytes = await asyncio.to_thread(runtime.tts.synthesize_wav, body.text, voice, speed)
        finally:
            if publish:
                await runtime.events.publish({"type": "state", "state": "idle"})
        return Response(content=wav_bytes, media_type="audio/wav")

    @app.post("/tts/stream", dependencies=[Depends(verify_api_key)])
    async def synthesize_stream(body: TTSRequest) -> StreamingResponse:
        voice = (body.voice or runtime.tts.active_voice).strip()
        speed = float(body.speed if body.speed is not None else runtime.tts.active_speed)
        try:
            runtime.tts.validate_voice(voice)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        loop = asyncio.get_running_loop()
        chunk_queue: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue(maxsize=16)
        stop_event = threading.Event()

        def _put_item(item: bytes | BaseException | None) -> bool:
            """Enqueue an item without deadlocking if the consumer disconnected."""
            while not stop_event.is_set():
                fut = asyncio.run_coroutine_threadsafe(
                    asyncio.wait_for(chunk_queue.put(item), timeout=0.25),
                    loop,
                )
                try:
                    fut.result()
                    return True
                except asyncio.TimeoutError:
                    continue
                except RuntimeError:
                    return False
            return False

        def _producer() -> None:
            try:
                for pcm_chunk in runtime.tts.stream_pcm16(body.text, voice=voice, speed=speed):
                    if stop_event.is_set() or not _put_item(pcm_chunk):
                        return
            except BaseException as exc:  # noqa: BLE001
                _put_item(exc)
            finally:
                _put_item(None)

        async def _audio_generator() -> AsyncIterator[bytes]:
            await runtime.events.publish({"type": "speaking", "text": body.text, "voice": voice})
            producer_task = asyncio.create_task(asyncio.to_thread(_producer))
            try:
                while True:
                    item = await chunk_queue.get()
                    if item is None:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    yield item
            finally:
                stop_event.set()
                while not chunk_queue.empty():
                    try:
                        chunk_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                try:
                    await producer_task
                except asyncio.CancelledError:
                    pass
                await runtime.events.publish({"type": "state", "state": "idle"})

        return StreamingResponse(
            _audio_generator(),
            media_type="audio/pcm;rate=24000;channels=1;format=s16le",
            headers={
                "X-Voicechat-Sample-Rate": "24000",
                "X-Voicechat-Channels": "1",
                "X-Voicechat-Voice": voice,
            },
        )

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket) -> None:
        if not _ws_authorized(websocket):
            await websocket.close(code=4401)
            return
        await websocket.accept()
        async with runtime.events.subscribe() as queue:
            async def _sender() -> None:
                while True:
                    event = await queue.get()
                    await websocket.send_json(event)

            async def _receiver() -> None:
                while True:
                    message = await websocket.receive()
                    if message.get("type") == "websocket.disconnect":
                        return

            sender_task = asyncio.create_task(_sender())
            receiver_task = asyncio.create_task(_receiver())
            try:
                done, pending = await asyncio.wait(
                    {sender_task, receiver_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    exc = task.exception()
                    if exc is not None and not isinstance(
                        exc, (WebSocketDisconnect, asyncio.CancelledError)
                    ):
                        raise exc
            except (WebSocketDisconnect, asyncio.CancelledError):
                pass
            finally:
                for task in (sender_task, receiver_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(sender_task, receiver_task, return_exceptions=True)

    @app.websocket("/ws/stt")
    async def ws_stt(
        websocket: WebSocket,
        silence_ms: int | None = Query(default=None, ge=300, le=10000),
        max_duration_s: float = Query(default=120.0, ge=2.0, le=600.0),
        speech_timeout_s: float = Query(default=0.0, ge=0.0, le=3600.0),
    ) -> None:
        """Stream 16 kHz mono PCM16 frames -> live partials + Silero VAD auto-stop + final transcript.

        speech_timeout_s=0 waits indefinitely while the user thinks, until speech starts or the user
        clicks 'End Voice Chat' in /live.
        """
        if not _ws_authorized(websocket):
            await websocket.close(code=4401)
            return

        await websocket.accept()
        vad = await asyncio.to_thread(SileroVADSession, cfg.vad_threshold)
        ctrl_queue: asyncio.Queue[str] = asyncio.Queue(maxsize=16)
        runtime.stt_controls.add(ctrl_queue)

        effective_silence_ms = silence_ms if silence_ms is not None else runtime.active_silence_ms
        frame_ms = 32  # 512 samples @ 16 kHz
        preroll: deque[bytes] = deque(maxlen=12)  # ~384 ms pre-roll so first syllable is never clipped
        speech_buffer = bytearray()
        pending_pcm = bytearray()

        speech_started = False
        paused = runtime.mic_paused
        consecutive_speech = 0
        consecutive_silence = 0
        last_partial_text = ""
        last_partial_time = 0.0
        partial_task: asyncio.Task[str] | None = None
        start_time = time.monotonic()
        stop_requested = False
        cancelled = False
        disconnected = False

        await runtime.events.publish({"type": "state", "state": "paused" if paused else "listening"})

        async def _drain_controls() -> None:
            nonlocal paused, stop_requested, cancelled, start_time, consecutive_silence
            while not ctrl_queue.empty():
                action = ctrl_queue.get_nowait()
                if action == "pause" or (action == "toggle_pause" and not paused):
                    paused = True
                    pending_pcm.clear()
                    await runtime.events.publish({"type": "state", "state": "paused"})
                elif action == "resume" or (action == "toggle_pause" and paused):
                    paused = False
                    consecutive_silence = 0
                    start_time = time.monotonic()
                    await runtime.events.publish({"type": "state", "state": "listening"})
                elif action == "send_now":
                    stop_requested = True
                elif action == "end_chat":
                    cancelled = True
                    stop_requested = True

        async def _maybe_flush_partial(force: bool = False) -> None:
            nonlocal partial_task, last_partial_text, last_partial_time
            if partial_task is not None and partial_task.done():
                try:
                    partial_text = partial_task.result()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Partial transcription failed: %s", exc)
                    partial_text = ""
                partial_task = None
                if partial_text and partial_text != last_partial_text:
                    last_partial_text = partial_text
                    await websocket.send_json({"type": "partial", "text": partial_text})
                    await runtime.events.publish({"type": "partial", "text": partial_text})

            now = time.monotonic()
            due = force or (now - last_partial_time) * 1000.0 >= cfg.partial_interval_ms
            if speech_started and not paused and partial_task is None and due and len(speech_buffer) >= STT_FRAME_BYTES * 8:
                audio_np = np.frombuffer(bytes(speech_buffer), dtype="<i2").astype(np.float32) / 32768.0
                last_partial_time = now
                partial_task = asyncio.create_task(
                    asyncio.to_thread(runtime.stt.transcribe, audio_np, final=False)
                )

        try:
            while True:
                await _drain_controls()
                if stop_requested:
                    break

                now = time.monotonic()
                if speech_timeout_s > 0 and not speech_started and not paused and (now - start_time) >= speech_timeout_s:
                    await websocket.send_json({"type": "timeout", "text": ""})
                    await runtime.events.publish({"type": "state", "state": "idle"})
                    return

                recorded_s = len(speech_buffer) / (STT_SAMPLE_RATE * 2)
                if speech_started and not paused and recorded_s >= max_duration_s:
                    break

                try:
                    message = await asyncio.wait_for(websocket.receive(), timeout=0.2)
                except asyncio.TimeoutError:
                    await _maybe_flush_partial()
                    continue

                if message.get("type") == "websocket.disconnect":
                    disconnected = True
                    break

                if message.get("text"):
                    try:
                        ctrl = json.loads(message["text"])
                    except json.JSONDecodeError:
                        ctrl = {}
                    if ctrl.get("type") == "stop":
                        stop_requested = True
                        break
                    continue

                chunk = message.get("bytes")
                if not chunk or paused:
                    continue

                # Pick up live silence_ms updates from /live if the user didn't pass an explicit override
                current_silence_ms = silence_ms if silence_ms is not None else runtime.active_silence_ms
                effective_silence_ms = current_silence_ms

                pending_pcm.extend(chunk)
                while len(pending_pcm) >= STT_FRAME_BYTES:
                    frame = bytes(pending_pcm[:STT_FRAME_BYTES])
                    del pending_pcm[:STT_FRAME_BYTES]

                    is_speech = vad.is_speech(frame)
                    if not speech_started:
                        preroll.append(frame)
                        if is_speech:
                            consecutive_speech += 1
                            if consecutive_speech >= 3:
                                speech_started = True
                                for pre in preroll:
                                    speech_buffer.extend(pre)
                                preroll.clear()
                                await websocket.send_json({"type": "speech_started"})
                        else:
                            consecutive_speech = 0
                    else:
                        speech_buffer.extend(frame)
                        if is_speech:
                            consecutive_silence = 0
                        else:
                            consecutive_silence += 1

                        if consecutive_silence * frame_ms >= effective_silence_ms:
                            stop_requested = True
                            break

                await _maybe_flush_partial()
                if stop_requested:
                    break

            if partial_task is not None:
                if disconnected:
                    partial_task.cancel()
                try:
                    await partial_task
                except (Exception, asyncio.CancelledError):  # noqa: BLE001
                    pass

            if disconnected:
                await runtime.events.publish({"type": "state", "state": "idle"})
                return

            if cancelled:
                await websocket.send_json({"type": "cancelled", "text": ""})
                await runtime.events.publish({"type": "state", "state": "idle"})
                return

            if speech_started and speech_buffer:
                audio_np = np.frombuffer(bytes(speech_buffer), dtype="<i2").astype(np.float32) / 32768.0
                duration_s = round(audio_np.size / STT_SAMPLE_RATE, 2)
                final_text = await asyncio.to_thread(runtime.stt.transcribe, audio_np, final=True)
                await websocket.send_json(
                    {"type": "final", "text": final_text, "duration_s": duration_s}
                )
                await runtime.events.publish(
                    {"type": "final", "text": final_text, "duration_s": duration_s}
                )
            else:
                await websocket.send_json({"type": "final", "text": "", "duration_s": 0.0})
                await runtime.events.publish({"type": "state", "state": "idle"})
        except (WebSocketDisconnect, asyncio.CancelledError):
            await runtime.events.publish({"type": "state", "state": "idle"})
        except Exception as exc:  # noqa: BLE001
            logger.exception("STT WebSocket error")
            try:
                await websocket.send_json({"type": "error", "detail": str(exc)})
            except Exception:  # noqa: BLE001
                pass
            await runtime.events.publish({"type": "state", "state": "idle"})
        finally:
            runtime.stt_controls.discard(ctrl_queue)

    return app


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    settings = ServerSettings()
    app = create_app(settings)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level="info",
        timeout_graceful_shutdown=3,
    )


if __name__ == "__main__":
    main()
