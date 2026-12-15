"""Unit and integration smoke tests for Voicechat server, protocol, and MCP tools."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from voicechat.config import ServerSettings
from voicechat.mcp_bridge.server import mcp
from voicechat.server.app import create_app
from voicechat.server.tts import _parse_voice_spec, split_into_chunks


def test_split_into_chunks() -> None:
    text = "Hello there! How is your RTX 5070 Ti doing? Let's test streaming."
    chunks = split_into_chunks(text)
    assert chunks == [
        "Hello there!",
        "How is your RTX 5070 Ti doing?",
        "Let's test streaming.",
    ]


def test_parse_voice_spec_single_and_blend() -> None:
    assert _parse_voice_spec("af_heart") == [("af_heart", 1.0)]
    blended = _parse_voice_spec("af_heart:60,bm_george:40")
    assert blended[0][0] == "af_heart"
    assert blended[1][0] == "bm_george"
    assert pytest.approx(blended[0][1], rel=1e-4) == 0.6
    assert pytest.approx(blended[1][1], rel=1e-4) == 0.4

    equal_blend = _parse_voice_spec("af_heart+af_bella")
    assert equal_blend == [("af_heart", 0.5), ("af_bella", 0.5)]

    with pytest.raises(ValueError, match="Unknown English voice"):
        _parse_voice_spec("xx_nonexistent")


def test_server_http_endpoints_and_auth(tmp_path) -> None:
    settings = ServerSettings(
        api_key="secret-token",
        preferences_path=tmp_path / "prefs.json",
    )
    app = create_app(settings, load_models_on_startup=False)
    client = TestClient(app)

    # /live and /studio pages are always accessible
    assert client.get("/live").status_code == 200
    studio = client.get("/studio")
    assert studio.status_code == 200
    assert "Voiceover Studio" in studio.text

    # Protected endpoints reject missing/invalid key
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 401

    headers = {"Authorization": "Bearer secret-token"}
    health = client.get("/health", headers=headers)
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    voices = client.get("/voices", headers=headers)
    assert voices.status_code == 200
    data = voices.json()
    assert data["active_voice"] == "af_heart"
    assert len(data["voices"]) >= 20

    updated = client.post(
        "/voices/default",
        headers=headers,
        json={"voice": "bm_george", "speed": 1.15},
    )
    assert updated.status_code == 200
    assert updated.json()["active_voice"] == "bm_george"
    assert updated.json()["active_speed"] == 1.15
    assert (tmp_path / "prefs.json").exists()

    bad = client.post("/voices/default", headers=headers, json={"voice": "not_a_voice"})
    assert bad.status_code == 400


def test_events_websocket_snapshot(tmp_path) -> None:
    settings = ServerSettings(preferences_path=tmp_path / "prefs.json")
    app = create_app(settings, load_models_on_startup=False)
    client = TestClient(app)

    with client.websocket_connect("/ws/events") as ws:
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        assert snap["state"] == "idle"
        assert snap["active_voice"] == "af_heart"


@pytest.mark.asyncio
async def test_mcp_tools_registered() -> None:
    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    assert {"converse", "listen", "speak", "list_voices", "set_voice", "voice_status"} <= tool_names


def test_tts_stream_endpoint_and_events(tmp_path) -> None:
    settings = ServerSettings(preferences_path=tmp_path / "prefs.json")
    app = create_app(settings, load_models_on_startup=False)
    runtime = app.state.runtime

    def _fake_stream(text: str, voice: str | None = None, speed: float | None = None):
        yield b"\x01\x00" * 100
        yield b"\x02\x00" * 100

    runtime.tts.stream_pcm16 = _fake_stream
    client = TestClient(app)

    res = client.post("/tts/stream", json={"text": "Hello world", "voice": "af_heart"})
    assert res.status_code == 200
    assert res.headers["x-voicechat-sample-rate"] == "24000"
    assert res.headers["x-voicechat-voice"] == "af_heart"
    assert len(res.content) == 400


def test_tts_wav_endpoint_for_studio(tmp_path) -> None:
    settings = ServerSettings(preferences_path=tmp_path / "prefs.json")
    app = create_app(settings, load_models_on_startup=False)
    runtime = app.state.runtime

    def _fake_stream(text: str, voice: str | None = None, speed: float | None = None):
        yield b"\x01\x00" * 100

    runtime.tts.stream_pcm16 = _fake_stream
    client = TestClient(app)

    res = client.post(
        "/tts",
        json={"text": "Voiceover test", "voice": "bm_george:50,bm_fable:50", "speed": 1.2},
    )
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("audio/wav")
    assert res.content[:4] == b"RIFF"
    assert len(runtime.events._history) == 0


def test_ws_stt_live_partial_and_final(tmp_path, monkeypatch) -> None:
    import voicechat.server.app as app_module
    from voicechat.protocol import STT_FRAME_BYTES

    class FakeVAD:
        def __init__(self, threshold: float = 0.5) -> None:
            self.calls = 0

        def is_speech(self, _pcm16_bytes: bytes) -> bool:
            self.calls += 1
            # First 12 frames = speech, then silence
            return self.calls <= 12

    monkeypatch.setattr(app_module, "SileroVADSession", FakeVAD)

    settings = ServerSettings(
        preferences_path=tmp_path / "prefs.json",
        partial_interval_ms=0,
    )
    app = create_app(settings, load_models_on_startup=False)
    app.state.runtime.stt.transcribe = lambda _audio, final=True: (
        "final hello world" if final else "partial hello"
    )
    client = TestClient(app)

    received: list[dict] = []
    with client.websocket_connect("/ws/stt?silence_ms=320&speech_timeout_s=5") as ws:
        # Send 12 speech frames + 12 silence frames (>320ms silence)
        silent_frame = b"\x00" * STT_FRAME_BYTES
        for _ in range(26):
            ws.send_bytes(silent_frame)
        while True:
            msg = ws.receive_json()
            received.append(msg)
            if msg["type"] == "final":
                break

    types = [m["type"] for m in received]
    assert "speech_started" in types
    assert types[-1] == "final"
    assert received[-1]["text"] == "final hello world"


def test_session_control_end_chat_and_silence_ms(tmp_path, monkeypatch) -> None:
    import voicechat.server.app as app_module

    class SilentVAD:
        def __init__(self, threshold: float = 0.5) -> None:
            pass

        def is_speech(self, _pcm16_bytes: bytes) -> bool:
            return False

    monkeypatch.setattr(app_module, "SileroVADSession", SilentVAD)

    settings = ServerSettings(preferences_path=tmp_path / "prefs.json")
    app = create_app(settings, load_models_on_startup=False)
    client = TestClient(app)

    res = client.post("/voices/default", json={"silence_ms": 2800})
    assert res.status_code == 200
    assert res.json()["silence_ms"] == 2800

    with client.websocket_connect("/ws/stt?speech_timeout_s=0") as ws:
        ctrl_res = client.post("/session/control", json={"action": "end_chat"})
        assert ctrl_res.status_code == 200
        assert ctrl_res.json()["active_sessions"] == 1
        msg = ws.receive_json()
        assert msg["type"] == "cancelled"


@pytest.mark.asyncio
async def test_ws_events_unblocks_uvicorn_graceful_shutdown(tmp_path) -> None:
    import asyncio
    import socket
    import uvicorn
    import websockets

    settings = ServerSettings(preferences_path=tmp_path / "prefs.json")
    app = create_app(settings, load_models_on_startup=False)

    # Pick an ephemeral free localhost port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    serve_task = asyncio.create_task(server.serve())

    try:
        for _ in range(50):
            if server.started:
                break
            await asyncio.sleep(0.05)
        assert server.started

        async with websockets.connect(f"ws://127.0.0.1:{port}/ws/events") as ws:
            snap = await asyncio.wait_for(ws.recv(), timeout=2.0)
            assert '"type": "snapshot"' in snap or '"type":"snapshot"' in snap
            assert len(app.state.runtime.events._subscribers) == 1

            # Trigger Ctrl+C equivalent while /ws/events is open
            server.should_exit = True
            await asyncio.wait_for(serve_task, timeout=2.0)

        assert len(app.state.runtime.events._subscribers) == 0
    finally:
        server.should_exit = True
        if not serve_task.done():
            serve_task.cancel()
            await asyncio.gather(serve_task, return_exceptions=True)


def test_pre_pause_persists_into_next_stt_session_and_resumes(tmp_path, monkeypatch) -> None:
    import voicechat.server.app as app_module
    from voicechat.protocol import STT_FRAME_BYTES

    class FakeVAD:
        def __init__(self, threshold: float = 0.5) -> None:
            self.calls = 0

        def is_speech(self, _pcm16_bytes: bytes) -> bool:
            self.calls += 1
            return self.calls <= 6

    monkeypatch.setattr(app_module, "SileroVADSession", FakeVAD)

    settings = ServerSettings(
        preferences_path=tmp_path / "prefs.json",
        partial_interval_ms=0,
    )
    app = create_app(settings, load_models_on_startup=False)
    app.state.runtime.stt.transcribe = lambda _audio, final=True: "resumed hello"
    client = TestClient(app)

    # Pre-pause while idle (no active STT session yet)
    res = client.post("/session/control", json={"action": "toggle_pause"})
    assert res.status_code == 200
    assert res.json()["active_sessions"] == 0
    assert res.json()["mic_paused"] is True

    # New /ws/events subscriber immediately sees mic_paused=True
    with client.websocket_connect("/ws/events") as ev_ws:
        snap = ev_ws.receive_json()
        assert snap["type"] == "snapshot"
        assert snap["mic_paused"] is True

    # When the agent returns and opens /ws/stt, it starts paused and ignores frames until resumed
    silent_frame = b"\x00" * STT_FRAME_BYTES
    with client.websocket_connect("/ws/stt?silence_ms=320&speech_timeout_s=0") as ws:
        assert app.state.runtime.events.snapshot()["state"] == "paused"
        # Frames sent while paused must be ignored (no speech_started)
        for _ in range(10):
            ws.send_bytes(silent_frame)

        # Resume mic
        res2 = client.post("/session/control", json={"action": "toggle_pause"})
        assert res2.status_code == 200
        assert res2.json()["active_sessions"] == 1
        assert res2.json()["mic_paused"] is False

        # Now audio is captured and finalized normally
        for _ in range(20):
            ws.send_bytes(silent_frame)

        received: list[dict] = []
        while True:
            msg = ws.receive_json()
            received.append(msg)
            if msg["type"] == "final":
                break

    assert any(m["type"] == "speech_started" for m in received)
    assert received[-1]["text"] == "resumed hello"




