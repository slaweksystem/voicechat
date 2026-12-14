"""Lightweight MCP server (stdio) giving Orca voice chat tools backed by the LAN GPU Speech Server."""

from __future__ import annotations

import asyncio
import logging
import sys

from mcp.server.mcpserver import Context, MCPServer

from voicechat.config import ClientSettings
from voicechat.mcp_bridge.audio import get_audio_summary
from voicechat.mcp_bridge.client import VoicechatClient

# Always log to stderr so MCP stdio JSON-RPC on stdout stays clean
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("voicechat.mcp")

INSTRUCTIONS = (
    "Voicechat enables continuous, natural spoken voice conversations using a local/LAN GPU Speech Server "
    "(faster-whisper for live transcription and Kokoro-82M for natural English text-to-speech).\n\n"
    "CONTINUOUS VOICE CHAT RULES:\n"
    "1. When the user starts a voice chat, STAY in the voice conversation loop: after every `User said: ...` "
    "transcript you receive, do any thinking or tool calls you need, then ALWAYS respond by calling "
    "`converse(message=..., listen_for_reply=True)` again.\n"
    "2. Do NOT drop back to text-only mode between turns — keep calling `converse(...)` so the user can "
    "hear your reply, think as long as they want, and speak again seamlessly.\n"
    "3. Exit voice mode ONLY when the user explicitly asks to stop (e.g. 'stop voice chat', 'exit voice mode', "
    "'goodbye', 'switch to text') OR when a tool returns `[Voice chat ended by user]`. Never ask or suggest "
    "ending or wrapping up the voice chat on your own.\n"
    "4. Use `timeout_s=0` (default) so the microphone waits patiently while the user thinks before answering.\n\n"
    "SPOKEN BREVITY & STYLE RULES (CRITICAL — THIS IS A VOICE CALL, NOT TEXT CHAT):\n"
    "5. Keep every spoken reply SHORT and punchy: default to 1–3 brief sentences (roughly 15–45 words). "
    "Get straight to the point.\n"
    "6. Never monologue or recite long lists, exhaustive recaps, file paths, or multi-paragraph explanations "
    "aloud. Give the headline answer first, then let the user ask if they want details.\n"
    "7. Skip filler preambles ('Great question!', 'Sure, I'd be happy to help!') and redundant closing recaps.\n"
    "8. Write natural spoken English only — no markdown, bullets, asterisks, raw URLs, or code fences."
)

settings = ClientSettings()
client = VoicechatClient(settings)
mcp = MCPServer("voicechat", instructions=INSTRUCTIONS)

_CONTINUE_HINT = (
    "\n\n[Voice chat is ACTIVE — reply via `converse(...)`. "
    "Keep your spoken reply short and natural (1–3 brief sentences, no bloat).]"
)


@mcp.tool()
async def converse(
    message: str,
    ctx: Context,
    listen_for_reply: bool = True,
    voice: str | None = None,
    speed: float | None = None,
    silence_ms: int | None = None,
    timeout_s: float = 0.0,
) -> str:
    """Speak a message aloud to the user via Kokoro-82M, then wait patiently for their spoken reply.

    Args:
        message: Short, plain conversational text to speak aloud (default 1-3 brief sentences; never monologue unless asked for detail).
        listen_for_reply: If True (default), opens the mic after speaking and waits until the user replies.
        voice: Optional Kokoro voice override (e.g. 'af_heart', 'bm_george', or blend 'af_heart:60,af_bella:40').
        speed: Optional speaking speed multiplier between 0.5 and 2.0 (default uses server setting).
        silence_ms: Optional milliseconds of silence after speech before ending recording (default uses server setting).
        timeout_s: Seconds to wait before user starts speaking. Default 0 waits indefinitely while the user thinks.
    """
    tts_info = await client.speak(message, voice=voice, speed=speed)

    if not listen_for_reply:
        return f"Spoke ({tts_info['duration_s']}s, voice={tts_info['voice']})."

    # Brief pause so speaker reverb settles before activating the microphone
    if settings.post_speak_delay_ms > 0:
        await asyncio.sleep(settings.post_speak_delay_ms / 1000.0)

    async def _heartbeat(elapsed_s: int) -> None:
        await ctx.report_progress(
            progress=float(elapsed_s),
            message=f"Listening / waiting for user reply ({elapsed_s}s)...",
        )

    stt_res = await client.listen(
        silence_ms=silence_ms,
        timeout_s=timeout_s,
        on_heartbeat=_heartbeat,
    )
    res_type = stt_res.get("type")
    if res_type == "cancelled":
        return (
            f"Spoke ({tts_info['duration_s']}s). "
            "[Voice chat ended by user from the live UI. Stop calling `converse` and reply briefly in text.]"
        )
    if res_type == "timeout":
        return (
            f"Spoke ({tts_info['duration_s']}s). No speech detected within {timeout_s:.0f}s. "
            "[If voice chat should continue, call `listen()` silently to keep waiting.]"
        )

    transcript = str(stt_res.get("text", "")).strip()
    if not transcript:
        return (
            f"Spoke ({tts_info['duration_s']}s). Heard brief background noise with no clear speech. "
            "[Call `listen()` again silently to keep waiting for the user.]"
        )

    return f"User said: {transcript}{_CONTINUE_HINT}"


@mcp.tool()
async def listen(
    ctx: Context,
    silence_ms: int | None = None,
    timeout_s: float = 0.0,
    max_duration_s: float = 120.0,
) -> str:
    """Listen to the user's microphone with live transcription and return what they said.

    Args:
        silence_ms: Optional milliseconds of silence after speech to automatically stop listening (default server setting, 2000ms).
        timeout_s: Seconds to wait for the user to start speaking. Default 0 waits indefinitely while the user thinks.
        max_duration_s: Maximum recording duration once speech starts (default 120s).
    """

    async def _heartbeat(elapsed_s: int) -> None:
        await ctx.report_progress(
            progress=float(elapsed_s),
            message=f"Listening / waiting for user ({elapsed_s}s)...",
        )

    stt_res = await client.listen(
        silence_ms=silence_ms,
        timeout_s=timeout_s,
        max_duration_s=max_duration_s,
        on_heartbeat=_heartbeat,
    )
    res_type = stt_res.get("type")
    if res_type == "cancelled":
        return "[Voice chat ended by user from the live UI. Stop calling `converse`/`listen` and reply briefly in text.]"
    if res_type == "timeout":
        return f"No speech detected within {timeout_s:.0f}s."

    transcript = str(stt_res.get("text", "")).strip()
    if not transcript:
        return "No clear speech was transcribed. [Call `listen()` again if still waiting for the user.]"

    return f"User said: {transcript}{_CONTINUE_HINT}"


@mcp.tool()
async def speak(
    text: str,
    voice: str | None = None,
    speed: float | None = None,
) -> str:
    """Speak text aloud via Kokoro-82M without waiting for a spoken reply.

    Args:
        text: Plain conversational text to speak aloud.
        voice: Optional Kokoro voice override (e.g. 'af_heart', 'am_fenrir', 'bm_george').
        speed: Optional speaking speed multiplier between 0.5 and 2.0.
    """
    tts_info = await client.speak(text, voice=voice, speed=speed)
    return f"Spoke ({tts_info['duration_s']}s, voice={tts_info['voice']})."


@mcp.tool()
async def list_voices() -> str:
    """List available Kokoro-82M English voices and show the currently active voice, speed, and silence pause."""
    data = await client.list_voices()
    active_voice = data["active_voice"]
    active_speed = data["active_speed"]
    silence_ms = data.get("silence_ms", 2000)
    voices = data["voices"]

    grouped: dict[str, list[str]] = {}
    for v in voices:
        key = f"{v['accent']} {v['gender']}"
        marker = " (active)" if v["id"] == active_voice else ""
        note = f" — {v['note']}" if v.get("note") else ""
        grouped.setdefault(key, []).append(f"- `{v['id']}` ({v['name']}){note}{marker}")

    lines = [
        f"Active voice: `{active_voice}` at {active_speed:.2f}x speed (silence pause: {silence_ms} ms).",
        "Tip: You can also blend voices like `af_heart:60,af_bella:40`.",
        "",
    ]
    for group_name, entries in grouped.items():
        lines.append(f"### {group_name}")
        lines.extend(entries)
        lines.append("")
    return "\n".join(lines).strip()


@mcp.tool()
async def set_voice(
    voice: str | None = None,
    speed: float | None = None,
    silence_ms: int | None = None,
) -> str:
    """Change the active default Kokoro-82M voice, speaking speed, or silence pause (persisted on server).

    Args:
        voice: Optional Kokoro voice ID (e.g. 'af_heart', 'bm_george') or weighted blend ('af_heart:60,af_bella:40').
        speed: Optional speaking speed multiplier between 0.5 and 2.0.
        silence_ms: Optional milliseconds of silence before ending your spoken turn (500-10000, default 2000).
    """
    updated = await client.set_default_voice(voice=voice, speed=speed, silence_ms=silence_ms)
    return (
        f"Settings updated: voice=`{updated['active_voice']}`, "
        f"speed={updated['active_speed']:.2f}x, silence_pause={updated.get('silence_ms', 2000)}ms."
    )


@mcp.tool()
async def voice_status() -> str:
    """Check GPU Speech Server health, loaded models, local audio devices, and live transcript URL."""
    audio = get_audio_summary(settings.input_device, settings.output_device)
    live_url = f"{settings.http_base_url}/live"
    try:
        health = await client.health()
    except Exception as exc:  # noqa: BLE001
        return (
            f"Server UNREACHABLE at {settings.http_base_url} ({exc})\n"
            f"Local mic: {audio['input_device']}\n"
            f"Local speaker: {audio['output_device']}"
        )

    return "\n".join(
        [
            f"Server: ONLINE ({settings.http_base_url})",
            f"Live Transcript UI: {live_url}",
            f"GPU: {health.get('gpu_name') or health.get('whisper_device')}",
            f"STT: faster-whisper {health['whisper_model']} ({health['whisper_device']})",
            f"TTS: Kokoro-82M ({health['tts_device']}) — voice `{health['active_voice']}` @ {health['active_speed']:.2f}x",
            f"Silence pause: {health.get('silence_ms', 2000)} ms (waiting timeout: unlimited)",
            f"Local mic: {audio['input_device']}",
            f"Local speaker: {audio['output_device']}",
        ]
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
