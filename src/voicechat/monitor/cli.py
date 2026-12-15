"""Terminal live transcription HUD connecting to the GPU Speech Server's /ws/events feed."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime

import websockets
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from voicechat.config import ClientSettings

console = Console()


def _fmt_time(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone()
        return dt.strftime("%H:%M:%S")
    except ValueError:
        return ""


def _render_status(
    state: str,
    partial_text: str,
    voice: str,
    speed: float,
    url: str,
    *,
    mic_paused: bool = False,
) -> Panel:
    if state == "listening":
        header = Text("● LISTENING ", style="bold red")
        body = Text(partial_text or "Take your time — start speaking whenever you're ready...", style="bold white" if partial_text else "italic dim")
        border = "red"
    elif state == "paused":
        header = Text("● PAUSED (THINKING) ", style="bold yellow")
        body = Text(partial_text or "Mic muted — click Resume Mic on /live when ready.", style="italic yellow")
        border = "yellow"
    elif state == "speaking":
        header = Text("● SPEAKING (MIC PAUSED) " if mic_paused else "● SPEAKING ", style="bold magenta")
        body = Text(
            f"Orca is speaking ({voice} @ {speed:.2f}x)..."
            + (" [mic will stay paused afterward]" if mic_paused else ""),
            style="italic magenta",
        )
        border = "magenta"
    elif mic_paused:
        header = Text("● MIC PAUSED ", style="bold yellow")
        body = Text("Mic pre-paused — agent's next reply will wait paused until you click Resume Mic.", style="italic yellow")
        border = "yellow"
    else:
        header = Text("● READY ", style="bold green")
        body = Text("Waiting for Orca to start listening...", style="dim")
        border = "green"

    content = Text()
    content.append_text(header)
    content.append(f"[{voice} · {speed:.2f}x]\n", style="dim")
    content.append_text(body)
    return Panel(content, title=f"Voicechat Live ({url})", border_style=border)


async def _run_monitor(settings: ClientSettings) -> None:
    ws_url = f"{settings.ws_base_url}/ws/events"
    headers = {"Authorization": f"Bearer {settings.api_key.strip()}"} if settings.api_key.strip() else {}

    state = "idle"
    partial_text = ""
    voice = settings.tts_voice or "af_heart"
    speed = settings.tts_speed or 1.0
    mic_paused = False

    with Live(
        _render_status(state, partial_text, voice, speed, settings.http_base_url, mic_paused=mic_paused),
        console=console,
        refresh_per_second=12,
    ) as live:
        while True:
            try:
                async with websockets.connect(ws_url, additional_headers=headers) as ws:
                    async for raw in ws:
                        msg = json.loads(raw)
                        mtype = msg.get("type")

                        if mtype == "snapshot":
                            state = msg.get("state", "idle")
                            partial_text = msg.get("partial_text", "")
                            voice = msg.get("active_voice", voice)
                            speed = float(msg.get("active_speed", speed))
                            mic_paused = bool(msg.get("mic_paused", False))
                            for entry in msg.get("history", [])[-10:]:
                                _print_entry(live.console, entry)
                        elif mtype == "state":
                            state = msg.get("state", "idle")
                            if state == "paused":
                                mic_paused = True
                            elif state == "listening":
                                mic_paused = False
                            if state not in ("listening", "paused"):
                                partial_text = ""
                        elif mtype == "mic_pause_changed":
                            mic_paused = bool(msg.get("paused", False))
                        elif mtype == "partial":
                            state = "listening"
                            partial_text = msg.get("text", "")
                        elif mtype == "final":
                            text = str(msg.get("text", "")).strip()
                            partial_text = ""
                            state = "idle"
                            if text:
                                _print_entry(
                                    live.console,
                                    {
                                        "role": "user",
                                        "text": text,
                                        "duration_s": msg.get("duration_s"),
                                        "timestamp": msg.get("timestamp"),
                                    },
                                )
                        elif mtype == "speaking":
                            state = "speaking"
                            partial_text = ""
                            if msg.get("text"):
                                _print_entry(
                                    live.console,
                                    {
                                        "role": "assistant",
                                        "text": msg["text"],
                                        "voice": msg.get("voice"),
                                        "timestamp": msg.get("timestamp"),
                                    },
                                )
                        elif mtype == "voice_changed":
                            voice = msg.get("voice", voice)
                            speed = float(msg.get("speed", speed))

                        live.update(
                            _render_status(
                                state,
                                partial_text,
                                voice,
                                speed,
                                settings.http_base_url,
                                mic_paused=mic_paused,
                            )
                        )
            except (OSError, websockets.WebSocketException):
                live.update(
                    Panel(
                        Text(f"Reconnecting to {ws_url}...", style="yellow"),
                        title="Voicechat Live",
                        border_style="yellow",
                    )
                )
                await asyncio.sleep(1.5)


def _print_entry(target_console: Console, entry: dict) -> None:
    ts = _fmt_time(entry.get("timestamp"))
    if entry.get("role") == "user":
        dur = f" ({entry['duration_s']}s)" if entry.get("duration_s") else ""
        target_console.print(f"[dim]{ts}[/dim] [bold cyan]You{dur}:[/bold cyan] {entry['text']}")
    else:
        v = f" [{entry['voice']}]" if entry.get("voice") else ""
        target_console.print(f"[dim]{ts}[/dim] [bold magenta]Orca{v}:[/bold magenta] {entry['text']}")


def main() -> None:
    settings = ClientSettings()
    try:
        asyncio.run(_run_monitor(settings))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
