# Voicechat

A LAN-ready **GPU Speech Server** (`faster-whisper large-v3-turbo` + `Silero VAD` + `Kokoro-82M`) paired with a **lightweight MCP Voice Chat Bridge** for **Orca**.

## Architecture

```text
[Any PC / Work Laptop running Orca]              [RTX 5070 Ti Desktop on LAN]
  Orca <--stdio--> voicechat-mcp  <--LAN/local-->  voicechat-server (port 8765)
                    ├─ Mic (16kHz PCM)              ├─ faster-whisper large-v3-turbo (CUDA)
                    └─ Speaker (24kHz PCM)          ├─ Silero VAD auto end-of-speech
                                                    ├─ Kokoro-82M streaming TTS (CUDA)
                                                    └─ /live web UI + /ws/events feed
```

- **GPU PC (`[server]` + `[client]`):** Runs `voicechat-server` on `0.0.0.0:8765` keeping Whisper + Kokoro loaded in VRAM.
- **Work Laptop / Other Laptops (`[client]` only):** Installs only lightweight audio/MCP dependencies (no PyTorch, no GPU, no model downloads) and points `VOICECHAT_SERVER_URL` to `http://<desktop-lan-ip>:8765`.

---

## Quick Start (RTX 5070 Ti Desktop)

### 1. System Prerequisites (Ubuntu / Debian)
```bash
sudo apt update && sudo apt install -y libportaudio2 espeak-ng
```

### 2. Install Python Environment
```bash
uv sync --python 3.12 --extra server --extra client
```

### 3. Start the GPU Speech Server
```bash
uv run voicechat-server
```
Once loaded, open the web UIs in your browser:
- **Live Transcript & Voice Selector:** `http://localhost:8765/live` (or `http://<desktop-lan-ip>:8765/live`)
- **Voiceover Studio (text-to-WAV + download):** `http://localhost:8765/studio` (or `http://<desktop-lan-ip>:8765/studio`)

Or run the **Terminal Live Monitor** in a side pane:
```bash
uv run voicechat-monitor
```

---

## Connecting MCP Clients (Orca, Claude Code, Cursor)

`voicechat-mcp` is a standard stdio MCP server, so it works with **Orca**, **Claude Code**, **Cursor**, or any other MCP-compatible client.

### Orca & Cursor (`.mcp.json` / `~/.cursor/mcp.json`)

Add `voicechat` to your MCP servers configuration:

```json
{
  "mcpServers": {
    "voicechat": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/path/to/Voicechat",
        "voicechat-mcp"
      ],
      "env": {
        "VOICECHAT_SERVER_URL": "http://127.0.0.1:8765"
      }
    }
  }
}
```

### Claude Code (`claude mcp add`)

Register globally for all projects:

```bash
claude mcp add --scope user voicechat \
  -e VOICECHAT_SERVER_URL=http://127.0.0.1:8765 \
  -- uv run --directory /path/to/Voicechat voicechat-mcp
```

*(For a remote LAN laptop, replace `127.0.0.1` with `http://<desktop-lan-ip>:8765` and add `-e VOICECHAT_API_KEY=your-secret-lan-token` if enabled.)*

### MCP Tools Exposed
- `converse(message, listen_for_reply=True, voice?, speed?, silence_ms?, timeout_s?)` — Speaks the reply via Kokoro-82M and waits patiently for your spoken response.
- `listen(silence_ms?, timeout_s?, max_duration_s?)` — Records from your mic with live transcription and returns your transcript.
- `speak(text, voice?, speed?)` — Speaks text aloud without waiting for a reply.
- `list_voices()` — Lists all built-in Kokoro-82M English voices (American & British, Female & Male) and current default.
- `set_voice(voice?, speed?, silence_ms?)` — Switches the default voice, speed, or silence pause on the fly (persisted to `~/.config/voicechat/preferences.json`). Supports blending like `bf_emma:67,bf_isabella:33`.
- `voice_status()` — Checks server connectivity, GPU status, local audio devices, and `/live` URL.

---

## Using From Another Laptop (e.g. Work Laptop) Over LAN

1. On the **GPU desktop**, optionally set a shared API key in `.env`:
   ```env
   VOICECHAT_API_KEY=your-secret-lan-token
   ```
   and ensure port `8765` is allowed on your local network firewall (e.g. `sudo ufw allow 8765/tcp`).
2. On your **laptop**, install PortAudio if needed (`sudo apt install -y libportaudio2` on Ubuntu/Debian, or `brew install portaudio` on macOS), clone this repo, and install **only** the lightweight client extra (no PyTorch or GPU needed):
   ```bash
   git clone https://github.com/slaweksystem/voicechat.git
   cd voicechat
   uv sync --python 3.12 --extra client
   ```
3. Point your MCP client (**Orca**, **Cursor**, or **Claude Code**) on the laptop to your desktop's LAN IP:
   - **Orca / Cursor (`mcp.json`):**
     ```json
     {
       "mcpServers": {
         "voicechat": {
           "command": "uv",
           "args": ["run", "--directory", "/path/to/voicechat", "voicechat-mcp"],
           "env": {
             "VOICECHAT_SERVER_URL": "http://192.168.1.XXX:8765",
             "VOICECHAT_API_KEY": "your-secret-lan-token"
           }
         }
       }
     }
     ```
   - **Claude Code:**
     ```bash
     claude mcp add --scope user voicechat \
       -e VOICECHAT_SERVER_URL=http://192.168.1.XXX:8765 \
       -e VOICECHAT_API_KEY=your-secret-lan-token \
       -- uv run --directory /path/to/voicechat voicechat-mcp
     ```
