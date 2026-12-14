# Voicechat TODO

## Custom & Iron Man Voices (J.A.R.V.I.S. / F.R.I.D.A.Y.)

- [ ] **Test Kokoro-82M voice blends**
  - F.R.I.D.A.Y.-style (British female; note Kokoro has no native Irish accent):
    - `bf_emma:67,bf_isabella:33` (recommended — crisp & stable)
    - `bf_isabella:67,bf_alice:33` (cooler / sharper HUD AI)
  - J.A.R.V.I.S.-style (British male):
    - `bm_george:50,bm_fable:50` (balanced butler AI)
    - `bm_george:67,bm_daniel:33` (crisp / technical AI)
    - `bm_george:67,bm_lewis:33` (modern / lighter AI)

- [ ] **Custom Kokoro `.pt` voicepack support**
  - Add support in `src/voicechat/server/tts.py` for loading custom `.pt` voicepack tensors from a local directory (e.g. `~/.config/voicechat/voices/`).
  - Evaluate **Inno Clone-Tuner** (`remsky/inno-kokoro`) or **KVoiceWalk** (`RobViren/kvoicewalk`) to generate custom Kokoro `.pt` voicepacks from short reference clips while keeping Kokoro's low latency.

- [ ] **Pluggable zero-shot voice cloning TTS backend (exact character/accent cloning)**
  - Abstract the TTS engine behind a backend interface so Kokoro-82M stays the ultra-fast default while allowing optional voice-cloning engines on the RTX GPU:
    - **Qwen3-TTS** (`0.6B` / `1.7B`, Apache 2.0): ~3s zero-shot cloning, ~97ms streaming latency, ~4–8 GB VRAM, supports style/emotion prompting.
    - **Kyutai Pocket TTS** (MIT): ~5s zero-shot cloning, exportable `.safetensors` voice embeddings, <1 GB VRAM, ~200ms streaming TTFA.
    - **VoxCPM2** (`2B`, Apache 2.0) or **ZONOS3-Mini** (Apache 2.0): alternative zero-shot cloning backends with high fidelity / multilingual support.
