"""Live streaming Speech-to-Text engine using faster-whisper + Silero VAD."""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
from pathlib import Path

import numpy as np
import torch

from voicechat.protocol import STT_SAMPLE_RATE

logger = logging.getLogger(__name__)


def _preload_nvidia_shared_libs() -> None:
    """Preload pip-installed NVIDIA cuBLAS/cuDNN libraries so CTranslate2 finds them without system CUDA."""
    site_packages_dirs = [Path(p) for p in sys.path if "site-packages" in p]
    lib_patterns = ("libcudnn*.so*", "libcublas*.so*", "libcublasLt*.so*")
    loaded: set[str] = set()

    for sp in site_packages_dirs:
        nvidia_root = sp / "nvidia"
        if not nvidia_root.exists():
            continue
        for pattern in lib_patterns:
            for lib_path in sorted(nvidia_root.glob(f"*/lib/{pattern}")):
                if lib_path.name in loaded or not lib_path.is_file():
                    continue
                try:
                    ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
                    loaded.add(lib_path.name)
                except OSError:
                    pass


class WhisperSTTEngine:
    """GPU faster-whisper engine with fast partial decoding and accurate final decoding."""

    def __init__(
        self,
        model_name: str = "large-v3-turbo",
        device: str = "cuda",
        compute_type: str = "float16",
        language: str = "en",
    ) -> None:
        self.model_name = model_name
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.compute_type = compute_type if self.device == "cuda" else "int8"
        self.language = language
        self._model = None
        self._lock = threading.Lock()

    def load(self) -> None:
        _preload_nvidia_shared_libs()
        from faster_whisper import WhisperModel

        logger.info(
            "Loading faster-whisper model=%s device=%s compute_type=%s...",
            self.model_name,
            self.device,
            self.compute_type,
        )
        self._model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
        )
        logger.info("faster-whisper ready.")

    def transcribe(self, audio_float32: np.ndarray, *, final: bool = True) -> str:
        """Transcribe 16 kHz mono float32 audio. Uses greedy decode for partials, beam search for finals."""
        if self._model is None:
            raise RuntimeError("WhisperSTTEngine has not been loaded.")
        if audio_float32.size < int(STT_SAMPLE_RATE * 0.15):
            return ""

        with self._lock:
            segments, _info = self._model.transcribe(
                audio_float32,
                language=self.language or None,
                beam_size=5 if final else 1,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=False,
                without_timestamps=True,
                no_speech_threshold=0.6,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            return text


class SileroVADSession:
    """Per-connection Silero VAD frame evaluator (512 samples = 32 ms @ 16 kHz)."""

    def __init__(self, threshold: float = 0.5) -> None:
        from silero_vad import load_silero_vad

        self.threshold = threshold
        self._model = load_silero_vad(onnx=False)
        self._model.reset_states()

    def speech_probability(self, pcm16_bytes: bytes) -> float:
        audio_i16 = np.frombuffer(pcm16_bytes, dtype="<i2")
        audio_f32 = audio_i16.astype(np.float32) / 32768.0
        tensor = torch.from_numpy(audio_f32)
        with torch.no_grad():
            prob = self._model(tensor, STT_SAMPLE_RATE).item()
        return float(prob)

    def is_speech(self, pcm16_bytes: bytes) -> bool:
        return self.speech_probability(pcm16_bytes) >= self.threshold
