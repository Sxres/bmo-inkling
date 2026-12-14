from __future__ import annotations

import io
import time
from typing import Protocol, cast

import librosa
import numpy as np
import numpy.typing as npt
import soundfile as sf  # pyright: ignore[reportMissingTypeStubs]
import torch


class _SegmentLike(Protocol):
    text: str


class _WhisperModelLike(Protocol):
    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        language: str = "en",
        vad_filter: bool = True,
    ) -> tuple[list[_SegmentLike], object]: ...


class BmoEars:
    def __init__(self, model_size: str = "base.en") -> None:
        self.model_size: str = model_size
        self._model: _WhisperModelLike | None = None

    def load(self) -> None:
        from faster_whisper import WhisperModel  # pyright: ignore[reportMissingTypeStubs]

        t0 = time.perf_counter()
        if torch.cuda.is_available():
            try:
                print(f"[Ears] Loading {self.model_size} on cuda (int8_float16)...")
                raw = WhisperModel(
                    self.model_size, device="cuda", compute_type="int8_float16"
                )
                model = cast(_WhisperModelLike, cast(object, raw))
                # Probe a short silent buffer so missing libcublas12 triggers CPU fallback.
                segs, _ = model.transcribe(
                    np.zeros(3200, dtype=np.float32), language="en", vad_filter=False
                )
                _ = list(segs)
                self._model = model
                print(f"[Ears] Ready on cuda in {time.perf_counter() - t0:.1f}s")
                return
            except RuntimeError as exc:
                print(f"[Ears] CUDA unavailable ({exc}), falling back to cpu int8")

        print(f"[Ears] Loading {self.model_size} on cpu (int8)...")
        raw_cpu = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        self._model = cast(_WhisperModelLike, cast(object, raw_cpu))
        print(f"[Ears] Ready on cpu in {time.perf_counter() - t0:.1f}s")

    def transcribe_wav(self, wav_bytes: bytes) -> tuple[str, float]:
        if self._model is None:
            self.load()
        assert self._model is not None

        t0 = time.perf_counter()
        audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        mono = np.asarray(
            audio.mean(axis=1) if audio.ndim > 1 else audio, dtype=np.float32
        )
        if sr != 16000:
            mono = np.asarray(
                librosa.resample(mono, orig_sr=sr, target_sr=16000), dtype=np.float32
            )

        segments, _info = self._model.transcribe(mono, language="en", vad_filter=True)
        transcript = " ".join(
            seg.text.strip() for seg in segments if seg.text.strip()
        ).strip()
        return transcript, time.perf_counter() - t0
