from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, Protocol, cast

import numpy as np
import numpy.typing as npt
import torch

from bmo_app.audio_fx import (
    StreamingBmoSpeakerFX,
    float32_to_pcm16_bytes,
    normalize_text_for_tts,
)

CLONE_MODEL_FAST = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
CLONE_MODEL_HQ = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ACTIVE_VOICE_JSON = PROJECT_ROOT / "voices" / "active_bmo_voice.json"
DEFAULT_REF_WAV = PROJECT_ROOT / "voices" / "bmo_combined_clean.wav"
DEFAULT_REF_TEXT = (
    "Your head on my body isn't boring, it's weird. "
    + "If this were a real attack, you would be dead."
)


class _FasterQwenTTSLike(Protocol):
    def generate_voice_clone(
        self,
        text: str,
        language: str,
        ref_audio: str | Path | None = None,
        ref_text: str = "",
        max_new_tokens: int = 2048,
        xvec_only: bool = False,
        non_streaming_mode: bool | None = None,
    ) -> tuple[list[npt.NDArray[np.float32]], int]: ...

    def generate_voice_clone_streaming(
        self,
        text: str,
        language: str,
        ref_audio: str | Path | None = None,
        ref_text: str = "",
        max_new_tokens: int = 2048,
        chunk_size: int = 6,
        temperature: float = 0.45,
        top_k: int = 20,
        top_p: float = 0.85,
        repetition_penalty: float = 1.05,
        xvec_only: bool = False,
        non_streaming_mode: bool | None = False,
    ) -> Iterator[tuple[npt.NDArray[np.float32], int, dict[str, object]]]: ...


# Prefer local HF cache snapshot when present to skip hub requests.
def _find_cached_snapshot(model_id: str) -> str:
    cache_name = "models--" + model_id.replace("/", "--")
    snaps_dir = (
        Path.home() / ".cache" / "huggingface" / "hub" / cache_name / "snapshots"
    )
    if snaps_dir.is_dir():
        snaps = sorted(p for p in snaps_dir.iterdir() if p.is_dir())
        if snaps:
            return str(snaps[-1])
    return model_id


class BmoVoiceEngine:
    def __init__(
        self,
        model_size: Literal["0.6B", "1.7B"] = "0.6B",
        voice_mode: Literal["icl", "xvec"] = "icl",
        ref_audio: Path | None = None,
        ref_text: str | None = None,
        chunk_size: int = 6,
    ) -> None:
        self.model_size: Literal["0.6B", "1.7B"] = model_size
        self.voice_mode: Literal["icl", "xvec"] = voice_mode
        self.xvec_only: bool = voice_mode == "xvec"
        self.model_id: str = (
            CLONE_MODEL_HQ if model_size == "1.7B" else CLONE_MODEL_FAST
        )
        self.chunk_size: int = chunk_size
        resolved_audio, resolved_text = self._resolve_reference(ref_audio, ref_text)
        self.ref_audio: Path = resolved_audio
        self.ref_text: str = normalize_text_for_tts(resolved_text)
        self._model: _FasterQwenTTSLike | None = None

    @staticmethod
    def _resolve_reference(
        ref_audio: Path | None, ref_text: str | None
    ) -> tuple[Path, str]:
        if ref_audio is not None:
            return ref_audio, ref_text or DEFAULT_REF_TEXT
        if ACTIVE_VOICE_JSON.exists():
            data = cast(
                dict[object, object],
                json.loads(ACTIVE_VOICE_JSON.read_text(encoding="utf-8")),
            )
            saved_audio = data.get("ref_audio")
            saved_text = data.get("ref_text")
            if (
                isinstance(saved_audio, str)
                and Path(saved_audio).exists()
                and isinstance(saved_text, str)
                and saved_text.strip()
            ):
                return Path(saved_audio), saved_text
        return DEFAULT_REF_WAV, DEFAULT_REF_TEXT

    def load(self) -> None:
        if not self.ref_audio.exists():
            raise FileNotFoundError(
                f"Reference audio missing at {self.ref_audio}. "
                + "Pass --ref-audio pointing to a clean BMO .wav file."
            )

        from faster_qwen3_tts import FasterQwen3TTS  # pyright: ignore[reportMissingTypeStubs]

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model_source = _find_cached_snapshot(self.model_id)

        print(f"[Voice] Loading FasterQwen3TTS ({self.model_size}) on {device}...")
        t0 = time.perf_counter()
        raw_model = FasterQwen3TTS.from_pretrained(
            model_source,
            device=device,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        self._model = cast(_FasterQwenTTSLike, cast(object, raw_model))

        # Warm up CUDA graphs and cache the voice prompt before the first request.
        print(f"[Voice] Warming up CUDA graphs (mode={self.voice_mode})...")
        with torch.inference_mode():
            _ = self._model.generate_voice_clone(
                text="Hi!",
                language="English",
                ref_audio=str(self.ref_audio),
                ref_text=self.ref_text,
                max_new_tokens=48,
                xvec_only=self.xvec_only,
                non_streaming_mode=False,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print(
            f"[Voice] Ready in {time.perf_counter() - t0:.1f}s "
            + f"(model={self.model_size}, mode={self.voice_mode}, "
            + f"chunk_size={self.chunk_size}, ref={self.ref_audio.name})"
        )

    def stream_pcm_chunks(
        self,
        text: str,
        retro_fx: bool = True,
    ) -> Iterator[tuple[bytes, int, float]]:
        if self._model is None:
            raise RuntimeError("BmoVoiceEngine.load() must be called first.")

        spoken_text = normalize_text_for_tts(text)
        # Cap output length (~12 codec tokens/sec) to prevent runaway EOS loops.
        max_tokens = min(360, max(64, int(len(spoken_text) * 2.8)))
        fx: StreamingBmoSpeakerFX | None = None

        with torch.inference_mode():
            for raw_chunk, sr, _meta in self._model.generate_voice_clone_streaming(
                text=spoken_text,
                language="English",
                ref_audio=str(self.ref_audio),
                ref_text=self.ref_text,
                max_new_tokens=max_tokens,
                chunk_size=self.chunk_size,
                temperature=0.52,
                top_k=28,
                top_p=0.88,
                repetition_penalty=1.05,
                xvec_only=self.xvec_only,
                non_streaming_mode=False,
            ):
                arr = np.asarray(raw_chunk, dtype=np.float32).reshape(-1)
                if arr.size == 0:
                    continue
                if fx is None:
                    fx = StreamingBmoSpeakerFX(sample_rate=sr)
                processed = fx.process_chunk(arr, retro_fx=retro_fx)
                yield float32_to_pcm16_bytes(processed), sr, len(processed) / float(sr)
