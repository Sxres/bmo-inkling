from __future__ import annotations

import math
import re

import numpy as np
import numpy.typing as npt
from scipy import signal  # pyright: ignore[reportMissingTypeStubs]

FloatArray = npt.NDArray[np.float32]


# Only applied to text sent into TTS so captions still show "BMO".
_TTS_PRONUNCIATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bBMO's\b", re.IGNORECASE), "Beemo's"),
    (re.compile(r"\bBMO\b", re.IGNORECASE), "Beemo"),
    (re.compile(r"\bOoo\b"), "Ooh"),
    (re.compile(r"\bNeptr\b", re.IGNORECASE), "Nepter"),
)


def normalize_text_for_tts(text: str) -> str:
    out = text
    for pattern, repl in _TTS_PRONUNCIATIONS:
        out = pattern.sub(repl, out)
    return out


def normalize_peak(audio: FloatArray, target_peak: float = 0.36) -> FloatArray:
    if audio.size == 0:
        return audio.astype(np.float32, copy=False)
    peak = float(np.max(np.abs(audio)))  # pyright: ignore[reportAny]
    if peak < 1e-6:
        return audio.astype(np.float32, copy=False)
    return (audio * np.float32(target_peak / peak)).astype(np.float32)


# Stateful speaker filter (bandpass, metallic comb, presence peak, soft saturation).
class StreamingBmoSpeakerFX:
    def __init__(
        self,
        sample_rate: int,
        wet: float = 0.85,
        output_gain: float = 0.42,
    ) -> None:
        self.sample_rate: int = sample_rate
        self.wet: float = wet
        self.output_gain: float = output_gain

        nyq = sample_rate * 0.5
        low_cut = min(310.0 / nyq, 0.45)
        high_cut = min(5200.0 / nyq, 0.95)
        self._sos_bp: object = signal.butter(  # pyright: ignore[reportUnknownMemberType]
            2, [low_cut, high_cut], btype="bandpass", output="sos"
        )
        self._zi_bp: object = signal.sosfilt_zi(self._sos_bp) * 0.0  # pyright: ignore[reportUnknownMemberType]

        # Short comb resonator (4.3ms + 2.6ms tap) for hollow console-speaker timbre.
        delay_main = max(16, round(sample_rate * 0.0043))
        delay_tap = max(8, round(sample_rate * 0.0026))
        comb_fb = 0.42
        b_comb = np.zeros(delay_main + 1, dtype=np.float64)
        b_comb[0] = 1.0 - comb_fb
        b_comb[delay_tap] = 0.24 * (1.0 - comb_fb)
        a_comb = np.zeros(delay_main + 1, dtype=np.float64)
        a_comb[0] = 1.0
        a_comb[delay_main] = -comb_fb
        self._b_comb: object = b_comb
        self._a_comb: object = a_comb
        self._zi_comb: object = np.zeros(delay_main, dtype=np.float64)

        presence_center = min(1850.0 / nyq, 0.85)
        b_peak, a_peak = signal.iirpeak(presence_center, Q=1.8)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        self._b_peak: object = b_peak
        self._a_peak: object = a_peak
        self._zi_peak: object = signal.lfilter_zi(b_peak, a_peak) * 0.0  # pyright: ignore[reportUnknownMemberType]

        self._drive: float = 1.8
        self._drive_denom: float = math.tanh(self._drive)
        self._quant_levels: float = 140.0

    def process_chunk(self, chunk: FloatArray, retro_fx: bool = True) -> FloatArray:
        dry: FloatArray = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if dry.size == 0:
            return dry

        if not retro_fx or self.sample_rate < 8000:
            out = np.clip(dry * np.float32(self.output_gain), -0.95, 0.95)
            return out.astype(np.float32)

        filtered_raw, self._zi_bp = signal.sosfilt(  # pyright: ignore[reportUnknownMemberType, reportAny]
            self._sos_bp, dry, zi=self._zi_bp
        )
        filtered: FloatArray = np.asarray(
            filtered_raw,  # pyright: ignore[reportAny]
            dtype=np.float32,
        )

        comb_raw, self._zi_comb = signal.lfilter(  # pyright: ignore[reportUnknownMemberType, reportAny]
            self._b_comb, self._a_comb, filtered, zi=self._zi_comb
        )
        comb: FloatArray = np.asarray(
            comb_raw,  # pyright: ignore[reportAny]
            dtype=np.float32,
        )
        robotic: FloatArray = (
            np.float32(0.45) * filtered + np.float32(0.55) * comb
        ).astype(np.float32)

        presence_raw, self._zi_peak = signal.lfilter(  # pyright: ignore[reportUnknownMemberType, reportAny]
            self._b_peak, self._a_peak, robotic, zi=self._zi_peak
        )
        presence: FloatArray = np.asarray(
            presence_raw,  # pyright: ignore[reportAny]
            dtype=np.float32,
        )

        shaped: FloatArray = (robotic + np.float32(0.24) * presence).astype(np.float32)

        # Subtle quantization blend before soft clipping.
        quantized: FloatArray = (
            np.round(shaped * np.float32(self._quant_levels))
            / np.float32(self._quant_levels)
        ).astype(np.float32)
        crisp: FloatArray = (
            np.float32(0.78) * shaped + np.float32(0.22) * quantized
        ).astype(np.float32)

        warm: FloatArray = (
            np.tanh(crisp * np.float32(self._drive)) / np.float32(self._drive_denom)
        ).astype(np.float32)
        blended: FloatArray = (
            np.float32(1.0 - self.wet) * dry + np.float32(self.wet) * warm
        ).astype(np.float32)
        scaled = np.clip(blended * np.float32(self.output_gain), -0.95, 0.95)
        return scaled.astype(np.float32)


def float32_to_pcm16_bytes(audio: FloatArray) -> bytes:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    return pcm16.tobytes()


def apply_bmo_speaker_fx(
    audio: FloatArray,
    sample_rate: int,
    wet: float = 0.55,
) -> FloatArray:
    fx = StreamingBmoSpeakerFX(sample_rate=sample_rate, wet=wet, output_gain=1.0)
    return normalize_peak(fx.process_chunk(audio, retro_fx=True))
