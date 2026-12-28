"""Lightweight self-audio gate: suppress microphone echo of speaker playback (numpy only)."""
from __future__ import annotations

import math
import time
from collections import deque

import numpy as np


def _rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x.astype(np.float32) ** 2)))


class SelfAudioGate:
    """Drop mic chunks that closely correlate with recent loopback (speaker) audio.

    The UI feeds loopback PCM through `feed_loopback`; `should_pass_mic` compares each mic chunk
    with the recent loopback ring (FFT cross-correlation over ~24 ms lag buckets) and suppresses
    chunks whose waveform is dominated by the playback echo. If the user talks over playback, the
    correlation drops and the mic chunk passes (no separate AEC required).
    """

    def __init__(
        self,
        *,
        sample_rate: int = 24000,
        ring_ms: int = 1500,
        min_loopback_rms: float = 180.0,
        corr_threshold: float = 0.55,
        override_level_ratio: float = 1.8,
        loopback_max_age_s: float = 0.6,
    ) -> None:
        self.sample_rate = sample_rate
        self.ring_samples = max(1, int(sample_rate * ring_ms / 1000))
        self.min_loopback_rms = float(min_loopback_rms)
        self.corr_threshold = float(corr_threshold)
        self.override_level_ratio = float(override_level_ratio)
        self.loopback_max_age_s = float(loopback_max_age_s)
        self._ref = np.zeros(self.ring_samples, dtype=np.float32)
        self._last_loopback = 0.0
        self._last_loopback_at = 0.0
        self._playback_peak = 0.0
        self._playback_peak_threshold = 0.05

    def reset(self) -> None:
        self._ref.fill(0.0)
        self._last_loopback = 0.0
        self._last_loopback_at = 0.0
        self._playback_peak = 0.0

    def feed_playback_peak(self, peak: float) -> None:
        """Record the Windows speaker peak meter (0..1); used when loopback PCM is unavailable."""
        try:
            value = max(0.0, min(1.0, float(peak)))
        except (TypeError, ValueError):
            value = 0.0
        self._playback_peak = max(value, self._playback_peak * 0.85)

    @property
    def playback_active(self) -> bool:
        return self._playback_peak >= self._playback_peak_threshold

    def feed_loopback(self, pcm: bytes) -> None:
        if not pcm:
            return
        arr = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype=np.int16).astype(np.float32)
        if arr.size == 0:
            return
        if arr.size >= self.ring_samples:
            self._ref[:] = arr[-self.ring_samples :]
        else:
            self._ref = np.concatenate([self._ref[arr.size :], arr])
        self._last_loopback = float(_rms(arr))
        self._last_loopback_at = time.monotonic()

    def should_pass_mic(self, pcm: bytes) -> bool:
        if not pcm:
            return True
        ref_stale = (
            self._last_loopback_at <= 0.0
            or (time.monotonic() - self._last_loopback_at) > self.loopback_max_age_s
        )
        if ref_stale or self._last_loopback < self.min_loopback_rms:
            # No fresh waveform reference: fall back to peak meter only when active.
            return not self.playback_active
        mic = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype=np.int16).astype(np.float32)
        if mic.size < 32:
            return True
        mic_rms = _rms(mic)
        if mic_rms < 20.0:
            return False  # quiet mic while speaker is clearly playing: drop residual echo/silence
        if mic_rms > self._last_loopback * self.override_level_ratio:
            return True  # much louder than playback: likely user speaking/overriding
        n = mic.size
        ref = self._ref
        # FFT cross-correlation of mic against the recent loopback ring; keep only lags >= 0.
        fft_len = 1 << int(math.ceil(math.log2(len(ref) + n)))
        corr = np.fft.irfft(np.fft.rfft(ref, fft_len) * np.conj(np.fft.rfft(mic, fft_len)), fft_len)
        # corr[k] = dot(ref[k:k+n], mic); valid k range 0..len(ref)-n
        valid = corr[: max(1, len(ref) - n + 1)]
        if valid.size == 0:
            return True
        peak = float(np.max(np.abs(valid)))
        prefix = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(ref.astype(np.float64) ** 2)])
        ref_energy_lag = prefix[n:] - prefix[: len(prefix) - n]
        denom = np.sqrt(np.maximum(1e-6, ref_energy_lag * float(np.sum(mic.astype(np.float64) ** 2))))
        norm_corr = float(np.max(np.abs(valid) / denom))
        return norm_corr < self.corr_threshold
