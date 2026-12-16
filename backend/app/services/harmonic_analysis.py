"""Chromagram-based harmonic analysis for chord-tone filtering.

Loads cleanly without GPU.  Analyses a 20-second file in <5 seconds on CPU.
Works on mono 22050 Hz WAVs (the pipeline's normalised format) as well as on
stereo 44100 Hz files (the full-mix source audio used for richest harmonic signal).

No neural network is loaded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np


# ---------------------------------------------------------------------------
# Chord templates (12-element chroma vectors, root = index 0)
# ---------------------------------------------------------------------------

def _build_templates() -> dict[str, np.ndarray]:
    """Return normalised L1 chroma templates keyed by quality string."""
    raw: dict[str, list[float]] = {
        'major':    [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0],  # 1  3  5
        'minor':    [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],  # 1  b3 5
        'dom7':     [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],  # 1  3  5  b7
        'maj7':     [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1],  # 1  3  5  7
        'min7':     [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0],  # 1  b3 5  b7
        'dim':      [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],  # 1  b3 b5
        'sus2':     [1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 1  2  5
        'sus4':     [1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],  # 1  4  5
    }
    templates = {}
    for name, pattern in raw.items():
        vec = np.array(pattern, dtype=float)
        templates[name] = vec / vec.sum()
    return templates


_TEMPLATES = _build_templates()
_QUALITY_NAMES = list(_TEMPLATES.keys())
_TEMPLATE_MATRIX = np.stack([_TEMPLATES[q] for q in _QUALITY_NAMES])  # (Q, 12)


# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------

class ChordEstimate(NamedTuple):
    root: int         # MIDI pitch class 0–11 (0 = C)
    quality: str      # one of _QUALITY_NAMES or 'no_chord'
    confidence: float # cosine similarity in [0, 1]
    start: float      # seconds
    end: float        # seconds

    @property
    def chord_tones(self) -> frozenset[int]:
        """Return the set of pitch classes belonging to this chord."""
        if self.quality == 'no_chord':
            return frozenset()
        template = _TEMPLATES[self.quality]
        return frozenset(
            (self.root + offset) % 12
            for offset, weight in enumerate(template)
            if weight > 0
        )


# ---------------------------------------------------------------------------
# HarmonicAnalyzer
# ---------------------------------------------------------------------------

class HarmonicAnalyzer:
    """Beat-synchronous chromagram chord estimator.

    Parameters
    ----------
    source : Path | str | tuple[np.ndarray, int]
        WAV file path, or a (samples, samplerate) tuple.
    confidence_threshold : float
        Minimum cosine similarity to emit a named chord (otherwise 'no_chord').
    """

    def __init__(
        self,
        source: Path | str | tuple[np.ndarray, int],
        *,
        confidence_threshold: float = 0.55,
    ) -> None:
        self._threshold = confidence_threshold
        self._chords: list[ChordEstimate] = []
        self._analysed = False

        if isinstance(source, (str, Path)):
            import soundfile as sf
            samples, sr = sf.read(str(source), dtype='float32')
        else:
            samples, sr = source

        if samples.ndim == 2:
            samples = samples.mean(axis=1)

        self._samples = samples.astype(np.float32)
        self._sr = int(sr)
        self._duration = len(self._samples) / self._sr

        self._analyse()

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    def _analyse(self) -> None:
        """Compute beat-synchronous chromagram and run template matching."""
        import librosa

        y = self._samples
        sr = self._sr

        # Resample to 22050 if needed (keeps librosa fast on 44100 input).
        if sr != 22050:
            y = librosa.resample(y, orig_sr=sr, target_sr=22050)
            sr = 22050

        hop = 512  # ~23 ms at 22050 Hz

        # Beat tracking to get a synchronisation grid.  Fall back to a fixed
        # grid of quarter-second windows if beat tracking returns fewer than 2 beats.
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop,
                                                      units='frames')
        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
        if len(beat_times) < 2:
            # Fixed 0.25 s windows
            step = 0.25
            beat_times = np.arange(0, self._duration + step, step)

        # CQT-based chromagram for better low-note resolution.
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, bins_per_octave=36)
        # shape: (12, T)

        # Beat-synchronous aggregation: median per beat window (robust to bleed).
        n_frames = chroma.shape[1]
        frame_times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)

        chords: list[ChordEstimate] = []
        boundaries = np.concatenate([beat_times, [self._duration]])
        for i in range(len(boundaries) - 1):
            t_start = float(boundaries[i])
            t_end = float(boundaries[i + 1])
            # Select frames within [t_start, t_end)
            mask = (frame_times >= t_start) & (frame_times < t_end)
            if not mask.any():
                # No frames — emit no_chord
                chords.append(ChordEstimate(0, 'no_chord', 0.0, t_start, t_end))
                continue
            window_chroma = np.median(chroma[:, mask], axis=1)  # (12,)
            norm = np.linalg.norm(window_chroma)
            if norm < 1e-6:
                chords.append(ChordEstimate(0, 'no_chord', 0.0, t_start, t_end))
                continue
            window_chroma = window_chroma / norm

            # Try all 12 roots × all qualities.
            best_root, best_q, best_sim = 0, 'no_chord', 0.0
            for root in range(12):
                # Rotate chroma so root is at index 0.
                rotated = np.roll(window_chroma, -root)
                sims = _TEMPLATE_MATRIX @ rotated  # (Q,) dot products (== cosine since both normalised)
                q_idx = int(np.argmax(sims))
                sim = float(sims[q_idx])
                if sim > best_sim:
                    best_sim = sim
                    best_root = root
                    best_q = _QUALITY_NAMES[q_idx]

            if best_sim < self._threshold:
                chords.append(ChordEstimate(0, 'no_chord', best_sim, t_start, t_end))
            else:
                chords.append(ChordEstimate(best_root, best_q, best_sim, t_start, t_end))

        self._chords = chords
        self._analysed = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def estimate_chords(self, onset_times: list[float] | None = None) -> list[ChordEstimate]:
        """Return the full list of ChordEstimates, one per beat window.

        If onset_times is provided, return only the windows that contain at
        least one onset (useful for reducing the result for downstream use).
        """
        if onset_times is None:
            return list(self._chords)
        onsets = sorted(onset_times)
        result = []
        for chord in self._chords:
            # Include this window if any onset falls in [start, end).
            lo = _bisect_left_float(onsets, chord.start)
            hi = _bisect_left_float(onsets, chord.end)
            if lo < hi:
                result.append(chord)
        return result

    def chord_at(self, time_s: float) -> ChordEstimate | None:
        """Return the ChordEstimate active at time_s, or None if out of range."""
        if not self._chords:
            return None
        # Binary search over start times.
        lo, hi = 0, len(self._chords)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._chords[mid].start <= time_s:
                lo = mid + 1
            else:
                hi = mid
        idx = lo - 1
        if idx < 0:
            return self._chords[0]
        chord = self._chords[idx]
        if chord.start <= time_s < chord.end:
            return chord
        # time_s is after the last window's end — return the last chord anyway.
        return self._chords[-1]

    def is_chord_tone(self, pitch_midi: int, time_s: float,
                      tolerance_s: float = 0.1) -> bool:
        """Return True if pitch_midi is a member of the estimated chord at time_s.

        Checks the window containing time_s and ±tolerance_s neighbours so that
        notes near a beat boundary are tested against both adjacent chords.
        A pitch is a chord tone if it appears in ANY of the queried windows.
        Returns False for 'no_chord' windows.
        """
        pitch_class = pitch_midi % 12
        for t in (time_s, time_s - tolerance_s, time_s + tolerance_s):
            chord = self.chord_at(t)
            if chord is not None and pitch_class in chord.chord_tones:
                return True
        return False


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _bisect_left_float(lst: list[float], value: float) -> int:
    """bisect_left for a plain sorted list of floats."""
    lo, hi = 0, len(lst)
    while lo < hi:
        mid = (lo + hi) // 2
        if lst[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    return lo
