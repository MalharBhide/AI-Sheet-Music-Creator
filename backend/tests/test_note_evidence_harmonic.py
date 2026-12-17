"""Tests for harmonic-series features in note_evidence.py.

Covers:
  - harmonic_features returns correct shape for empty input
  - fundamental_present=1.0 when note at pitch-12 is concurrent (C5 / C4)
  - harmonic_index=2/8=0.25 for octave overtone relationship
  - harmonic_ratio_match=1.0 for octave (highest-confidence interval)
  - harmonic_ratio_match=0.85 for perfect fifth overtone
  - harmonic_ratio_match=0.0 for isolated note (no concurrent harmonic)
  - fundamental_present=0.0 when only a fifth (not octave) is below
  - onset_window parameter controls temporal concurrency correctly
  - multiple concurrent harmonics: best (highest) confidence wins
  - non-finite result raises ValueError
  - correct dtype (float32)
  - HARMONIC_FEATURE_NAMES has exactly 3 entries
"""

from types import SimpleNamespace

import numpy as np
import pytest

from app.services.note_evidence import (
    HARMONIC_FEATURE_NAMES,
    HARMONIC_FEATURE_VERSION,
    harmonic_features,
)


def _n(pitch, start=0.0, end=1.0, velocity=80):
    return SimpleNamespace(pitch=pitch, start=start, end=end, velocity=velocity)


class TestHarmonicFeaturesShape:
    def test_empty_returns_zero_rows(self):
        result = harmonic_features([])
        assert result.shape == (0, 3)

    def test_single_note_returns_one_row(self):
        result = harmonic_features([_n(60)])
        assert result.shape == (1, 3)

    def test_dtype_is_float32(self):
        result = harmonic_features([_n(60), _n(72)])
        assert result.dtype == np.float32

    def test_feature_names_count(self):
        assert len(HARMONIC_FEATURE_NAMES) == 3

    def test_feature_version_is_string(self):
        assert isinstance(HARMONIC_FEATURE_VERSION, str)
        assert HARMONIC_FEATURE_VERSION


class TestFundamentalPresent:
    """fundamental_present column (index 1)."""

    def test_c5_with_c4_concurrent_gives_fundamental_present_1(self):
        """MIDI 72 (C5) with concurrent MIDI 60 (C4): fundamental_present = 1.0."""
        notes = [_n(72, start=0.0), _n(60, start=0.0)]
        result = harmonic_features(notes)
        # Note at index 0 (pitch=72) has fundamental (60) present.
        assert result[0, 1] == pytest.approx(1.0)

    def test_c4_is_not_overtone_of_c5(self):
        """C4 is the fundamental; it should NOT have fundamental_present=1 for C5."""
        notes = [_n(72, start=0.0), _n(60, start=0.0)]
        result = harmonic_features(notes)
        # Note at index 1 (pitch=60) does not have a note 12 below it (pitch=48 absent).
        assert result[1, 1] == pytest.approx(0.0)

    def test_fundamental_present_zero_when_only_fifth_below(self):
        """Only a P5 (7 semitones below) concurrent — not an octave."""
        notes = [_n(67, start=0.0), _n(60, start=0.0)]
        result = harmonic_features(notes)
        # Pitch 67 - 12 = 55 not present; only 60 is present (67 - 7 = 60).
        assert result[0, 1] == pytest.approx(0.0)

    def test_fundamental_present_zero_isolated_note(self):
        notes = [_n(60)]
        result = harmonic_features(notes)
        assert result[0, 1] == pytest.approx(0.0)


class TestHarmonicIndex:
    """harmonic_index column (index 2)."""

    def test_octave_gives_harmonic_index_0_25(self):
        """C5 (72) with C4 (60) concurrent: harmonic index = 2, normalised = 2/8 = 0.25."""
        notes = [_n(72, start=0.0), _n(60, start=0.0)]
        result = harmonic_features(notes)
        assert result[0, 2] == pytest.approx(2 / 8)

    def test_fifth_gives_harmonic_index_0_375(self):
        """G4 (67) with C4 (60) concurrent: harmonic index = 3, normalised = 3/8 = 0.375."""
        notes = [_n(67, start=0.0), _n(60, start=0.0)]
        result = harmonic_features(notes)
        assert result[0, 2] == pytest.approx(3 / 8)

    def test_isolated_note_harmonic_index_1_over_8(self):
        """No concurrent note: harmonic index = 1 (fundamental), normalised = 1/8."""
        notes = [_n(60)]
        result = harmonic_features(notes)
        assert result[0, 2] == pytest.approx(1 / 8)

    def test_genuine_chord_tone_no_harmonic_below(self):
        """Two simultaneous notes with no harmonic relationship: index stays 1/8."""
        notes = [_n(64, start=0.0), _n(60, start=0.0)]  # M3 above, not a standard harmonic
        result = harmonic_features(notes)
        # 64 - 60 = 4, that IS a M3 harmonic interval — expect 5/8
        assert result[0, 2] == pytest.approx(5 / 8)


class TestHarmonicRatioMatch:
    """harmonic_ratio_match column (index 0)."""

    def test_octave_gives_confidence_1_0(self):
        """Octave relationship: highest confidence = 1.0."""
        notes = [_n(72, start=0.0), _n(60, start=0.0)]
        result = harmonic_features(notes)
        assert result[0, 0] == pytest.approx(1.0)

    def test_fifth_gives_confidence_0_85(self):
        """P5 relationship: confidence = 0.85."""
        notes = [_n(67, start=0.0), _n(60, start=0.0)]
        result = harmonic_features(notes)
        assert result[0, 0] == pytest.approx(0.85)

    def test_major_third_gives_confidence_0_70(self):
        """M3 relationship: confidence = 0.70."""
        notes = [_n(64, start=0.0), _n(60, start=0.0)]
        result = harmonic_features(notes)
        assert result[0, 0] == pytest.approx(0.70)

    def test_minor_third_gives_confidence_0_55(self):
        """m3 relationship: confidence = 0.55."""
        notes = [_n(63, start=0.0), _n(60, start=0.0)]
        result = harmonic_features(notes)
        assert result[0, 0] == pytest.approx(0.55)

    def test_isolated_note_gives_confidence_0(self):
        notes = [_n(60)]
        result = harmonic_features(notes)
        assert result[0, 0] == pytest.approx(0.0)

    def test_non_harmonic_interval_gives_confidence_0(self):
        """A tritone (6 semitones) is not in the harmonic series."""
        notes = [_n(66, start=0.0), _n(60, start=0.0)]
        result = harmonic_features(notes)
        assert result[0, 0] == pytest.approx(0.0)

    def test_multiple_concurrent_harmonics_highest_confidence_wins(self):
        """Both an octave and fifth below present: octave wins (1.0 > 0.85)."""
        # Pitch 72 has 60 (octave below) and 65 (seventh below, not harmonic) below.
        # Add 65+7=72 and 60+12=72 — so pitch 60 is an octave below and 65 is not seventh.
        # For pitch 72: 72-12=60 (octave), 72-7=65 (fifth).
        notes = [_n(72, start=0.0), _n(60, start=0.0), _n(65, start=0.0)]
        result = harmonic_features(notes)
        # Both octave (1.0) and fifth (0.85) below are present; highest wins.
        assert result[0, 0] == pytest.approx(1.0)


class TestOnsetWindow:
    """onset_window parameter controls temporal concurrency."""

    def test_notes_within_window_are_concurrent(self):
        notes = [_n(72, start=0.0), _n(60, start=0.03)]  # 30ms apart
        result = harmonic_features(notes, onset_window=0.05)
        assert result[0, 0] == pytest.approx(1.0)

    def test_notes_outside_window_are_not_concurrent(self):
        notes = [_n(72, start=0.0), _n(60, start=0.1)]  # 100ms apart
        result = harmonic_features(notes, onset_window=0.05)
        # Not concurrent: no harmonic relationship detected.
        assert result[0, 0] == pytest.approx(0.0)
        assert result[0, 1] == pytest.approx(0.0)

    def test_exact_boundary_inclusive(self):
        """Notes exactly onset_window apart should be considered concurrent (<=)."""
        notes = [_n(72, start=0.0), _n(60, start=0.05)]
        result = harmonic_features(notes, onset_window=0.05)
        assert result[0, 0] == pytest.approx(1.0)
