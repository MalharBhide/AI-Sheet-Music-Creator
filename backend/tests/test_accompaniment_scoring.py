"""Tests for accompaniment scoring alternatives (Phase 3).

Verifies that:
- All scoring modes are accessible via the ACCOMPANIMENT_SCORING_MODES constant.
- The default scoring produces the same results as before (regression).
- Each alternative mode is callable without error.
- The scoring function _accompaniment_score returns non-negative values.
- Adversarial cases are measured correctly (documented findings, not pass/fail).
"""

import pretty_midi
import pytest

from app.services.audio_analysis import (
    ACCOMPANIMENT_SCORING_MODES,
    _accompaniment_score,
    reduce_accompaniment,
)


def n(pitch, start=0.0, end=1.0, velocity=80):
    return pretty_midi.Note(velocity=velocity, pitch=pitch, start=start, end=end)


# ---------------------------------------------------------------------------
# ACCOMPANIMENT_SCORING_MODES constant
# ---------------------------------------------------------------------------

def test_all_scoring_modes_accessible():
    assert 'duration_x_velocity' in ACCOMPANIMENT_SCORING_MODES
    assert 'velocity' in ACCOMPANIMENT_SCORING_MODES
    assert 'capped_duration_x_velocity' in ACCOMPANIMENT_SCORING_MODES
    assert 'harmonic_weighted' in ACCOMPANIMENT_SCORING_MODES


# ---------------------------------------------------------------------------
# _accompaniment_score helper
# ---------------------------------------------------------------------------

def test_duration_x_velocity_score():
    item = n(60, start=0, end=2, velocity=80)
    score = _accompaniment_score(item, [], 'duration_x_velocity')
    assert score == pytest.approx(2.0 * 80)


def test_velocity_only_score():
    item = n(60, start=0, end=2, velocity=80)
    score = _accompaniment_score(item, [], 'velocity')
    assert score == pytest.approx(80.0)


def test_capped_score_caps_at_2_seconds():
    short = n(60, start=0, end=1, velocity=80)
    long = n(60, start=0, end=10, velocity=80)  # duration > cap
    score_short = _accompaniment_score(short, [], 'capped_duration_x_velocity')
    score_long = _accompaniment_score(long, [], 'capped_duration_x_velocity')
    assert score_short == pytest.approx(1.0 * 80)
    assert score_long == pytest.approx(2.0 * 80)  # capped at 2s


def test_harmonic_weighted_adds_bonus_for_simultaneous():
    item = n(60, start=0, end=1, velocity=80)
    others = [n(64, start=0, end=1, velocity=80), n(67, start=0, end=1, velocity=80)]
    score_alone = _accompaniment_score(item, [], 'harmonic_weighted')
    score_with_chord = _accompaniment_score(item, [item] + others, 'harmonic_weighted')
    assert score_with_chord > score_alone  # chord bonus applies


def test_all_scores_non_negative():
    item = n(60, start=0, end=1, velocity=80)
    for mode in ACCOMPANIMENT_SCORING_MODES:
        score = _accompaniment_score(item, [], mode)
        assert score >= 0, f"Score for mode {mode} should be non-negative, got {score}"


# ---------------------------------------------------------------------------
# reduce_accompaniment — default mode regression
# ---------------------------------------------------------------------------

def test_default_scoring_unchanged():
    """The default scoring mode produces the same result as before the change."""
    melody = [n(72, 0, 2, 90)]
    cands = [n(48, 0, 2, 70), n(55, 0, 2, 65), n(52, 0, 2, 110)]
    # Default call (no scoring argument)
    result_default = reduce_accompaniment(list(cands), detail='balanced', melody=melody)
    # Explicit duration_x_velocity
    result_explicit = reduce_accompaniment(list(cands), detail='balanced', melody=melody,
                                           scoring='duration_x_velocity')
    assert [(r.pitch, r.start, r.end) for r in result_default] == \
           [(r.pitch, r.start, r.end) for r in result_explicit]


def test_all_modes_callable():
    """All scoring modes accept calls without raising."""
    melody = [n(72, 0, 2, 90)]
    cands = [n(48, 0, 2, 70), n(55, 0, 2, 65)]
    for mode in ACCOMPANIMENT_SCORING_MODES:
        result = reduce_accompaniment(list(cands), detail='balanced',
                                      melody=melody, scoring=mode)
        assert isinstance(result, list), f"Mode {mode} should return a list"


# ---------------------------------------------------------------------------
# Documented Phase 3 findings (measured, not asserting improvement)
# ---------------------------------------------------------------------------

def test_loud_incorrect_tone_finding():
    """Document: all scoring modes keep the loud false detection (vel 110) over
    genuine quieter note (vel 65) in a 2-voice limit scenario.

    This is a known limitation: scoring by velocity or duration × velocity
    cannot distinguish a false detection with high acoustic energy from a
    genuine note with similar characteristics. Fixing this requires either
    harmonic evidence or detector confidence scores.
    """
    melody = [n(72, 0, 2, 90)]
    # Reference: 48 (vel 70) + 55 (vel 65). False: 52 (vel 110).
    cands = [n(48, 0, 2, 70), n(55, 0, 2, 65), n(52, 0, 2, 110)]
    for mode in ACCOMPANIMENT_SCORING_MODES:
        result = reduce_accompaniment(list(cands), detail='balanced', melody=melody,
                                      scoring=mode)
        pitches = sorted(r.pitch for r in result)
        # Document the actual behavior (all modes keep 52, not 55)
        assert 52 in pitches, (
            f"Mode {mode}: expected loud false detection (52) to be kept "
            f"(velocity=110 dominates over vel=65); got {pitches}"
        )


def test_chord_transitions_fully_preserved():
    """Chord transitions with correct input and voice count ≤ limit are fully preserved."""
    melody = [n(72, 0, 2, 90)]
    cands = []
    for i, (p1, p2) in enumerate([(48, 55), (50, 57)]):
        cands.extend([n(p1, i * 0.5, (i + 1) * 0.5, 75), n(p2, i * 0.5, (i + 1) * 0.5, 70)])
    for mode in ACCOMPANIMENT_SCORING_MODES:
        result = reduce_accompaniment(list(cands), detail='balanced', melody=melody,
                                      scoring=mode)
        assert len(result) == len(cands), (
            f"Mode {mode}: chord transitions with ≤ voice limit should all survive; "
            f"got {len(result)} of {len(cands)}"
        )
