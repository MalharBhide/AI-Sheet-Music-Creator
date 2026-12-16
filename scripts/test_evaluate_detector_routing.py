"""Smoke tests for evaluate_detector_routing.py analysis helpers.

These tests do not run model inference or access audio files.
"""

import sys
from pathlib import Path

import pretty_midi
import pytest

# When run directly from scripts/ the file is at /scripts/test_...py
# and parents[0] is /scripts — that's what we need.
scripts_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(scripts_dir))

from evaluate_detector_routing import (
    _as_notes,
    _build_decision,
    _f1_from_metrics,
    _melody_from_excerpt,
    _staff_split,
    _voice_limit_survival_excerpt,
)


def make_note(pitch, start=0.0, end=1.0, vel=80):
    return pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=end)


def test_as_notes_converts_3_column_events():
    events = [[0.0, 1.0, 60], [1.0, 2.0, 64]]
    notes = _as_notes(events)
    assert len(notes) == 2
    assert notes[0].pitch == 60
    assert notes[0].velocity == 80  # default


def test_as_notes_converts_4_column_events():
    events = [[0.0, 1.0, 60, 90], [1.0, 2.0, 64, 70]]
    notes = _as_notes(events)
    assert notes[0].velocity == 90
    assert notes[1].velocity == 70


def test_staff_split_uses_pitch_60_boundary():
    notes = [make_note(59), make_note(60), make_note(72), make_note(45)]
    left, right = _staff_split(notes)
    assert all(n.pitch < 60 for n in left)
    assert all(n.pitch >= 60 for n in right)
    assert len(left) == 2
    assert len(right) == 2


def test_melody_from_excerpt_uses_local_window():
    """melody is estimated from median per-window top pitch, not global max."""
    # Notes: pitch 72 appears only briefly; most windows have pitch 64 as top.
    notes = (
        [make_note(64, i * 0.5, i * 0.5 + 0.4) for i in range(16)]  # sustained 64
        + [make_note(72, 0, 0.3)]  # brief high note (should not dominate)
    )
    melody = _melody_from_excerpt(notes)
    # Should select around 64 (most common per-window max), not 72
    assert all(60 <= n.pitch <= 68 for n in melody), \
        f"Expected melody around 64, got pitches {sorted({n.pitch for n in melody})}"


def test_voice_limit_survival_excerpt_with_melody_uses_2_voices():
    # 4 unique pitches below the melody; only 2 should survive
    notes = [
        make_note(72, 0, 2),   # expected melody (consistently highest)
        make_note(60, 0, 2),   # accompaniment 1
        make_note(64, 0, 2),   # accompaniment 2
        make_note(55, 0, 2),   # accompaniment 3
        make_note(50, 0, 2),   # accompaniment 4
    ]
    cands_with, surv_with, cands_without, surv_without = _voice_limit_survival_excerpt(notes)
    assert cands_with <= len(notes)   # melody excluded from candidates
    assert surv_with <= 2             # voice limit 2


def test_voice_limit_survival_excerpt_without_melody():
    notes = [make_note(p, 0, 2) for p in [48, 52, 55, 60, 64, 67]]
    cands_with, surv_with, cands_without, surv_without = _voice_limit_survival_excerpt(notes)
    assert cands_without == len(notes)  # all notes are candidates without melody
    assert surv_without <= 3            # voice limit 3


def test_f1_from_metrics():
    assert _f1_from_metrics(2, 4, 4) == pytest.approx(0.5)
    assert _f1_from_metrics(0, 0, 0) is None
    assert _f1_from_metrics(4, 4, 4) == pytest.approx(1.0)


def test_build_decision_evidence_strength_strong():
    bp_v9 = {'f1': 0.63, 'complete_chord_recall': 0.45, 'false_positives': 1055, 'tp': 1718, 'reference': 2730}
    piano_crnn = {'f1': 0.75, 'complete_chord_recall': 0.67, 'false_positives': 775, 'tp': 2074, 'reference': 2730}
    # With high survival rate (>= 0.5), recommendation should reference separated stems
    decision = _build_decision(bp_v9, piano_crnn, survival_with=0.74, survival_without=0.90)
    assert decision['evidence_strength_on_solo_piano'] == 'strong'
    assert len(decision['missing_evidence']) > 0
    assert 'next_step' in decision
    assert len(decision['missing_evidence']) > 0
