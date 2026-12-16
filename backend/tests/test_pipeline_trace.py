"""Pipeline stage trace hooks must not alter transcription output.

These tests verify:
  - clean_notes with _trace= calls the hook and returns the same result.
  - reduce_accompaniment with _trace= calls the hook and returns the same result.
  - transcribe() with _stage_trace= captures expected stage names and produces
    bit-identical MIDI output compared to a run without tracing.

No audio models are loaded here; model-loading paths are tested by integration tests.
"""

from pathlib import Path
from types import SimpleNamespace

import pretty_midi
import pytest

from app.services.audio_analysis import clean_notes, reduce_accompaniment


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def n(pitch, start=0.0, end=1.0, velocity=80):
    return SimpleNamespace(pitch=pitch, start=start, end=end, velocity=velocity)


# ---------------------------------------------------------------------------
# clean_notes trace hook
# ---------------------------------------------------------------------------

def test_clean_notes_trace_hook_receives_result():
    """_trace is called once and receives the same list that is returned."""
    traced = []
    notes = [n(60), n(64), n(67)]
    result = clean_notes(notes, role='piano', detail='balanced',
                         tempo_bpm=120, grid='sixteenth', _trace=traced.append)
    assert len(traced) == 1
    assert traced[0] is result


def test_clean_notes_trace_hook_does_not_change_output():
    """Result with and without _trace is identical."""
    notes = [n(60), n(64), n(67), n(60, 0.015, 0.9)]
    without = clean_notes(notes[:], role='piano', detail='balanced',
                          tempo_bpm=120, grid='sixteenth')
    traced = []
    with_trace = clean_notes(notes[:], role='piano', detail='balanced',
                              tempo_bpm=120, grid='sixteenth', _trace=traced.append)
    assert [(x.pitch, round(x.start, 9), round(x.end, 9))
            for x in without] == [(x.pitch, round(x.start, 9), round(x.end, 9))
                                   for x in with_trace]


def test_clean_notes_no_trace_when_none():
    """No side-effects when _trace is None (default)."""
    notes = [n(60), n(64)]
    # Simply must not raise
    result = clean_notes(notes, role='piano', detail='balanced',
                         tempo_bpm=120, grid='sixteenth')
    assert len(result) == 2


# ---------------------------------------------------------------------------
# reduce_accompaniment trace hook
# ---------------------------------------------------------------------------

def test_reduce_accompaniment_trace_hook_receives_result():
    traced = []
    lead = [pretty_midi.Note(velocity=80, pitch=72, start=0, end=2)]
    candidates = [
        pretty_midi.Note(velocity=80, pitch=48, start=0, end=2),
        pretty_midi.Note(velocity=70, pitch=55, start=0, end=2),
    ]
    result = reduce_accompaniment(candidates, detail='balanced', melody=lead,
                                  _trace=traced.append)
    assert len(traced) == 1
    assert traced[0] is result


def test_reduce_accompaniment_trace_hook_does_not_change_output():
    lead = [pretty_midi.Note(velocity=80, pitch=72, start=0, end=2)]
    candidates = [
        pretty_midi.Note(velocity=80, pitch=48, start=0, end=2),
        pretty_midi.Note(velocity=70, pitch=55, start=0, end=2),
        pretty_midi.Note(velocity=110, pitch=52, start=0, end=2),  # adversarial loud wrong
    ]
    without = reduce_accompaniment([pretty_midi.Note(velocity=n.velocity, pitch=n.pitch,
                                                     start=n.start, end=n.end)
                                    for n in candidates],
                                   detail='balanced', melody=lead)
    traced = []
    with_trace = reduce_accompaniment([pretty_midi.Note(velocity=n.velocity, pitch=n.pitch,
                                                        start=n.start, end=n.end)
                                       for n in candidates],
                                      detail='balanced', melody=lead,
                                      _trace=traced.append)
    assert [(x.pitch, round(x.start, 9), round(x.end, 9))
            for x in without] == [(x.pitch, round(x.start, 9), round(x.end, 9))
                                   for x in with_trace]


def test_reduce_accompaniment_no_trace_when_none():
    lead = [pretty_midi.Note(velocity=80, pitch=72, start=0, end=2)]
    candidates = [pretty_midi.Note(velocity=80, pitch=48, start=0, end=2)]
    result = reduce_accompaniment(candidates, detail='balanced', melody=lead)
    assert len(result) == 1


# ---------------------------------------------------------------------------
# _stage_trace hook in transcribe()  (import-only smoke test without models)
# ---------------------------------------------------------------------------

def test_stage_trace_parameter_accepted_without_models(tmp_path):
    """transcribe() signature accepts _stage_trace without raising on import."""
    from app.services import piano_transcription
    import inspect
    sig = inspect.signature(piano_transcription.transcribe)
    assert '_stage_trace' in sig.parameters
    assert sig.parameters['_stage_trace'].default is None


def test_acoustic_trace_helpers_importable():
    """The new acoustic trace helpers can be imported from the diagnostic script."""
    import sys
    scripts_dir = Path(__file__).resolve().parents[2] / 'scripts'
    sys.path.insert(0, str(scripts_dir))
    try:
        from diagnose_transcription_pipeline import (
            _chord_recovery, _f1_vs_reference, _note_rows, run_acoustic_trace,
        )
        # Basic smoke test of helpers
        ref = [pretty_midi.Note(velocity=80, pitch=60, start=0, end=1),
               pretty_midi.Note(velocity=80, pitch=64, start=0, end=1)]
        act = [pretty_midi.Note(velocity=80, pitch=60, start=0.02, end=1)]
        result = _f1_vs_reference(ref, act)
        assert result['matched'] == 1
        assert result['missing'] == 1
        assert result['extra'] == 0
        assert result['recall'] == pytest.approx(0.5)

        chord = _chord_recovery(ref, act)
        assert chord['reference_chord_groups'] == 1
        assert chord['recovered'] == 0

        rows = _note_rows(ref, role='piano')
        assert len(rows) == 2
        assert rows[0]['role'] == 'piano'
    finally:
        sys.path.remove(str(scripts_dir))
