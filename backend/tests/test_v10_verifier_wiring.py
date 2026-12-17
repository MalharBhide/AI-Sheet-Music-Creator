"""Tests for AccompanimentVerifier V10 harmonic-series classifier wiring.

Covers:
  - V10 is loaded silently when model.pt exists (mock load)
  - V10 absent → verifier operates as V9 (no error, no regression)
  - V10 rejects notes whose harmonic_ratio_match >= V10_HARMONIC_THRESHOLD
  - V10 does NOT reject isolated notes (harmonic_ratio_match = 0)
  - V10 does NOT reject notes below the threshold (e.g. minor-third: 0.55 < 0.85)
  - V10 rejects the overtone, not the fundamental (direction check)
  - Existing V9 path is unaffected when v10_clf is None
"""

from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.services import accompaniment_verifier as service
from app.services.note_evidence import harmonic_features


def _make_verifier_v9_mocked(monkeypatch, tmp_path):
    """Return an AccompanimentVerifier with all V9 models mocked out."""
    torch = pytest.importorskip('torch')
    verifier = service.AccompanimentVerifier()
    # Disable V10 by default so tests target V9 isolation first.
    verifier.v10_clf = None
    verifier.v10_scaler = None
    return verifier, torch


class TestV10Loading:
    def test_v10_loaded_when_checkpoint_exists(self, monkeypatch, tmp_path):
        """When a valid model.pt exists at V10_CHECKPOINT, v10_clf is set."""
        pytest.importorskip('torch')
        try:
            import joblib
            from sklearn.dummy import DummyClassifier
        except ImportError:
            pytest.skip('joblib / scikit-learn not available')

        # Use a real sklearn estimator so joblib can pickle it.
        clf = DummyClassifier(strategy='constant', constant=1)
        clf.fit([[0] * 6], [1])
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        scaler.fit([[0] * 6])
        model_path = tmp_path / 'model.pt'
        joblib.dump({'clf': clf, 'scaler': scaler,
                     'feature_names': ['harmonic_ratio_match', 'fundamental_present',
                                       'harmonic_index', 'pitch_norm', 'duration_norm',
                                       'velocity_norm'],
                     'n_estimators_used': 1, 'manifest_hash': 'abc'}, model_path)

        monkeypatch.setattr(service, 'V10_CHECKPOINT', model_path)
        verifier = service.AccompanimentVerifier()
        assert verifier.v10_clf is not None

    def test_v10_absent_gives_none(self, monkeypatch, tmp_path):
        """When V10_CHECKPOINT does not exist, v10_clf is None (graceful fallback)."""
        pytest.importorskip('torch')
        monkeypatch.setattr(service, 'V10_CHECKPOINT', tmp_path / 'nonexistent.pt')
        verifier = service.AccompanimentVerifier()
        assert verifier.v10_clf is None

    def test_v10_corrupt_checkpoint_falls_back_silently(self, monkeypatch, tmp_path):
        """Corrupt V10 checkpoint should not raise — falls back to V9."""
        pytest.importorskip('torch')
        corrupt = tmp_path / 'model.pt'
        corrupt.write_bytes(b'this is not a valid joblib file')
        monkeypatch.setattr(service, 'V10_CHECKPOINT', corrupt)
        verifier = service.AccompanimentVerifier()
        assert verifier.v10_clf is None


class TestV10FilterBehavior:
    """Test V10 harmonic post-filter logic in filter()."""

    def _setup_filter(self, monkeypatch, tmp_path, notes, torch):
        path = tmp_path / 'window.wav'
        sf.write(path, np.zeros(22050), 22050)
        midi = SimpleNamespace(instruments=[SimpleNamespace(notes=notes)])
        monkeypatch.setattr(service, 'note_features',
                            lambda *a, **kw: np.zeros((len(notes), 52), dtype=np.float32))
        monkeypatch.setattr(service, 'decode_candidates', lambda _: midi)
        return path, midi

    def test_v9_only_path_unaffected_when_v10_is_none(self, monkeypatch, tmp_path):
        """When v10_clf is None the behaviour must be identical to V9."""
        torch = pytest.importorskip('torch')
        verifier, _ = _make_verifier_v9_mocked(monkeypatch, tmp_path)
        notes = [SimpleNamespace(pitch=60, start=0.1, end=0.5, velocity=80),
                 SimpleNamespace(pitch=64, start=0.1, end=0.5, velocity=80)]
        path, midi = self._setup_filter(monkeypatch, tmp_path, notes, torch)
        # All strong V2 scores → both notes kept.
        verifier.model = lambda _: torch.full((2,), 2.)
        verifier.context_models = [SimpleNamespace(threshold=.01, probability=lambda x: np.ones(len(x)))] * 2
        for name, thr in [('residual_model', .0375), ('left_hand_model', .05),
                           ('left_refinement_model', .0375), ('left_relations_model', .0375),
                           ('left_guardian_model', .3), ('broad_model', .005),
                           ('broad_guardian_model', .05), ('boundary_model', .05),
                           ('boundary_guardian_model', .025)]:
            setattr(verifier, name, SimpleNamespace(threshold=thr, probability=lambda x: np.ones(len(x))))
        rejected = verifier.filter(path, {}, midi)
        assert rejected == 0
        assert len(midi.instruments[0].notes) == 2

    def test_v10_rejects_octave_overtone_note(self, monkeypatch, tmp_path):
        """V10 must reject a note whose octave fundamental is concurrent (confidence 1.0 >= 1.0)
        and whose pitch is at or above V10_MIN_PITCH (C6 = MIDI 84)."""
        torch = pytest.importorskip('torch')
        verifier, _ = _make_verifier_v9_mocked(monkeypatch, tmp_path)

        # C5 (72) is the genuine chord tone; C6 (84) is the spurious octave overtone.
        # V10_MIN_PITCH = 84, so only pitch >= 84 notes can be rejected.
        notes = [
            SimpleNamespace(pitch=72, start=0.1, end=0.5, velocity=80),  # genuine
            SimpleNamespace(pitch=84, start=0.1, end=0.5, velocity=50),  # overtone — should be rejected
        ]
        path, midi = self._setup_filter(monkeypatch, tmp_path, notes, torch)
        verifier.model = lambda _: torch.full((2,), 2.)
        verifier.context_models = [SimpleNamespace(threshold=.01, probability=lambda x: np.ones(len(x)))] * 2
        for name, thr in [('residual_model', .0375), ('left_hand_model', .05),
                           ('left_refinement_model', .0375), ('left_relations_model', .0375),
                           ('left_guardian_model', .3), ('broad_model', .005),
                           ('broad_guardian_model', .05), ('boundary_model', .05),
                           ('boundary_guardian_model', .025)]:
            setattr(verifier, name, SimpleNamespace(threshold=thr, probability=lambda x: np.ones(len(x))))

        # Install real V10 filter — just use harmonic_features directly.
        verifier.v10_clf = True  # truthy sentinel; actual prediction done via threshold
        verifier.v10_scaler = None

        # We test the actual harmonic_features path, not via the sklearn model.
        # Monkeypatch harmonic_features to return known values.
        from app.services import note_evidence
        def mock_harmonic_features(surviving_notes, **kw):
            # C4 (pitch=60): no fundamental below → ratio=0.0
            # C5 (pitch=72): C4 (12 below) is concurrent → ratio=1.0
            return np.array([[0.0, 0.0, 0.125], [1.0, 1.0, 0.25]], dtype=np.float32)
        monkeypatch.setattr(service, 'harmonic_features', mock_harmonic_features)

        rejected = verifier.filter(path, {}, midi)
        assert rejected == 1
        assert len(midi.instruments[0].notes) == 1
        assert midi.instruments[0].notes[0].pitch == 72  # genuine tone kept

    def test_v10_does_not_reject_below_threshold(self, monkeypatch, tmp_path):
        """P5 harmonic (0.85) is below threshold 1.0 — must NOT be rejected (genuine chord tone)."""
        torch = pytest.importorskip('torch')
        verifier, _ = _make_verifier_v9_mocked(monkeypatch, tmp_path)
        notes = [
            SimpleNamespace(pitch=60, start=0.1, end=0.5, velocity=80),
            SimpleNamespace(pitch=63, start=0.1, end=0.5, velocity=70),  # m3 above
        ]
        path, midi = self._setup_filter(monkeypatch, tmp_path, notes, torch)
        verifier.model = lambda _: torch.full((2,), 2.)
        verifier.context_models = [SimpleNamespace(threshold=.01, probability=lambda x: np.ones(len(x)))] * 2
        for name, thr in [('residual_model', .0375), ('left_hand_model', .05),
                           ('left_refinement_model', .0375), ('left_relations_model', .0375),
                           ('left_guardian_model', .3), ('broad_model', .005),
                           ('broad_guardian_model', .05), ('boundary_model', .05),
                           ('boundary_guardian_model', .025)]:
            setattr(verifier, name, SimpleNamespace(threshold=thr, probability=lambda x: np.ones(len(x))))

        from app.services import note_evidence
        def mock_harmonic_features(surviving_notes, **kw):
            # Both notes: low confidence (0.55 — minor third, below 0.85 threshold)
            return np.array([[0.0, 0.0, 0.125], [0.55, 0.0, 0.75]], dtype=np.float32)
        monkeypatch.setattr(service, 'harmonic_features', mock_harmonic_features)

        verifier.v10_clf = True
        verifier.v10_scaler = None
        rejected = verifier.filter(path, {}, midi)
        assert rejected == 0
        assert len(midi.instruments[0].notes) == 2

    def test_v10_does_not_reject_isolated_note(self, monkeypatch, tmp_path):
        """Single isolated note must not be rejected by V10."""
        torch = pytest.importorskip('torch')
        verifier, _ = _make_verifier_v9_mocked(monkeypatch, tmp_path)
        notes = [SimpleNamespace(pitch=60, start=0.1, end=0.5, velocity=80)]
        path, midi = self._setup_filter(monkeypatch, tmp_path, notes, torch)
        verifier.model = lambda _: torch.full((1,), 2.)
        verifier.context_models = [SimpleNamespace(threshold=.01, probability=lambda x: np.ones(len(x)))] * 2
        for name, thr in [('residual_model', .0375), ('left_hand_model', .05),
                           ('left_refinement_model', .0375), ('left_relations_model', .0375),
                           ('left_guardian_model', .3), ('broad_model', .005),
                           ('broad_guardian_model', .05), ('boundary_model', .05),
                           ('boundary_guardian_model', .025)]:
            setattr(verifier, name, SimpleNamespace(threshold=thr, probability=lambda x: np.ones(len(x))))

        from app.services import note_evidence
        def mock_harmonic_features(surviving_notes, **kw):
            return np.array([[0.0, 0.0, 0.125]], dtype=np.float32)
        monkeypatch.setattr(service, 'harmonic_features', mock_harmonic_features)

        verifier.v10_clf = True
        verifier.v10_scaler = None
        rejected = verifier.filter(path, {}, midi)
        assert rejected == 0
        assert len(midi.instruments[0].notes) == 1
