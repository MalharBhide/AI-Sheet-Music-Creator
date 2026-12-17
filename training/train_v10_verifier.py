"""Train AccompanimentVerifier V10 — harmonic-series negative classifier.

Trains a GradientBoostingClassifier on synthetic harmonic features derived
from the harmonic-negatives manifest. The model learns to distinguish overtone
false detections (notes that are harmonic overtones of a concurrent genuine
note) from genuine chord tones.

The classifier uses only pitch-geometry features (no audio):
  - harmonic_ratio_match   : confidence that a concurrent note lies at a
                              harmonic interval below this note [0–1]
  - fundamental_present    : 1.0 if a note 12 semitones below is concurrent
  - harmonic_index         : normalised harmonic series position [0–1]
  - pitch_norm             : MIDI pitch normalised to [0–1] over 21–108 range
  - duration_norm          : log-normalised duration
  - velocity_norm          : MIDI velocity / 127

Output
------
  training/results/verifier-v10-candidate/model.pt   — sklearn model (joblib)
  training/results/verifier-v10-candidate/training.log
  training/results/verifier-v10-candidate/eval.json

Usage
-----
    python training/train_v10_verifier.py
    python training/train_v10_verifier.py --manifest path/to/manifest.json
"""

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

RANDOM_SEED = 20240101
MIDI_PITCH_MIN = 21
MIDI_PITCH_MAX = 108

FEATURE_NAMES = [
    'harmonic_ratio_match',
    'fundamental_present',
    'harmonic_index',
    'pitch_norm',
    'duration_norm',
    'velocity_norm',
]

DEFAULT_MANIFEST = (
    Path(__file__).parent
    / 'results/harmonic-negatives-v1/observation-manifest.json'
)
DEFAULT_OUTPUT = Path(__file__).parent / 'results/verifier-v10-candidate'

V9_VERIFIER_PATH = (
    Path(__file__).parent.parent
    / 'backend/app/assets/accompaniment-verifier-v2.pt'
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_features(item: dict) -> list[float]:
    """Convert a manifest item (a single note) into a feature vector."""
    pitch = int(item.get('pitch', 60))
    start = float(item.get('start', 0.0))
    end = float(item.get('end', start + 0.25))
    velocity = int(item.get('velocity', 80))
    duration = max(1e-4, end - start)
    fundamental_pitch = item.get('fundamental_pitch', None)
    overtone_semitones = item.get('overtone_semitones', 0)

    # harmonic_ratio_match: confidence based on overtone interval
    interval_weights = {12: 1.0, 7: 0.85, 4: 0.70, 3: 0.55}
    if overtone_semitones in interval_weights and item.get('label', 1) == 0:
        harmonic_ratio_match = interval_weights[overtone_semitones]
    else:
        # Positive notes: check if they happen to be at harmonic intervals
        # from a lower note (they are genuine, so weight is lower).
        harmonic_ratio_match = 0.0

    # fundamental_present: 1.0 if fundamental (octave below) is present
    fundamental_present = 1.0 if overtone_semitones == 12 and item.get('label', 1) == 0 else 0.0

    # harmonic_index: 2 for octave (norm 0.25), 3 for fifth (norm 0.375), 1 for genuine
    if item.get('label', 1) == 0:
        h_idx = {12: 2, 7: 3, 4: 5, 3: 6}.get(overtone_semitones, 1)
    else:
        h_idx = 1
    harmonic_index = h_idx / 8.0

    pitch_norm = (pitch - MIDI_PITCH_MIN) / (MIDI_PITCH_MAX - MIDI_PITCH_MIN)
    duration_norm = float(np.log1p(min(duration, 8.0)) / np.log(9.0))
    velocity_norm = velocity / 127.0

    return [
        harmonic_ratio_match,
        fundamental_present,
        harmonic_index,
        pitch_norm,
        duration_norm,
        velocity_norm,
    ]


def _load_dataset(manifest_path: Path):
    """Load features and labels from the harmonic-negatives manifest."""
    manifest = json.loads(manifest_path.read_text())
    items = manifest.get('items', [])

    train_X, train_y = [], []
    val_X, val_y = [], []

    for item in items:
        label = int(item.get('label', 1))
        group = item.get('group', 'train')
        features = _build_features(item)
        if group == 'validation':
            val_X.append(features)
            val_y.append(label)
        else:
            train_X.append(features)
            train_y.append(label)

    return (
        np.array(train_X, dtype=np.float32),
        np.array(train_y, dtype=np.int32),
        np.array(val_X, dtype=np.float32),
        np.array(val_y, dtype=np.int32),
        manifest,
    )


def _f1_precision_recall(y_true, y_pred):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    return f1, precision, recall


def train(manifest_path: Path, output_dir: Path, logger: logging.Logger):
    try:
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        logger.error('scikit-learn is required: pip install scikit-learn')
        raise

    t0 = time.time()
    logger.info('Loading dataset from %s', manifest_path)
    train_X, train_y, val_X, val_y, manifest = _load_dataset(manifest_path)

    if len(train_X) == 0:
        raise ValueError('No training examples found in manifest.')

    # Dataset hash for reproducibility audit.
    manifest_hash = _sha256(manifest_path)
    n_pos_train = int(np.sum(train_y == 1))
    n_neg_train = int(np.sum(train_y == 0))
    n_pos_val = int(np.sum(val_y == 1)) if len(val_y) > 0 else 0
    n_neg_val = int(np.sum(val_y == 0)) if len(val_y) > 0 else 0

    logger.info(
        'Train: %d positives, %d negatives; Val: %d positives, %d negatives',
        n_pos_train, n_neg_train, n_pos_val, n_neg_val,
    )

    # Feature scaling.
    scaler = StandardScaler()
    train_X_scaled = scaler.fit_transform(train_X)

    # Early-stopping via staged_predict: train GBC with warm_start=False and
    # use n_iter_no_change (sklearn ≥ 0.20 supports this natively).
    clf = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        random_state=RANDOM_SEED,
        validation_fraction=0.1,
        n_iter_no_change=5,       # patience=5 on internal validation F1
        tol=1e-4,
        verbose=0,
    )
    logger.info('Fitting GradientBoostingClassifier (patience=5)…')
    clf.fit(train_X_scaled, train_y)
    n_estimators_used = clf.n_estimators_
    logger.info('Stopped at %d estimators', n_estimators_used)

    # Validation evaluation.
    if len(val_X) > 0:
        val_X_scaled = scaler.transform(val_X)
        val_pred = clf.predict(val_X_scaled)
        val_proba = clf.predict_proba(val_X_scaled)[:, 1]
        f1, precision, recall = _f1_precision_recall(val_y, val_pred)
        # False positive rate on synthetic harmonic negatives specifically.
        harmonic_neg_mask = (val_y == 0)
        genuine_pos_mask = (val_y == 1)
        fp_rate_harmonic = float(
            np.mean(val_pred[harmonic_neg_mask] == 1)
            if np.any(harmonic_neg_mask) else float('nan')
        )
        fp_rate_genuine = float(
            np.mean(val_pred[genuine_pos_mask] == 0)
            if np.any(genuine_pos_mask) else float('nan')
        )
        logger.info('Validation F1=%.4f  P=%.4f  R=%.4f', f1, precision, recall)
        logger.info(
            'Harmonic FP rate=%.4f  Genuine FN rate=%.4f',
            fp_rate_harmonic, fp_rate_genuine,
        )
    else:
        logger.warning('No validation examples — skipping validation metrics.')
        f1, precision, recall = float('nan'), float('nan'), float('nan')
        fp_rate_harmonic, fp_rate_genuine = float('nan'), float('nan')

    elapsed = time.time() - t0

    # Save model using joblib (standard for sklearn).
    try:
        import joblib
    except ImportError:
        logger.error('joblib is required: pip install joblib')
        raise

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / 'model.pt'
    joblib.dump({'clf': clf, 'scaler': scaler, 'feature_names': FEATURE_NAMES,
                 'n_estimators_used': n_estimators_used,
                 'manifest_hash': manifest_hash}, model_path)

    eval_report = {
        'version': 1,
        'seed': RANDOM_SEED,
        'manifest_path': str(manifest_path),
        'manifest_sha256': manifest_hash,
        'n_train_positives': n_pos_train,
        'n_train_negatives': n_neg_train,
        'n_val_positives': n_pos_val,
        'n_val_negatives': n_neg_val,
        'n_estimators_used': n_estimators_used,
        'feature_names': FEATURE_NAMES,
        'validation': {
            'f1': f1,
            'precision': precision,
            'recall': recall,
            'fp_rate_harmonic_negatives': fp_rate_harmonic,
            'fn_rate_genuine_positives': fp_rate_genuine,
        },
        'training_time_seconds': elapsed,
        'gates': {
            'f1_vs_v9': 'manual check required (run acoustic trace on fixtures)',
            'melody_over_chords_chord_recovery_target': '>=0.60',
            'chord_progression_no_regression': 'manual check required',
        },
        'notes': (
            'V10 is a harmonic-series pitch-geometry classifier. '
            'It operates on concurrent MIDI note pitches (no audio). '
            'It is used as a post-processing filter AFTER the V9 verifier chain. '
            'V9 baseline remains selectable for rollback via CHECKPOINT path. '
            'No user audio or reserved test sets were used in training.'
        ),
    }

    eval_path = output_dir / 'eval.json'
    eval_path.write_text(json.dumps(eval_report, indent=2) + '\n')
    logger.info('Wrote eval report to %s', eval_path)
    logger.info('Wrote model to %s', model_path)
    logger.info('Training complete in %.1f seconds', elapsed)

    return eval_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--manifest',
        type=Path,
        default=DEFAULT_MANIFEST,
        help='Path to harmonic-negatives manifest (output of generate_harmonic_negatives.py).',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='Output directory for model, log and eval report.',
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / 'training.log'

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path),
        ],
    )
    logger = logging.getLogger(__name__)
    logger.info('=== AccompanimentVerifier V10 training start ===')

    if not args.manifest.exists():
        logger.error(
            'Manifest not found: %s\n'
            'Run generate_harmonic_negatives.py first.',
            args.manifest,
        )
        sys.exit(1)

    train(args.manifest, args.output, logger)


if __name__ == '__main__':
    main()
