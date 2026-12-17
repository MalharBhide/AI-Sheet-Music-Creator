"""Generate synthetic harmonic-series negative training examples.

For each positive example (a genuine chord tone), generates a corresponding
harmonic-series negative: a note at pitch+12 (octave overtone) or pitch+7
(fifth overtone) of the same onset time, with velocity sampled from the
positive's velocity distribution × 0.6–0.9.

Usage
-----
    python generate_harmonic_negatives.py \\
        --manifest training/results/musicnet-anchor-v33-v1/observation-manifest.json \\
        --output   training/results/harmonic-negatives-v1/observation-manifest.json

The original manifest is never modified. No audio is processed.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

RANDOM_SEED = 20240101
HARMONIC_OVERTONES = (12, 7)  # semitone shifts: octave above, then fifth above
VELOCITY_SCALE_RANGE = (0.6, 0.9)  # harmonics are softer than the fundamental
MIDI_PITCH_MIN = 21
MIDI_PITCH_MAX = 108


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _note_velocity_distribution(reference_items):
    """Return a list of all velocities from reference notes (approximated as 80)."""
    # Reference notes are stored as [start, end, pitch] triples; velocity is not
    # stored in the manifest. We use a fixed realistic piano velocity distribution.
    return [60, 70, 75, 80, 85, 90, 95, 100]


def _generate_negatives_for_item(item, rng, velocity_pool):
    """Return a list of synthetic harmonic-negative note dicts for one item."""
    reference = item.get('reference', [])
    negatives = []
    for note in reference:
        if len(note) < 3:
            continue
        start, end, pitch = float(note[0]), float(note[1]), int(note[2])
        duration = end - start
        base_velocity = int(rng.choice(velocity_pool))
        scale = rng.uniform(*VELOCITY_SCALE_RANGE)
        harmonic_velocity = max(1, min(127, int(round(base_velocity * scale))))
        # Generate one harmonic overtone per positive note (alternate octave/fifth).
        # This keeps the synthetic set balanced.
        overtone_shift = int(rng.choice(HARMONIC_OVERTONES))
        harmonic_pitch = pitch + overtone_shift
        if not MIDI_PITCH_MIN <= harmonic_pitch <= MIDI_PITCH_MAX:
            continue
        negatives.append({
            'start': start,
            'end': end,
            'pitch': harmonic_pitch,
            'velocity': harmonic_velocity,
            'duration': duration,
            'fundamental_pitch': pitch,
            'overtone_semitones': overtone_shift,
            'label': 0,
            'source': 'synthetic_harmonic',
        })
    return negatives


def generate(manifest_path: Path, output_path: Path):
    rng = np.random.default_rng(RANDOM_SEED)

    manifest = json.loads(manifest_path.read_text())
    items = manifest['items']

    # Collect velocity pool from references (use fixed realistic distribution).
    velocity_pool = _note_velocity_distribution(items)

    positive_examples = []
    negative_examples = []

    for item in items:
        reference = item.get('reference', [])
        group = item.get('group', 'train')
        source_group = item.get('source_group', '')
        item_id = item.get('id', '')

        # Build positive examples from reference notes.
        for note in reference:
            if len(note) < 3:
                continue
            start, end, pitch = float(note[0]), float(note[1]), int(note[2])
            if not MIDI_PITCH_MIN <= pitch <= MIDI_PITCH_MAX:
                continue
            positive_examples.append({
                'id': item_id,
                'source_group': source_group,
                'group': group,
                'start': start,
                'end': end,
                'pitch': pitch,
                'velocity': int(rng.choice(velocity_pool)),
                'duration': end - start,
                'label': 1,
                'source': 'musicnet_reference',
            })

        # Build harmonic-series negatives.
        negatives = _generate_negatives_for_item(item, rng, velocity_pool)
        for neg in negatives:
            negative_examples.append({
                'id': item_id,
                'source_group': source_group,
                'group': group,
                **neg,
            })

    n_pos = len(positive_examples)
    n_neg = len(negative_examples)

    # Subsample negatives to achieve a 1:1 ratio with positives.
    if n_neg > n_pos:
        indices = rng.choice(n_neg, size=n_pos, replace=False)
        negative_examples = [negative_examples[i] for i in sorted(indices)]
        n_neg = len(negative_examples)

    all_examples = positive_examples + negative_examples

    # Split statistics.
    split_counts = {}
    for ex in all_examples:
        g = ex['group']
        split_counts[g] = split_counts.get(g, {'positives': 0, 'negatives': 0})
        split_counts[g]['positives' if ex['label'] == 1 else 'negatives'] += 1

    output = {
        'version': 1,
        'seed': RANDOM_SEED,
        'source_manifest': str(manifest_path),
        'source_manifest_sha256': _sha256(manifest_path),
        'harmonic_overtones': list(HARMONIC_OVERTONES),
        'velocity_scale_range': list(VELOCITY_SCALE_RANGE),
        'n_positives': n_pos,
        'n_negatives': n_neg,
        'split_counts': split_counts,
        'notes': (
            'All positive examples are genuine chord tones from the MusicNet reference. '
            'Harmonic-series negatives are synthetic notes at overtone pitches (+12 or +7 '
            'semitones above a reference note) with scaled velocities. '
            'No audio was processed. No user data was used.'
        ),
        'items': all_examples,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + '\n')

    # Report.
    print(f'Source manifest:   {manifest_path}')
    print(f'Output manifest:   {output_path}')
    print(f'Positive examples: {n_pos}')
    print(f'Negative examples: {n_neg}')
    print(f'Total examples:    {len(all_examples)}')
    print(f'Split breakdown:   {split_counts}')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--manifest',
        type=Path,
        default=Path(__file__).parent / 'results/musicnet-anchor-v33-v1/observation-manifest.json',
        help='Path to the source observation manifest (read-only).',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path(__file__).parent / 'results/harmonic-negatives-v1/observation-manifest.json',
        help='Path for the new manifest with synthetic harmonic negatives.',
    )
    args = parser.parse_args()

    if not args.manifest.exists():
        print(f'ERROR: manifest not found: {args.manifest}', file=sys.stderr)
        sys.exit(1)

    if args.output.exists():
        print(f'WARNING: output already exists, will overwrite: {args.output}')

    generate(args.manifest, args.output)


if __name__ == '__main__':
    main()
