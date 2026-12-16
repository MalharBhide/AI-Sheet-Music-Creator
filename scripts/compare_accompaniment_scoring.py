"""Compare accompaniment scoring alternatives on controlled adversarial fixtures.

Evaluates five scoring modes (A through E) for reduce_accompaniment:
  A. duration_x_velocity       — current production default
  B. velocity                  — velocity only (duration neutral)
  C. capped_duration_x_velocity — duration capped at 2 s
  D. (falls back to B)         — no detector confidence in note objects
  E. harmonic_weighted         — bonus for simultaneous chord context

Tests both aggregate performance on the synthetic fixture baseline and
specific adversarial cases described in the instructions.

Does not retrain any model. No audio inference. No user recordings.

Run from repository root with backend dependencies:
  PYTHONPATH=backend python scripts/compare_accompaniment_scoring.py \
    --baseline docs/diagnostics/acoustic-baseline-v1/acoustic-trace-report.json \
    --output docs/diagnostics/scoring-comparison-v1
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pretty_midi
from scipy.optimize import linear_sum_assignment


def _n(pitch, start=0.0, end=1.0, velocity=80):
    return pretty_midi.Note(velocity=velocity, pitch=pitch, start=start, end=end)


def _f1(ref, act, onset_tol=0.05):
    """Pitch-specific one-to-one onset F1."""
    if not ref and not act:
        return dict(precision=1.0, recall=1.0, f1=1.0, matched=0, missing=0, extra=0)
    if not ref:
        return dict(precision=0.0, recall=None, f1=0.0, matched=0, missing=0, extra=len(act))
    if not act:
        return dict(precision=None, recall=0.0, f1=0.0, matched=0, missing=len(ref), extra=0)
    matched = 0
    for pitch in {n.pitch for n in ref} | {n.pitch for n in act}:
        exp = sorted([n for n in ref if n.pitch == pitch], key=lambda x: x.start)
        obs = sorted([n for n in act if n.pitch == pitch], key=lambda x: x.start)
        if not exp or not obs:
            continue
        cost = np.abs(np.array([n.start for n in exp])[:, None]
                      - np.array([n.start for n in obs])[None, :])
        big = 1000 * (len(exp) + len(obs))
        cost = np.where(cost <= onset_tol, cost, big)
        li, ri = linear_sum_assignment(cost)
        matched += sum(1 for i, j in zip(li, ri) if cost[i, j] <= onset_tol)
    precision = matched / len(act)
    recall = matched / len(ref)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return dict(precision=precision, recall=recall, f1=f1, matched=matched,
                missing=len(ref) - matched, extra=len(act) - matched)


def _chord_recovery(ref, act, group_window=0.04):
    def groups(notes):
        result, current = [], []
        for n in sorted(notes, key=lambda x: x.start):
            if not current or n.start - current[0].start <= group_window:
                current.append(n)
            else:
                if len(current) >= 2:
                    result.append(frozenset(x.pitch for x in current))
                current = [n]
        if len(current) >= 2:
            result.append(frozenset(x.pitch for x in current))
        return result

    ref_groups = groups(ref)
    if not ref_groups:
        return dict(reference_chord_groups=0, recovered=0, recovery_rate=None)
    act_groups = [frozenset(g) for g in groups(act)]
    recovered = sum(1 for g in ref_groups if any(g.issubset(a) for a in act_groups))
    return dict(reference_chord_groups=len(ref_groups), recovered=recovered,
                recovery_rate=recovered / len(ref_groups))


def _eval_scoring(candidates, reference, melody, scoring):
    from app.services.audio_analysis import reduce_accompaniment
    result = reduce_accompaniment(list(candidates), detail='balanced',
                                  melody=melody, scoring=scoring)
    metrics = _f1(reference, result)
    chord = _chord_recovery(reference, result)
    metrics['chord_recovery'] = chord['recovery_rate']
    metrics['survived'] = len(result)
    return metrics


# ---------------------------------------------------------------------------
# Adversarial fixture cases
# ---------------------------------------------------------------------------

def adversarial_cases():
    """Return a list of (name, candidates, reference, melody, description) tuples."""
    cases = []

    # Case 1: Loud long incorrect note vs. quieter correct chord tones
    # Reference: MIDI 48 (vel 70) + MIDI 55 (vel 65), both held 2 s.
    # False detection: MIDI 52 (vel 110), held 2 s.
    # With 2-voice limit: scoring A (dur×vel) keeps 48 and 52, discards 55.
    melody = [_n(72, 0, 2, 90)]
    ref = [_n(48, 0, 2, 70), _n(55, 0, 2, 65)]
    cands = [_n(48, 0, 2, 70), _n(55, 0, 2, 65), _n(52, 0, 2, 110)]  # false 52 is loud
    cases.append(('loud_incorrect_chord_tone',
                  cands, ref, melody,
                  'Loud long false detection (vel 110) vs. quieter correct notes (vel 70, 65)'))

    # Case 2: Short false detections vs. sustained correct notes
    # Reference: 2-second sustained note at MIDI 55 (vel 70).
    # False detections: 8 short fragments at MIDI 57 (vel 90, duration 0.1 s each).
    melody = [_n(72, 0, 8, 90)]
    ref = [_n(55, 0, 2, 70)]
    cands = [_n(55, 0, 2, 70)]
    for i in range(8):
        cands.append(_n(57, i * 0.5, i * 0.5 + 0.1, 90))  # short loud false detections
    cases.append(('short_false_vs_sustained_correct',
                  cands, ref, melody,
                  'Short loud false detections (dur 0.1 s, vel 90) vs. sustained correct (dur 2s, vel 70)'))

    # Case 3: Quiet genuine bass note in a chord context
    # Reference: MIDI 48 (vel 30, quiet) + MIDI 55 (vel 70).
    # Competitor: MIDI 52 (vel 85, loud).
    melody = [_n(72, 0, 2, 90)]
    ref = [_n(48, 0, 2, 30), _n(55, 0, 2, 70)]
    cands = [_n(48, 0, 2, 30), _n(55, 0, 2, 70), _n(52, 0, 2, 85)]
    cases.append(('quiet_genuine_bass',
                  cands, ref, melody,
                  'Quiet genuine bass (vel 30) alongside louder correct + loud incorrect'))

    # Case 4: Legitimate chord transitions (should preserve all if voice count allows)
    # Reference: 4 chord transitions, each 0.5 s, 2 notes per chord.
    melody = [_n(72, 0, 2, 90)]
    ref = []
    cands = []
    for i, (p1, p2) in enumerate([(48, 55), (50, 57), (48, 55), (43, 50)]):
        ref.extend([_n(p1, i * 0.5, (i + 1) * 0.5, 75), _n(p2, i * 0.5, (i + 1) * 0.5, 70)])
        cands.extend([_n(p1, i * 0.5, (i + 1) * 0.5, 75), _n(p2, i * 0.5, (i + 1) * 0.5, 70)])
    cases.append(('chord_transitions',
                  cands, ref, melody,
                  'Chord transitions — all notes are correct, voice limit may clip some'))

    # Case 5: Dense chord (4 notes simultaneous) with 2-voice limit
    # Reference: 4-note chord. All are correct. With limit=2 exactly 2 should survive.
    melody = [_n(72, 0, 2, 90)]
    ref = [_n(48, 0, 2, 80), _n(52, 0, 2, 75), _n(55, 0, 2, 70), _n(57, 0, 2, 65)]
    cands = list(ref)
    cases.append(('dense_chord_all_correct',
                  cands, ref, melody,
                  '4-note chord, all correct, voice limit 2 must drop 2'))

    # Case 6: Staccato accompaniment (short notes with large gaps)
    # Reference: 8 staccato notes (vel 72, dur 0.12 s, every 0.5 s)
    melody = [_n(72, 0, 4, 90)]
    ref = [_n(55, i * 0.5, i * 0.5 + 0.12, 72) for i in range(8)]
    cands = list(ref) + [_n(50, 0, 4, 60)]  # one sustained correct note
    cases.append(('staccato_accompaniment',
                  cands, ref[:], melody,
                  'Staccato short notes (vel 72) vs. one sustained note (vel 60)'))

    return cases


def run(baseline_path, output_dir):
    from app.services.audio_analysis import ACCOMPANIMENT_SCORING_MODES

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scoring_modes = list(ACCOMPANIMENT_SCORING_MODES)
    # D is functionally identical to B in the absence of confidence values
    scoring_labels = {
        'duration_x_velocity': 'A: duration×velocity (baseline)',
        'velocity': 'B: velocity only',
        'capped_duration_x_velocity': 'C: capped duration×velocity',
        'harmonic_weighted': 'E: harmonic weighted',
    }

    # --- Load baseline acoustic trace results for 'other' stem ---
    baseline_other_ref = []
    baseline_other_cands = []
    if baseline_path:
        baseline = json.loads(Path(baseline_path).read_bytes())
        # Raw 'other' candidates from the baseline trace
        raw_other = baseline.get('per_stage', {}).get('raw_detector_other', {})
        after_clean = baseline.get('per_stage', {}).get('after_clean_other', {})
        final_other = baseline.get('per_stage', {}).get('final_midi_other', {})
        # Reconstruct reference from baseline report
        # The reference is the synthetic mix reference, filtered to 'other' role
        ref_data_path = Path(baseline_path).parents[2] / 'training/fixtures/synthetic-mix-reference.json'
        if ref_data_path.exists():
            ref_data = json.loads(ref_data_path.read_bytes())
            baseline_other_ref = [
                pretty_midi.Note(velocity=int(n.get('velocity', 80)),
                                 pitch=int(n['pitch']),
                                 start=float(n['start']),
                                 end=float(n['end']))
                for n in ref_data['notes'] if n.get('role') == 'other'
            ]
            baseline_other_cands = [
                pretty_midi.Note(velocity=int(n['velocity']),
                                 pitch=int(n['pitch']),
                                 start=float(n['start']),
                                 end=float(n['end']))
                for n in after_clean.get('notes', [])
            ]

    # --- Adversarial fixture tests ---
    adversarial_results = []
    for name, cands, ref, melody, desc in adversarial_cases():
        row = {'name': name, 'description': desc,
               'reference_count': len(ref), 'candidate_count': len(cands)}
        for scoring in scoring_modes:
            metrics = _eval_scoring(cands, ref, melody, scoring)
            row[scoring] = metrics
        adversarial_results.append(row)

    # --- Synthetic baseline 'other' stem: compare all scoring modes ---
    baseline_comparison = {}
    if baseline_other_ref and baseline_other_cands:
        melody_approx = None  # full_mix: melody is vocals, not provided here
        for scoring in scoring_modes:
            baseline_comparison[scoring] = _eval_scoring(
                baseline_other_cands, baseline_other_ref, melody_approx, scoring)

    # --- Select recommendation ---
    recommendation = _recommend(adversarial_results, baseline_comparison, scoring_modes)

    report = {
        'version': 'scoring-comparison-v1',
        'scoring_modes_tested': scoring_modes,
        'scoring_labels': scoring_labels,
        'adversarial_cases': adversarial_results,
        'baseline_other_stem_comparison': baseline_comparison,
        'recommendation': recommendation,
        'no_audio_inference': True,
        'no_user_audio_or_scores': True,
    }

    report_path = output_dir / 'report.json'
    Path(report_path).write_text(json.dumps(report, indent=2) + '\n')

    summary = _build_summary(report)
    (output_dir / 'summary.md').write_text(summary)

    print(json.dumps({
        'output': str(report_path),
        'recommendation': recommendation['selected_scoring'],
        'rationale': recommendation['rationale'][:100],
    }))
    return report


def _recommend(adversarial_results, baseline_comparison, scoring_modes):
    """Select the scoring mode that best addresses the adversarial cases."""
    # Score each mode: sum of (matched - extra) across adversarial cases.
    # Penalise extra detections (incorrect notes kept) more than missing ones
    # since the stated priority is reducing incorrect notes.
    mode_scores = defaultdict(float)
    for case in adversarial_results:
        for mode in scoring_modes:
            m = case.get(mode, {})
            # Reward matched correct notes, penalise extra (incorrect) notes kept.
            mode_scores[mode] += m.get('matched', 0) - 1.5 * m.get('extra', 0)

    best_mode = max(mode_scores, key=lambda m: mode_scores[m])
    # Only promote if it strictly improves on the baseline (A).
    baseline_score = mode_scores['duration_x_velocity']
    if mode_scores[best_mode] <= baseline_score:
        best_mode = 'duration_x_velocity'

    # Summarise what changed in the worst cases
    worst_case_changes = []
    for case in adversarial_results:
        a_matched = case['duration_x_velocity'].get('matched', 0)
        b_matched = case[best_mode].get('matched', 0)
        a_extra = case['duration_x_velocity'].get('extra', 0)
        b_extra = case[best_mode].get('extra', 0)
        if b_matched > a_matched or b_extra < a_extra:
            worst_case_changes.append({
                'case': case['name'],
                'baseline_matched': a_matched, 'candidate_matched': b_matched,
                'baseline_extra': a_extra, 'candidate_extra': b_extra,
            })

    return {
        'selected_scoring': best_mode,
        'mode_scores': dict(mode_scores),
        'improvements_on_baseline': worst_case_changes,
        'rationale': (
            f"Selected '{best_mode}' based on adversarial fixture scoring "
            f"(reward correct, penalise extra). Score vs baseline: "
            f"{mode_scores[best_mode]:.1f} vs {baseline_score:.1f}."
        ),
        'caveat': (
            'This selection is based on controlled adversarial cases only. '
            'Measure on the acoustic baseline before deploying any change.'
        ),
    }


def _build_summary(report):
    modes = report['scoring_modes_tested']
    labels = report['scoring_labels']
    cases = report['adversarial_cases']
    rec = report['recommendation']

    rows = ['| Case | ' + ' | '.join(labels.get(m, m) for m in modes) + ' |']
    rows.append('|---|' + '---|' * len(modes))
    for case in cases:
        cells = []
        for mode in modes:
            m = case.get(mode, {})
            cells.append(f"F1={m.get('f1', 0):.2f} (+{m.get('matched', 0)} -{m.get('extra', 0)})")
        rows.append('| ' + case['name'] + ' | ' + ' | '.join(cells) + ' |')

    bc = report.get('baseline_other_stem_comparison', {})
    bc_rows = []
    if bc:
        bc_rows.append('\n## Baseline Other-Stem Comparison (synthetic fixture after clean)')
        bc_rows.append('| Mode | F1 | Matched | Extra |')
        bc_rows.append('|---|---|---|---|')
        for mode in modes:
            m = bc.get(mode, {})
            bc_rows.append(f"| {labels.get(mode, mode)} | {m.get('f1', 0):.4f} | "
                           f"{m.get('matched', 0)} | {m.get('extra', 0)} |")

    return f"""# Accompaniment Scoring Comparison (Phase 3)

## Adversarial Case Results (matched correct, -extra incorrect)

{chr(10).join(rows)}

{chr(10).join(bc_rows)}

## Recommendation

**Selected mode:** `{rec['selected_scoring']}`

{rec['rationale']}

**Caveat:** {rec['caveat']}

### Improvements Over Baseline (A: duration×velocity)

{chr(10).join('- ' + str(c) for c in rec['improvements_on_baseline']) if rec['improvements_on_baseline'] else 'None — baseline (A) is not outperformed on these cases.'}
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=None,
                        help='Path to acoustic-trace-report.json for other-stem baseline.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.baseline, args.output)
