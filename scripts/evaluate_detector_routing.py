"""Extend the existing detector comparison with voice-limit and staff-split analysis.

Uses already-committed per-work metrics from docs/diagnostics/chord-notes-v1/
piano-detector-comparison.json and the reference notes embedded in
training/results/musicnet-anchor-v33-v1/observation-manifest.json.

Does NOT run new model inference, download audio, or use user recordings.
No reserved works are opened.  Run from the repository root with backend deps:

  PYTHONPATH=backend python scripts/evaluate_detector_routing.py \
    --root . --output docs/diagnostics/detector-routing-v1

Produces:
  detector-routing-v1/report.json  — full analysis
  detector-routing-v1/summary.md   — human-readable decision table

WHAT THIS MEASURES
- Voice-limit survival: how many reference notes survive reduce_accompaniment
  under two configurations (2 voices with melody, 3 voices without melody).
  Each of the 15 development excerpts is evaluated independently and the
  per-excerpt counts are aggregated afterward to avoid artificial polyphony.
- Staff-split reference counts: left staff (pitch < 60) and right (pitch >= 60).
- Existing detector upstream metrics (note F1, chord recall) from committed report.

WHAT THIS DOES NOT MEASURE
- Separated-stem performance (requires audio running through Demucs + detector)
- Mixed-instrument song performance (solo-piano only)
- Production full-pipeline accuracy including vocal melody and cleanup
- Post-arrangement detector accuracy (not computable without actual detector outputs)

The absence of separated-stem data means the routing recommendation applies to
solo-piano accompaniment only, not arbitrary songs.  A full recommendation
requires the acoustic trace tool on live separated audio.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pretty_midi


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def _as_notes(events):
    """Convert [[start, end, pitch, velocity], ...] or [[start, end, pitch], ...] to Note list."""
    result = []
    for row in events:
        row = list(row)
        vel = int(row[3]) if len(row) > 3 else 80
        result.append(pretty_midi.Note(velocity=vel, pitch=int(row[2]),
                                       start=float(row[0]), end=float(row[1])))
    return result


def _melody_from_excerpt(notes):
    """Return melody candidates: highest-pitch notes that have an onset in each second.

    Uses a local-window approach rather than selecting the globally highest pitch,
    which would be unrepresentative in excerpts with brief high-register passages.
    Uses the median of the top-pitch-per-second to identify the leading voice.
    """
    if not notes:
        return []
    # Bin notes into 0.5-second windows; take the highest pitch per window.
    bins = {}
    for n in notes:
        b = int(n.start * 2)
        if b not in bins or n.pitch > bins[b]:
            bins[b] = n.pitch
    if not bins:
        return notes[:0]
    # The melody pitch is the median of per-window maxima.
    melody_pitch = int(np.median(list(bins.values())))
    # Return all notes within 2 semitones of the melody pitch.
    return [n for n in notes if abs(n.pitch - melody_pitch) <= 2]


def _voice_limit_survival_excerpt(notes):
    """Apply reduce_accompaniment to a single excerpt and return (candidates, survived).

    With-melody: melody is approximated; voice limit is 2 (production default).
    Without melody: all notes are accompaniment candidates; voice limit is 3.
    Both results are returned.
    """
    from app.services.audio_analysis import reduce_accompaniment
    melody = _melody_from_excerpt(notes)
    # With melody: exclude melody notes from the accompaniment candidate pool.
    melody_set = set(id(n) for n in melody)
    candidates_with = [n for n in notes if id(n) not in melody_set]
    if candidates_with:
        survived_with = reduce_accompaniment(candidates_with, detail='balanced', melody=melody)
    else:
        survived_with = []
    # Without melody: all notes are accompaniment candidates.
    if notes:
        survived_without = reduce_accompaniment(list(notes), detail='balanced', melody=None)
    else:
        survived_without = []
    return (len(candidates_with), len(survived_with),
            len(notes), len(survived_without))


def _staff_split(notes):
    """Split notes into left (pitch < 60) and right (pitch >= 60) staff."""
    left = [n for n in notes if n.pitch < 60]
    right = [n for n in notes if n.pitch >= 60]
    return left, right


def _f1_from_metrics(tp, predicted, reference):
    if predicted + reference == 0:
        return None
    return 2 * tp / (predicted + reference)


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def run(root, output_dir):
    root = Path(root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load existing detector comparison ---
    comparison_path = root / 'docs/diagnostics/chord-notes-v1/piano-detector-comparison.json'
    if not comparison_path.exists():
        raise FileNotFoundError(f'Missing comparison report: {comparison_path}')
    comparison = json.loads(comparison_path.read_bytes())
    comparison_sha = digest(comparison_path)

    # --- Load reference notes from observation manifest ---
    obs_manifest_path = (root / 'training/results/musicnet-anchor-v33-v1'
                         / 'observation-manifest.json')
    if not obs_manifest_path.exists():
        raise FileNotFoundError(f'Missing observation manifest: {obs_manifest_path}')
    obs_manifest = json.loads(obs_manifest_path.read_bytes())
    obs_sha = digest(obs_manifest_path)

    validation_items = [i for i in obs_manifest['items'] if i['group'] == 'validation']
    if len(validation_items) != 15:
        raise ValueError(f'Expected 15 validation items, got {len(validation_items)}')

    # --- Evaluate each excerpt INDEPENDENTLY ---
    # Critical: excerpts from the same work share the same time range (each is 0–20 s).
    # Combining them before reduce_accompaniment would create artificial polyphony and
    # misrepresent the voice-limit effect.  We evaluate per-excerpt and aggregate counts.
    per_excerpt_rows = []
    for item in validation_items:
        notes = _as_notes(item['reference'])
        left, right = _staff_split(notes)
        (cands_with, surv_with, cands_without, surv_without) = \
            _voice_limit_survival_excerpt(notes)
        per_excerpt_rows.append({
            'id': item['id'],
            'work': item['source_group'],
            'excerpt_index': item.get('source_excerpt_index', 0),
            'reference_notes': len(notes),
            'left_staff_reference': len(left),
            'right_staff_reference': len(right),
            'accompaniment_candidates_with_melody': cands_with,
            'survived_voice_limit_with_melody_2': surv_with,
            'survival_rate_with_melody': round(surv_with / max(1, cands_with), 3),
            'accompaniment_candidates_without_melody': cands_without,
            'survived_voice_limit_without_melody_3': surv_without,
            'survival_rate_without_melody': round(surv_without / max(1, cands_without), 3),
        })

    # Aggregate across all 15 excerpts
    total_ref = sum(r['reference_notes'] for r in per_excerpt_rows)
    total_left = sum(r['left_staff_reference'] for r in per_excerpt_rows)
    total_right = sum(r['right_staff_reference'] for r in per_excerpt_rows)
    total_cands_with = sum(r['accompaniment_candidates_with_melody'] for r in per_excerpt_rows)
    total_surv_with = sum(r['survived_voice_limit_with_melody_2'] for r in per_excerpt_rows)
    total_cands_without = sum(r['accompaniment_candidates_without_melody'] for r in per_excerpt_rows)
    total_surv_without = sum(r['survived_voice_limit_without_melody_3'] for r in per_excerpt_rows)

    survival_rate_with = total_surv_with / max(1, total_cands_with)
    survival_rate_without = total_surv_without / max(1, total_cands_without)

    # Per-work aggregation (for display)
    per_work_rows = {}
    for r in per_excerpt_rows:
        w = r['work']
        if w not in per_work_rows:
            per_work_rows[w] = dict(work=w, excerpts=0, reference_notes=0,
                                     cands_with=0, surv_with=0,
                                     cands_without=0, surv_without=0)
        per_work_rows[w]['excerpts'] += 1
        per_work_rows[w]['reference_notes'] += r['reference_notes']
        per_work_rows[w]['cands_with'] += r['accompaniment_candidates_with_melody']
        per_work_rows[w]['surv_with'] += r['survived_voice_limit_with_melody_2']
        per_work_rows[w]['cands_without'] += r['accompaniment_candidates_without_melody']
        per_work_rows[w]['surv_without'] += r['survived_voice_limit_without_melody_3']

    work_rows_display = [
        {
            'work': v['work'],
            'excerpts': v['excerpts'],
            'reference_notes': v['reference_notes'],
            'survival_rate_with_melody': round(v['surv_with'] / max(1, v['cands_with']), 3),
            'survival_rate_without_melody': round(v['surv_without'] / max(1, v['cands_without']), 3),
        }
        for v in sorted(per_work_rows.values(), key=lambda x: x['work'])
    ]

    # --- Existing upstream detector metrics ---
    cr = comparison.get('common_register', {})
    bp_raw = cr.get('basic_pitch_raw', comparison.get('basic_pitch_raw', {})).get('aggregate', {})
    bp_v9 = cr.get('released_accompaniment_verifier',
                   comparison.get('released_accompaniment_verifier', {})).get('aggregate', {})
    piano_crnn = cr.get('dedicated_piano_detector',
                        comparison.get('dedicated_piano_detector', {})).get('aggregate', {})

    # --- Build report ---
    report = {
        'version': 'detector-routing-v2',
        'source_comparison_sha256': comparison_sha,
        'source_manifest_sha256': obs_sha,
        'script_sha256': digest(Path(__file__)),
        'methodology': (
            'Each of the 15 development excerpts is evaluated independently. '
            'Per-excerpt note counts are summed after reduce_accompaniment runs '
            'on each excerpt separately, avoiding artificial polyphony from '
            'combined same-work excerpts.'
        ),
        'no_audio_inference': True,
        'no_user_audio_or_scores': True,
        'reserved_works_untouched': True,
        'scope': (
            'Solo-piano development set only. Does not cover separated stems, '
            'mixed instruments, or the production vocal+bass+accompaniment pipeline.'
        ),

        # --- Part 1: Upstream detector metrics (from committed comparison) ---
        'upstream_detector_metrics': {
            'basic_pitch_raw': bp_raw,
            'basic_pitch_plus_v9_verifier': bp_v9,
            'dedicated_piano_crnn': piano_crnn,
            'advantage_crnn_vs_bp_v9': {
                'f1_delta': round(piano_crnn.get('f1', 0) - bp_v9.get('f1', 0), 4),
                'complete_chord_recall_delta': round(
                    piano_crnn.get('complete_chord_recall', 0)
                    - bp_v9.get('complete_chord_recall', 0), 4),
                'false_positives_delta': (
                    piano_crnn.get('false_positives', 0)
                    - bp_v9.get('false_positives', 0)),
                'true_positives_delta': (
                    piano_crnn.get('tp', 0)
                    - bp_v9.get('tp', 0)),
            },
            'note': (
                'Upstream metrics are from docs/diagnostics/chord-notes-v1/'
                'piano-detector-comparison.json (committed; solo-piano only). '
                'Post-arrangement detector accuracy is not computed here because '
                'actual detector outputs are needed; multiplying aggregate metrics '
                'by retention rates is not a valid method.'
            ),
        },

        # --- Part 2: Voice-limit survival (per-excerpt independent evaluation) ---
        'voice_limit_analysis': {
            'excerpts_evaluated': len(per_excerpt_rows),
            'reference_notes_total': total_ref,
            'left_staff_reference': total_left,
            'right_staff_reference': total_right,
            'with_melody_voice_limit': 2,
            'without_melody_voice_limit': 3,
            'accompaniment_candidates_with_melody': total_cands_with,
            'survived_with_melody': total_surv_with,
            'survival_rate_with_melody': round(survival_rate_with, 3),
            'accompaniment_candidates_without_melody': total_cands_without,
            'survived_without_melody': total_surv_without,
            'survival_rate_without_melody': round(survival_rate_without, 3),
            'per_work': work_rows_display,
            'per_excerpt': per_excerpt_rows,
        },

        # --- Part 3: Staff split ---
        'staff_split_reference': {
            'left_staff_notes': total_left,
            'right_staff_notes': total_right,
            'left_staff_pct': round(total_left / max(1, total_ref), 3),
            'right_staff_pct': round(total_right / max(1, total_ref), 3),
        },

        # --- Part 4: Decision ---
        'decision': _build_decision(bp_v9, piano_crnn, survival_rate_with, survival_rate_without),
    }

    report_path = output_dir / 'report.json'
    write(report_path, report)

    # --- Write summary ---
    summary = _build_summary(report)
    (output_dir / 'summary.md').write_text(summary)

    print(json.dumps({
        'output': str(report_path),
        'crnn_f1_advantage': report['upstream_detector_metrics']['advantage_crnn_vs_bp_v9']['f1_delta'],
        'chord_recovery_advantage': report['upstream_detector_metrics']['advantage_crnn_vs_bp_v9']['complete_chord_recall_delta'],
        'survival_rate_with_melody': round(survival_rate_with, 3),
        'survival_rate_without_melody': round(survival_rate_without, 3),
        'decision': report['decision']['recommendation'],
    }))
    return report


def _build_decision(bp_v9, piano_crnn, survival_with, survival_without):
    crnn_f1 = piano_crnn.get('f1', 0)
    bp_f1 = bp_v9.get('f1', 0)
    crnn_chord = piano_crnn.get('complete_chord_recall', 0)
    bp_chord = bp_v9.get('complete_chord_recall', 0)
    crnn_fp = piano_crnn.get('false_positives', 0)
    bp_fp = bp_v9.get('false_positives', 0)
    f1_delta = crnn_f1 - bp_f1
    chord_delta = crnn_chord - bp_chord
    fp_delta = crnn_fp - bp_fp

    if f1_delta > 0.05 and chord_delta > 0.1 and fp_delta < 0:
        strength = 'strong'
        evidence = 'CRNN improves F1, chord recovery, and false positives simultaneously on solo-piano development data.'
    elif f1_delta > 0.02 and chord_delta > 0.05:
        strength = 'moderate'
        evidence = 'CRNN shows meaningful improvement in F1 and chord recovery on solo-piano data.'
    elif f1_delta > 0 and chord_delta > 0:
        strength = 'weak'
        evidence = 'CRNN shows marginal improvement; evidence is not conclusive.'
    else:
        strength = 'none'
        evidence = 'CRNN does not show clear improvement on this dataset.'

    if survival_with < 0.5:
        voice_note = (
            f'The 2-voice limit retains {100*survival_with:.1f}% of accompaniment candidates. '
            f'A substantial detector improvement could still translate into better output '
            f'because correct notes are more likely to survive scheduling than false detections. '
            f'However, fixing the arrangement scoring objective is an important complementary step.'
        )
    else:
        voice_note = (
            f'Voice-limit survival is {100*survival_with:.1f}% with melody; '
            f'detector improvements would meaningfully carry through to the arrangement.'
        )

    return {
        'evidence_strength_on_solo_piano': strength,
        'evidence_statement': evidence,
        'voice_limit_note': voice_note,
        'missing_evidence': [
            'Separated-stem performance (requires Demucs + detector on actual songs)',
            'Mixed-instrument accompaniment accuracy',
            'False detection rate on non-piano content in separated stems',
            'Production pipeline end-to-end accuracy with real audio',
            'Actual post-arrangement detector accuracy (requires running detectors on audio)',
        ],
        'recommendation': (
            'Investigate arrangement scoring alongside separated-stem detector evaluation'
            if survival_with < 0.5
            else 'Acquire separated-stem test data before routing change'
        ),
        'next_step': (
            'Run acoustic trace tool on the synthetic fixture and MusicNet excerpts '
            'to establish an end-to-end baseline with actual detector outputs. '
            'Then compare arrangement scoring alternatives on those results.'
        ),
    }


def _build_summary(report):
    u = report['upstream_detector_metrics']
    adv = u['advantage_crnn_vs_bp_v9']
    vl = report['voice_limit_analysis']
    dec = report['decision']
    bp = u['basic_pitch_plus_v9_verifier']
    crnn = u['dedicated_piano_crnn']

    return f"""# Detector Routing Analysis — Solo-Piano Development Set (v2)

**Methodology:** Each excerpt evaluated independently; counts aggregated.
Prior v1 incorrectly combined same-work excerpts, overstating polyphony and arrangement loss.

## Upstream Detector Comparison (before arrangement)

| Metric | Basic Pitch + V9 | Piano CRNN | Delta |
|---|---|---|---|
| Note F1 | {bp.get('f1', 0):.4f} | {crnn.get('f1', 0):.4f} | {adv['f1_delta']:+.4f} |
| Complete-chord recall | {bp.get('complete_chord_recall', 0):.4f} | {crnn.get('complete_chord_recall', 0):.4f} | {adv['complete_chord_recall_delta']:+.4f} |
| False positives | {bp.get('false_positives', 0)} | {crnn.get('false_positives', 0)} | {adv['false_positives_delta']:+d} |
| True positives | {bp.get('tp', 0)} | {crnn.get('tp', 0)} | {adv['true_positives_delta']:+d} |

## Voice-Limit Survival (per-excerpt independent evaluation, 15 excerpts)

| Configuration | Candidates | Survived | Survival Rate |
|---|---|---|---|
| 2 voices (with melody, full-mix mode) | {vl['accompaniment_candidates_with_melody']} | {vl['survived_with_melody']} | {vl['survival_rate_with_melody']:.1%} |
| 3 voices (without melody) | {vl['accompaniment_candidates_without_melody']} | {vl['survived_without_melody']} | {vl['survival_rate_without_melody']:.1%} |

**{dec['voice_limit_note']}**

## Per-Work Survival Rates

| Work | Excerpts | With-melody | Without-melody |
|---|---|---|---|
{chr(10).join('| ' + r['work'].split('/')[-1] + ' | ' + str(r['excerpts']) + ' | ' + f"{r['survival_rate_with_melody']:.1%}" + ' | ' + f"{r['survival_rate_without_melody']:.1%}" + ' |' for r in vl['per_work'])}

## Staff Split (reference notes across all 15 excerpts)

| Staff | Notes | Pct |
|---|---|---|
| Left (pitch < 60) | {report['staff_split_reference']['left_staff_notes']} | {report['staff_split_reference']['left_staff_pct']:.1%} |
| Right (pitch ≥ 60) | {report['staff_split_reference']['right_staff_notes']} | {report['staff_split_reference']['right_staff_pct']:.1%} |

## Decision

**Evidence strength on solo-piano data:** {dec['evidence_strength_on_solo_piano']}

{dec['evidence_statement']}

{dec['voice_limit_note']}

**Recommendation:** {dec['recommendation']}

**Next step:** {dec['next_step']}

## Scope Limitations

{chr(10).join('- ' + s for s in dec['missing_evidence'])}

This analysis is limited to 15 development excerpts from 5 solo-piano works (Bach, 
Beethoven, Schubert). It does not measure separated-stem or mixed-song performance,
which is the actual production use case for the other-stem path.  Post-arrangement
detector accuracy is not estimated here — that requires running actual detectors.
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output)
