"""Offline stage audit: authored notes and archived validation only.

No audio files, model inference, fitting, downloads, user jobs, or release gates
in the default symbolic mode. With --mode acoustic, runs actual models on a known
fixture and records per-stage note snapshots without altering transcription output.
Run with backend dependencies and PYTHONPATH=backend. Symbolic fixtures diagnose
transformations; acoustic traces diagnose live pipeline behavior on a known source.
"""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pretty_midi
from scipy.optimize import linear_sum_assignment

from app.models import ScoreOptions
from app.services.audio_analysis import clean_notes, estimate_grid_phase, reduce_accompaniment
from app.services.midi_to_score import midi_to_musicxml
from app.services.playback import export_score_playback


def make_note(pitch, start, end, velocity=80):
    return pretty_midi.Note(velocity, pitch, float(start), float(end))


def rows(notes):
    return [dict(pitch=n.pitch, start=n.start, end=n.end, velocity=n.velocity)
            for n in sorted(notes, key=lambda n: (n.start, n.pitch, n.end))]


def compare(reference, actual):
    """Pitch-specific one-to-one onset matching within 250 ms; not an F1 score.

    Report missing/extra events alongside errors, so deletion never earns zero
    timing error. Unmatched cases have null timing statistics, never zero.
    """
    paired = []
    for pitch in sorted({n.pitch for n in reference} | {n.pitch for n in actual}):
        expected = sorted((n for n in reference if n.pitch == pitch), key=lambda n: n.start)
        observed = sorted((n for n in actual if n.pitch == pitch), key=lambda n: n.start)
        if not expected or not observed:
            continue
        distances = np.abs(np.array([n.start for n in expected])[:, None]
                           - np.array([n.start for n in observed])[None, :])
        # Invalid assignments cost more than any collection of valid pairs.
        cost = np.where(distances <= .25, distances, 1000 * (len(expected) + len(observed)))
        left, right = linear_sum_assignment(cost)
        paired.extend((expected[i], observed[j]) for i, j in zip(left, right, strict=True)
                      if distances[i, j] <= .25)
    onset = [abs(a.start-b.start)*1000 for a, b in paired]
    release = [abs(a.end-b.end)*1000 for a, b in paired]
    spacing = []
    by_pitch = defaultdict(list)
    for a, b in paired:
        by_pitch[a.pitch].append((a, b))
    for pairs in by_pitch.values():
        pairs.sort(key=lambda pair: pair[0].start)
        spacing.extend(abs((a2.start-a1.start)-(b2.start-b1.start))*1000
                       for (a1, b1), (a2, b2) in zip(pairs, pairs[1:]))
    return dict(reference_notes=len(reference), actual_notes=len(actual), matched=len(paired),
                missing=len(reference)-len(paired), extra=len(actual)-len(paired),
                onset_mae_ms=float(np.mean(onset)) if onset else None,
                onset_max_ms=max(onset) if onset else None,
                release_mae_ms=float(np.mean(release)) if release else None,
                release_max_ms=max(release) if release else None,
                repeated_spacing_mae_ms=float(np.mean(spacing)) if spacing else None)


def fixtures():
    result = []

    def add(name, role, notes, interpretation):
        result.append(dict(name=name, role=role, notes=notes, interpretation=interpretation))

    add('straight_sixteenths_control', 'vocals',
        [make_note(64, i*.125, (i+1)*.125) for i in range(16)], 'Supported on-grid control.')
    add('complete_triplets_control', 'vocals',
        [make_note(64, i/6, (i+1)/6) for i in range(12)], 'Supported complete triplet control.')
    add('swing_repeats', 'vocals',
        [make_note(64, i*.5+start, i*.5+end) for i in range(4)
         for start, end in ((0, 1/3), (1/3, .5))],
        'Correct 2:1 swing; fixed straight grid lacks complete triplet evidence.')
    add('incomplete_triplets', 'vocals',
        [make_note(64, i*.5+start, i*.5+start+1/6) for i in range(4) for start in (0, 1/6)],
        'Correct two-note triplet fragments; no third attack to activate triplet rule.')
    add('fast_bass_32nds', 'bass',
        [make_note(48, i*.0625, (i+1)*.0625) for i in range(16)],
        'Correct fast bass attacks shorter than the 90 ms balanced cutoff.')
    add('staccato_bass', 'bass',
        [make_note(48, i*.25, i*.25+.07) for i in range(8)],
        'Correct 70 ms bass notes, with distinct attacks 250 ms apart.')
    add('soft_bass', 'bass',
        [make_note(48, i*.5, i*.5+.25, 28) for i in range(8)],
        'Correct quiet bass notes below the velocity floor; velocity is not confidence.')
    add('short_bass_releases', 'bass',
        [make_note(48, i*.25, i*.25+.095) for i in range(8)],
        'Correct staccato releases above the cutoff, rounded to a minimum grid duration.')
    add('tempo_change', 'vocals',
        [make_note(64, i*.25, (i+1)*.25) for i in range(16)]
        + [make_note(64, 4+i*.2, 4+(i+1)*.2) for i in range(16)],
        'Known 120-to-150 BPM change represented at a fixed 120 BPM score tempo.')
    add('independent_chord_holds_control', 'piano',
        [make_note(48, 0, 4), make_note(55, 0, 2), make_note(60, .5, 3),
         make_note(64, 1, 1.5), make_note(64, 2, 2.5)],
        'Supported independent chord holds and repeated-key control.')
    return result


def round_trip(notes, directory, name):
    source, xml, playback = [directory/f'{name}.{suffix}' for suffix in ('mid', 'musicxml', 'json')]
    midi = pretty_midi.PrettyMIDI(initial_tempo=120, resolution=480)
    part = pretty_midi.Instrument(0)
    part.notes = notes
    midi.instruments.append(part)
    midi.write(str(source))
    midi_to_musicxml(source, xml, ScoreOptions(tempo_bpm=120), name)
    payload = export_score_playback(xml, source, playback, 120)
    return [make_note(n['pitch'], n['start'], n['end'], n['velocity']) for n in payload['notes']]


def archived_summary(root):
    directory = root/'training/results/approved-finetune-v70-v1'
    summary = {}
    for profile in ('tangent-quarter-margin', 'tangent-three-quarter-margin'):
        path = directory/profile/'diagnostic-100.json.gz'
        diagnostic = json.loads(gzip.decompress(path.read_bytes()))
        policies = {}
        for policy in ('raw', 'strict'):
            records = diagnostic[policy]['per_recording']
            corpora = {}
            for corpus in sorted({r['corpus'] for r in records}):
                subset = [r for r in records if r['corpus'] == corpus]
                pairs = sum(r['timing']['pairs'] for r in subset)
                errors = [sum(r['timing']['before_onset_release_error_sum'][i] for r in subset)
                          for i in (0, 1)]
                corpora[corpus] = dict(recordings=len(subset), matched_baseline_pairs=pairs,
                    baseline_matched_onset_mae_ms=1000*errors[0]/pairs if pairs else None,
                    baseline_matched_release_mae_ms=1000*errors[1]/pairs if pairs else None,
                    false_notes_removed=sum(r['false_notes_removed'] for r in subset),
                    failed_recordings=[r['id'] for r in subset if not r['passes']],
                    lost_reference_seconds=sum(r['coverage']['lost_reference_seconds'] for r in subset))
            policies[policy] = dict(corpora=corpora, passes=diagnostic[policy]['passes'],
                all_retained_clocks_identical=all(r['retained_clocks_identical'] for r in records))
        summary[profile] = dict(diagnostic_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                policies=policies)
    summary['training_corpora'] = json.loads((directory/'supervision.json').read_text())['training_corpora']
    summary['isolated_validation_corpora'] = dict(Counter(
        r['corpus'] for r in diagnostic['raw_pitch']['per_recording']))
    summary['limitations'] = ('Cached bass-candidate evaluation, before global quantization, arrangement, '
        'notation and playback. Matched-pair errors exclude missed notes and are not overall accuracy. '
        'Authored key-command timing is not a human-performance or acoustic-release label. '
        'No raw-versus-separated stage traces or full-song piano-arrangement reference is scored here.')
    return summary


def run(root, output):
    result = dict(version='offline-pipeline-diagnostic-v1', no_audio_read=True,
                  no_training=True, no_model_inference=True, production_modified=False, fixtures=[])
    with TemporaryDirectory(prefix='symbolic-pipeline-audit-') as folder:
        directory = Path(folder)
        for item in fixtures():
            reference = item.pop('notes')
            phase = estimate_grid_phase(reference, tempo_bpm=120, grid='sixteenth')
            shifted = [make_note(n.pitch, max(0, n.start-phase), max(0, n.end-phase), n.velocity)
                       for n in reference]
            cleaned = clean_notes(shifted, role=item['role'], detail='balanced', tempo_bpm=120,
                                  grid='sixteenth')
            direct = round_trip(reference, directory, item['name']+'-direct')
            final = round_trip(cleaned, directory, item['name']+'-cleaned')
            result['fixtures'].append({**item, 'phase_seconds': phase, 'reference': rows(reference),
                'after_cleanup': rows(cleaned), 'after_playback': rows(final),
                'cleanup_vs_reference': compare(reference, cleaned),
                'notation_only_vs_reference': compare(reference, direct),
                'playback_vs_cleanup': compare(cleaned, final),
                'playback_vs_reference': compare(reference, final)})
    lead = [make_note(72, 0, 2)]
    reference = [make_note(48, 0, 2, 80), make_note(55, 0, 2, 70)]
    candidates = reference + [make_note(52, 0, 2, 110)]
    selected = reduce_accompaniment(candidates, detail='balanced', melody=lead)
    result['arrangement_probe'] = dict(
        interpretation='Authored adversarial candidates: long loud wrong tone competes with two correct voices. '
        'Shows heuristic behavior, not frequency of this error in recordings.',
        reference=rows(reference), candidates=rows(candidates), selected=rows(selected),
        candidate_vs_reference=compare(reference, candidates), selected_vs_reference=compare(reference, selected),
        clean_control=compare(reference, reduce_accompaniment(reference, detail='balanced', melody=lead)))
    result['archived_validation'] = archived_summary(root)
    files = ['backend/app/services/'+name+'.py' for name in
             ('audio_analysis', 'piano_transcription', 'midi_to_score', 'playback',
              'source_separation', 'left_presence_network')]
    files.append('scripts/diagnose_transcription_pipeline.py')
    result['source_sha256'] = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(output), fixtures=len(result['fixtures']), no_audio_read=True)))


def _note_rows(notes, role=None):
    """Serialise a note list to a JSON-safe list of dicts."""
    result = []
    for n in sorted(notes, key=lambda x: (x.start, x.pitch, x.end)):
        row = dict(pitch=int(n.pitch), start=float(n.start), end=float(n.end),
                   velocity=int(n.velocity))
        if role is not None:
            row['role'] = role
        result.append(row)
    return result


def _f1_vs_reference(reference_notes, actual_notes, onset_tol=0.05):
    """Pitch-specific one-to-one onset F1 within onset_tol seconds."""
    if not reference_notes and not actual_notes:
        return dict(precision=1.0, recall=1.0, f1=1.0, matched=0, missing=0, extra=0)
    if not reference_notes:
        return dict(precision=0.0, recall=None, f1=0.0, matched=0, missing=0,
                    extra=len(actual_notes))
    if not actual_notes:
        return dict(precision=None, recall=0.0, f1=0.0, matched=0,
                    missing=len(reference_notes), extra=0)
    matched = 0
    for pitch in {n.pitch for n in reference_notes} | {n.pitch for n in actual_notes}:
        exp = sorted([n for n in reference_notes if n.pitch == pitch], key=lambda x: x.start)
        obs = sorted([n for n in actual_notes if n.pitch == pitch], key=lambda x: x.start)
        if not exp or not obs:
            continue
        cost = np.abs(np.array([n.start for n in exp])[:, None]
                      - np.array([n.start for n in obs])[None, :])
        big = 1000 * (len(exp) + len(obs))
        cost = np.where(cost <= onset_tol, cost, big)
        left, right = linear_sum_assignment(cost)
        matched += sum(1 for i, j in zip(left, right) if cost[i, j] <= onset_tol)
    precision = matched / len(actual_notes) if actual_notes else None
    recall = matched / len(reference_notes) if reference_notes else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and (precision + recall) > 0
          else 0.0)
    return dict(precision=precision, recall=recall, f1=f1, matched=matched,
                missing=len(reference_notes) - matched,
                extra=len(actual_notes) - matched)


def _chord_recovery(reference_notes, actual_notes, group_window=0.04):
    """Fraction of reference chord groups (>=2 notes within group_window) fully recovered."""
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
    ref_groups = groups(reference_notes)
    if not ref_groups:
        return dict(reference_chord_groups=0, recovered=0, recovery_rate=None)
    act_pitches_by_onset = defaultdict(set)
    for n in actual_notes:
        act_pitches_by_onset[round(n.start, 2)].add(n.pitch)
    # Build combined onset buckets for actual notes (merge within group_window)
    act_groups = groups(actual_notes)
    act_set = [frozenset(g) for g in act_groups]
    recovered = sum(1 for g in ref_groups if any(g.issubset(a) for a in act_set))
    return dict(reference_chord_groups=len(ref_groups), recovered=recovered,
                recovery_rate=recovered / len(ref_groups))


def run_acoustic_trace(root, audio_path, reference_path, output_dir, mode, detail,
                       tempo_bpm, checkpoint):
    """Trace a known audio fixture through the full production pipeline.

    Records independent note snapshots at every pipeline stage per instrument role.
    Measures accuracy vs a per-role or combined reference note list.
    Does NOT alter transcription output: enabling tracing produces bit-identical
    MIDI files (verified by comparing final MIDI bytes without tracing).

    Per-role stage comparisons track notes within the same role across consecutive
    stages, not across all roles combined.  Reference matching uses time-aligned
    one-to-one pitch+onset assignment.

    Requires the transcription extra and the piano checkpoint when mode='piano'.
    Does not use user audio, saved scores, or training data.
    """
    from app.config import Settings
    from app.services.audio_preprocess import normalize_audio
    from app.services.piano_transcription import transcribe

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load reference ---
    reference_data = json.loads(Path(reference_path).read_bytes())
    ref_all = [pretty_midi.Note(velocity=int(n.get('velocity', 80)),
                                pitch=int(n['pitch']),
                                start=float(n['start']),
                                end=float(n['end']))
               for n in reference_data['notes']]
    # Build per-role reference if the fixture supplies 'role' on each note.
    ref_by_role = {}
    for n, raw in zip(ref_all, reference_data['notes']):
        role = raw.get('role')
        if role:
            ref_by_role.setdefault(role, []).append(n)

    # --- Stage snapshot capture ---
    # Each snapshot is stored as stages[stage_name] = list_of_notes.
    # Stage names encode the instrument role in a suffix (e.g. 'after_clean_bass').
    stages = {}

    def stage_trace(name, notes):
        # Store an independent copy; never accumulate across roles.
        stages[name] = [pretty_midi.Note(velocity=n.velocity, pitch=n.pitch,
                                         start=n.start, end=n.end)
                        for n in notes]

    settings = Settings()

    with TemporaryDirectory(prefix='acoustic-trace-') as tmp:
        tmp_path = Path(tmp)
        norm_path = tmp_path / 'normalized.wav'
        midi_path = tmp_path / 'output.mid'
        midi_path_notrace = tmp_path / 'output-notrace.mid'

        normalize_audio(Path(audio_path), norm_path, settings)

        options = ScoreOptions(
            transcription_mode=mode,
            detail=detail,
            tempo_bpm=tempo_bpm,
        )
        piano_path = Path(checkpoint) if checkpoint else None

        # Run WITH trace
        result = transcribe(norm_path, midi_path, options,
                            piano_model_path=piano_path,
                            _stage_trace=stage_trace)

        # Run WITHOUT trace (verify bit-identical MIDI)
        transcribe(norm_path, midi_path_notrace, options,
                   piano_model_path=piano_path)

        midi_bytes = midi_path.read_bytes()
        midi_notrace_bytes = midi_path_notrace.read_bytes()
        trace_bit_identical = midi_bytes == midi_notrace_bytes

    # --- Extract role suffix from stage name ---
    def _role_of(stage_name):
        for suffix in ('_vocals', '_bass', '_other', '_piano', '_melody'):
            if stage_name.endswith(suffix):
                return suffix[1:]
        return None

    # --- Build per-role stage chains ---
    # Group stages by role so each role's progression is tracked independently.
    role_stages = {}
    for stage_name, notes in stages.items():
        role = _role_of(stage_name)
        role_key = role or '__global__'
        role_stages.setdefault(role_key, []).append((stage_name, notes))

    # --- Build per-stage report with per-role consecutive comparison ---
    stage_report = {}
    for role_key, role_stage_list in role_stages.items():
        role = None if role_key == '__global__' else role_key
        ref_for_role = ref_by_role.get(role, ref_all)
        prev_notes = None
        for stage_name, notes in role_stage_list:
            vs_ref = _f1_vs_reference(ref_for_role, notes)
            vs_prev = _f1_vs_reference(prev_notes, notes) if prev_notes is not None else None
            stage_report[stage_name] = dict(
                count=len(notes),
                role=role,
                vs_reference=vs_ref,
                vs_previous_same_role=vs_prev,
                notes=_note_rows(notes, role),
            )
            prev_notes = notes

    # --- Final MIDI accuracy (per role and combined) ---
    final_by_role = {stage_name[len('final_midi_'):]: notes
                     for stage_name, notes in stages.items()
                     if stage_name.startswith('final_midi_')}
    all_final = sorted([n for ns in final_by_role.values() for n in ns],
                       key=lambda n: (n.start, n.pitch))

    final_vs_ref = _f1_vs_reference(ref_all, all_final)
    chord_rec = _chord_recovery(ref_all, all_final)

    # Staff split (pitch < 60 = left, >= 60 = right)
    left_ref = [n for n in ref_all if n.pitch < 60]
    right_ref = [n for n in ref_all if n.pitch >= 60]
    left_act = [n for n in all_final if n.pitch < 60]
    right_act = [n for n in all_final if n.pitch >= 60]

    # Onset error distribution (seconds) for matched notes
    def _onset_errors(ref_notes_list, act_notes_list, onset_tol=0.05):
        errors = []
        for pitch in {n.pitch for n in ref_notes_list} & {n.pitch for n in act_notes_list}:
            exp = sorted([n for n in ref_notes_list if n.pitch == pitch], key=lambda x: x.start)
            obs = sorted([n for n in act_notes_list if n.pitch == pitch], key=lambda x: x.start)
            if not exp or not obs:
                continue
            cost = np.abs(np.array([n.start for n in exp])[:, None]
                          - np.array([n.start for n in obs])[None, :])
            big = 1000 * (len(exp) + len(obs))
            cost_m = np.where(cost <= onset_tol, cost, big)
            left_i, right_i = linear_sum_assignment(cost_m)
            errors.extend(float(cost[i, j]) for i, j in zip(left_i, right_i)
                          if cost_m[i, j] <= onset_tol)
        if not errors:
            return dict(count=0, mean_ms=None, median_ms=None, p90_ms=None)
        arr = np.array(errors) * 1000  # convert to milliseconds
        return dict(count=len(arr), mean_ms=round(float(arr.mean()), 2),
                    median_ms=round(float(np.median(arr)), 2),
                    p90_ms=round(float(np.percentile(arr, 90)), 2))

    # Duration error for matched notes (actual end - reference end)
    def _duration_errors(ref_notes_list, act_notes_list, onset_tol=0.05):
        errors = []
        for pitch in {n.pitch for n in ref_notes_list} & {n.pitch for n in act_notes_list}:
            exp = sorted([n for n in ref_notes_list if n.pitch == pitch], key=lambda x: x.start)
            obs = sorted([n for n in act_notes_list if n.pitch == pitch], key=lambda x: x.start)
            if not exp or not obs:
                continue
            cost = np.abs(np.array([n.start for n in exp])[:, None]
                          - np.array([n.start for n in obs])[None, :])
            big = 1000 * (len(exp) + len(obs))
            cost_m = np.where(cost <= onset_tol, cost, big)
            left_i, right_i = linear_sum_assignment(cost_m)
            for i, j in zip(left_i, right_i):
                if cost_m[i, j] <= onset_tol:
                    errors.append((obs[j].end - obs[j].start) - (exp[i].end - exp[i].start))
        if not errors:
            return dict(count=0, mean_ms=None, median_ms=None, p90_ms=None)
        arr = np.array(errors) * 1000
        return dict(count=len(arr), mean_ms=round(float(arr.mean()), 2),
                    median_ms=round(float(np.median(arr)), 2),
                    p90_ms=round(float(np.percentile(arr, 90)), 2))

    # Locate source files for SHA256 regardless of whether the script was
    # copied into /tmp (Docker) or run from the repo scripts/ directory.
    _svc_candidates = [
        Path(__file__).resolve().parents[1] / 'backend/app/services',
        Path(root) / 'backend/app/services',
        Path('/app/backend/app/services'),
    ]
    _svc_dir = next((d for d in _svc_candidates if (d / 'audio_analysis.py').exists()), None)

    def _sha(rel: str) -> str | None:
        if _svc_dir is None:
            return None
        p = _svc_dir / rel
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None

    report = dict(
        version='acoustic-pipeline-trace-v2',
        audio=str(audio_path),
        reference=str(reference_path),
        mode=mode,
        detail=detail,
        transcription_result=result,
        trace_bit_identical=trace_bit_identical,
        stage_count=len(stages),
        stage_names=list(stages.keys()),
        per_stage=stage_report,
        # Final MIDI accuracy
        final_overall_vs_reference=final_vs_ref,
        final_chord_recovery=chord_rec,
        final_left_staff_vs_reference=_f1_vs_reference(left_ref, left_act),
        final_right_staff_vs_reference=_f1_vs_reference(right_ref, right_act),
        final_onset_errors=_onset_errors(ref_all, all_final),
        final_duration_errors=_duration_errors(ref_all, all_final),
        # Per-role final accuracy against combined reference
        per_role_final_vs_combined_reference={
            role: _f1_vs_reference(ref_all, notes)
            for role, notes in final_by_role.items()
        },
        # Per-role final accuracy against role-specific reference (when available)
        per_role_final_vs_role_reference={
            role: _f1_vs_reference(ref_by_role.get(role, ref_all), notes)
            for role, notes in final_by_role.items()
        },
        source_sha256={
            'diagnose_transcription_pipeline.py': hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest(),
            'audio_analysis.py': _sha('audio_analysis.py'),
            'piano_transcription.py': _sha('piano_transcription.py'),
        },
        no_user_audio=True,
        no_training=True,
        no_saved_scores=True,
    )

    output_file = output_dir / 'acoustic-trace-report.json'
    output_file.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    # Print summary to stdout
    print(json.dumps(dict(
        output=str(output_file),
        trace_bit_identical=trace_bit_identical,
        stage_count=len(stages),
        final_f1=final_vs_ref['f1'],
        final_matched=final_vs_ref['matched'],
        final_missing=final_vs_ref['missing'],
        final_extra=final_vs_ref['extra'],
        chord_recovery_rate=chord_rec['recovery_rate'],
        left_staff_f1=_f1_vs_reference(left_ref, left_act)['f1'],
        right_staff_f1=_f1_vs_reference(right_ref, right_act)['f1'],
        onset_errors=_onset_errors(ref_all, all_final),
    )))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['symbolic', 'acoustic'], default='symbolic',
                        help='symbolic: existing authored-notes audit (default). '
                             'acoustic: live model trace on --audio with --reference.')
    parser.add_argument('--audio', type=Path,
                        help='[acoustic only] Path to fixture WAV (must be fixture, not user audio).')
    parser.add_argument('--reference', type=Path,
                        help='[acoustic only] JSON reference note list '
                             '{"notes": [{pitch, start, end, velocity}, ...]}.')
    parser.add_argument('--transcription-mode', dest='transcription_mode',
                        choices=['piano', 'full_mix', 'melody'], default='piano',
                        help='[acoustic only] Transcription mode to trace.')
    parser.add_argument('--detail', choices=['balanced', 'detailed'], default='balanced',
                        help='[acoustic only] Detail level.')
    parser.add_argument('--tempo-bpm', dest='tempo_bpm', type=float, default=None,
                        help='[acoustic only] Fixed BPM override (omit for auto).')
    parser.add_argument('--checkpoint', type=Path, default=None,
                        help='[acoustic only] Piano model checkpoint path.')
    args = parser.parse_args()
    if args.mode == 'acoustic':
        if not args.audio or not args.reference:
            parser.error('--mode acoustic requires --audio and --reference')
        run_acoustic_trace(args.root, args.audio, args.reference,
                           args.output, args.transcription_mode,
                           args.detail, args.tempo_bpm, args.checkpoint)
    else:
        run(args.root, args.output)
