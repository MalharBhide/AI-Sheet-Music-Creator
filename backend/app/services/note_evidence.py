"""Pitch-relative acoustic evidence for verifying candidate accompaniment notes."""

import numpy as np

FEATURE_VERSION = 'note-evidence-v1'
FEATURE_NAMES = (
    'duration', 'velocity', 'note_mean', 'note_max', 'note_q20', 'note_q80',
    'note_occupancy', 'onset_at_attack', 'onset_max', 'onset_mean',
    'octave_below', 'octave_above', 'fifth_below', 'fifth_above',
    'nineteen_below', 'nineteen_above', 'relative_note', 'polyphony',
    'cqt_mean', 'cqt_max', 'cqt_attack_rise', 'cqt_semitone_below',
    'cqt_semitone_above', 'cqt_octave_below', 'cqt_octave_above', 'cqt_nineteen_below',
)

# Harmonic-series feature names (computed from concurrent MIDI notes, no audio required).
HARMONIC_FEATURE_VERSION = 'harmonic-evidence-v1'
HARMONIC_FEATURE_NAMES = (
    'harmonic_ratio_match',
    'fundamental_present',
    'harmonic_index',
)

# Semitone intervals that correspond to low-order harmonic relationships.
# A note is a potential overtone of a concurrent note if the concurrent note
# lies this many semitones BELOW it.
_HARMONIC_INTERVALS = (12, 7, 4, 3)  # octave, P5, M3, m3
_HARMONIC_WEIGHTS = (1.0, 0.85, 0.70, 0.55)  # confidence per interval


def harmonic_features(notes, onset_window=0.05):
    """Compute harmonic-series features for each note based on concurrent pitches.

    Parameters
    ----------
    notes:
        Iterable of note-like objects with `.pitch`, `.start`, `.end`,
        `.velocity` attributes (MIDI values).
    onset_window:
        Two notes are considered concurrent if their onsets are within this
        many seconds of each other (default 50 ms).

    Returns
    -------
    np.ndarray of shape (len(notes), 3) with columns:
        harmonic_ratio_match  — min-confidence harmonic match [0–1]; 0 means
                                no harmonic relationship found, >0 means at
                                least one concurrent note lies at a harmonic
                                interval below this note.
        fundamental_present   — 1.0 if a note exactly 12 semitones below
                                (octave fundamental) is present, else 0.0.
        harmonic_index        — estimated harmonic index normalised to [0–1]
                                by dividing by 8 (1=fundamental, 2=octave, …).
    """
    note_list = list(notes)
    n = len(note_list)
    if n == 0:
        return np.empty((0, len(HARMONIC_FEATURE_NAMES)), dtype=np.float32)

    pitches = np.array([int(item.pitch) for item in note_list])
    starts = np.array([float(item.start) for item in note_list])

    rows = []
    for i, item in enumerate(note_list):
        pitch = int(item.pitch)
        start = float(item.start)
        # Indices of concurrent notes (excluding the note itself).
        concurrent = np.where(
            (np.abs(starts - start) <= onset_window) & (np.arange(n) != i)
        )[0]
        concurrent_pitches = pitches[concurrent]

        # --- harmonic_ratio_match ---
        best_conf = 0.0
        best_index = 1  # 1 = fundamental (no overtone relationship)
        for interval, weight in zip(_HARMONIC_INTERVALS, _HARMONIC_WEIGHTS):
            fundamental_pitch = pitch - interval
            if np.any(concurrent_pitches == fundamental_pitch):
                if weight > best_conf:
                    best_conf = weight
                # Harmonic index: octave→2, fifth→3, major-third→5, minor-third→6
                # Map interval to harmonic series index
                harmonic_idx = {12: 2, 7: 3, 4: 5, 3: 6}[interval]
                if best_index == 1 or harmonic_idx < best_index:
                    best_index = harmonic_idx

        # --- fundamental_present ---
        fundamental_present = 1.0 if np.any(concurrent_pitches == pitch - 12) else 0.0

        # --- harmonic_index (normalised by 8) ---
        harmonic_index_norm = best_index / 8.0

        rows.append([float(best_conf), fundamental_present, harmonic_index_norm])

    result = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Non-finite harmonic evidence')
    return result

CONTEXT_VERSION = 'note-evidence-context-v2'
CONTEXT_NAMES = (
    'note_attack_rise', 'note_pre_attack', 'note_post_attack',
    'onset_octave_below', 'onset_nineteen_below', 'onset_two_octaves_below',
    'attack_independence', 'cqt_octave_above_support', 'cqt_nineteen_above_support',
    'cqt_two_octaves_above_support', 'cqt_third_above_support',
    'cqt_octave_below_ratio', 'cqt_nineteen_below_ratio', 'cqt_two_octaves_below_ratio',
    'cqt_local_peak', 'envelope_octave_correlation', 'envelope_nineteen_correlation',
    'envelope_two_octaves_correlation', 'cqt_attack_octave_below',
    'cqt_attack_nineteen_below', 'cqt_attack_two_octaves_below',
    'note_octave_attack_rise', 'note_nineteen_attack_rise',
    'onset_relative_to_note', 'note_end_level', 'note_release_drop',
)


def note_features(samples, rate, acoustic, notes, *, include_context=False):
    """No filename, key signature or absolute pitch is a classifier feature."""
    if not notes:
        return np.empty((0, len(FEATURE_NAMES) + (len(CONTEXT_NAMES) if include_context else 0)), dtype=np.float32)
    import librosa
    from basic_pitch.note_creation import model_frames_to_time

    if rate != 22050 or samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError('Note verification requires finite mono 22050 Hz audio')
    evidence, onset = np.asarray(acoustic['note']), np.asarray(acoustic['onset'])
    if evidence.ndim != 2 or evidence.shape[1] != 88 or onset.shape != evidence.shape or not len(evidence):
        raise ValueError('Invalid acoustic evidence shape')
    clock = model_frames_to_time(len(evidence))
    spectrum = np.abs(librosa.cqt(samples, sr=rate, hop_length=256,
                                 fmin=float(librosa.midi_to_hz(21)), n_bins=88)).T
    power = spectrum ** 2 if include_context else None
    spectrum = np.clip((librosa.amplitude_to_db(spectrum, ref=np.max) + 80) / 80, 0, 1)
    cqt_clock = np.arange(len(spectrum)) * 256 / rate

    def span(clock, start, end):
        first = min(len(clock) - 1, max(0, int(np.searchsorted(clock, start))))
        stop = min(len(clock), max(first + 1, int(np.searchsorted(clock, end))))
        return slice(first, stop)

    def column(matrix, pitch):
        return matrix[:, pitch] if 0 <= pitch < 88 else np.zeros(len(matrix))

    rows = []
    for item in notes:
        pitch = int(item.pitch) - 21
        if not 0 <= pitch < 88 or not 0 <= item.start < item.end:
            raise ValueError('Invalid candidate note')
        region = span(clock, item.start, item.end)
        frames, attacks = evidence[region], onset[region, pitch]
        values = frames[:, pitch]
        attack = onset[span(clock, max(0, item.start - .05), item.start + .08), pitch]
        cq = spectrum[span(cqt_clock, item.start, item.end)]
        cq_start = column(spectrum[span(cqt_clock, item.start, item.start + .08)], pitch).mean()
        cq_before = column(spectrum[span(cqt_clock, max(0, item.start - .08), item.start)], pitch).mean()
        row = [np.log1p(min(item.end - item.start, 8)) / np.log(9), item.velocity / 127,
               values.mean(), values.max(), np.quantile(values, .2), np.quantile(values, .8),
               np.mean(values >= .3), attack.max(), attacks.max(), attacks.mean()]
        row.extend(column(frames, pitch + interval).mean() for interval in (-12, 12, -7, 7, -19, 19))
        row.extend([np.mean(values / np.maximum(.01, frames.max(axis=1))),
                    np.mean(np.sum(frames >= .3, axis=1)) / 12,
                    cq[:, pitch].mean(), cq[:, pitch].max(), cq_start - cq_before])
        row.extend(column(cq, pitch + interval).mean() for interval in (-1, 1, -12, 12, -19))
        if include_context:
            before = evidence[span(clock, max(0, item.start - .12), max(.001, item.start))]
            after = evidence[span(clock, item.start, item.start + .12)]
            attack_frames = onset[span(clock, max(0, item.start - .05), item.start + .08)]
            lower_attacks = [column(attack_frames, pitch + interval).max() for interval in (-12, -19, -24)]
            row.extend([after[:, pitch].mean() - before[:, pitch].mean(),
                        before[:, pitch].mean(), after[:, pitch].mean(), *lower_attacks,
                        attack.max() / max(.01, attack.max() + max(lower_attacks))])
            powers = power[span(cqt_clock, item.start, item.end)]
            fundamental = max(1e-12, float(column(powers, pitch).mean()))
            # Ratios are bounded and pitch-relative; no key/filename shortcuts.
            row.extend(np.log1p(min(100., column(powers, pitch + interval).mean() / fundamental)) / np.log(101)
                       for interval in (12, 19, 24, 28, -12, -19, -24))
            adjacent = max(1e-12, float(column(powers, pitch - 1).mean() + column(powers, pitch + 1).mean()))
            row.append(fundamental / (fundamental + adjacent))
            envelope = cq[:, pitch] - cq[:, pitch].mean()
            for interval in (-12, -19, -24):
                lower = column(cq, pitch + interval)
                lower = lower - lower.mean()
                denominator = float(np.linalg.norm(envelope) * np.linalg.norm(lower))
                row.append(float(envelope @ lower) / max(1e-8, denominator))
            onset_cqt = spectrum[span(cqt_clock, item.start, item.start + .08)]
            prior_cqt = spectrum[span(cqt_clock, max(0, item.start - .08), item.start)]
            row.extend(column(onset_cqt, pitch + interval).mean() - column(prior_cqt, pitch + interval).mean()
                       for interval in (-12, -19, -24))
            row.extend(column(after, pitch + interval).mean() - column(before, pitch + interval).mean()
                       for interval in (-12, -19))
            ending = evidence[span(clock, max(item.start, item.end - .08), item.end), pitch].mean()
            released = evidence[span(clock, item.end, item.end + .08), pitch].mean()
            row.extend([attack.max() / max(.01, attack.max() + values.max()), ending, ending - released])
        rows.append(row)
    result = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Non-finite note evidence')
    return result
