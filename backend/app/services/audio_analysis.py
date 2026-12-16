"""Bounded audio analysis and musical cleanup shared by transcription engines."""

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf


def _tempo_from_onsets(envelope: np.ndarray, sample_rate: int) -> float | None:
    """Compare beat hypotheses against the audio instead of one 120 BPM prior."""
    import librosa
    from scipy.stats import theilslopes

    hypotheses = []
    for prior in (60, 90, 120, 180):
        tempo, beats = librosa.beat.beat_track(onset_envelope=envelope,
                                             sr=sample_rate, hop_length=256,
                                             trim=True, start_bpm=prior)
        bpm = float(np.asarray(tempo).reshape(-1)[0])
        if len(beats) < 4 or not 30 <= bpm <= 240:
            continue
        spacing = float(theilslopes(beats)[0])
        fitted = 60 * sample_rate / (256 * spacing) if spacing > 0 else bpm
        if abs(fitted - bpm) < 0.08 * bpm:
            bpm = fitted
        if not 30 <= bpm <= 240:
            continue
        # Strong attacks support a beat. Reward covering the recording's attacks
        # as well, so merely choosing every second strong beat does not win.
        strengths = np.array([np.max(envelope[max(0, b - 2):b + 3]) for b in beats])
        regularity = np.median(np.abs(np.diff(beats) - np.median(np.diff(beats))))
        regularity /= max(1.0, float(np.median(np.diff(beats))))
        support = float(strengths.mean() * np.sqrt(strengths.sum() / envelope.sum()))
        support *= max(0.0, 1 - 4 * regularity)
        hypotheses.append((support, bpm))
    if not hypotheses:
        return None
    return max(hypotheses, key=lambda item: (item[0], -abs(item[1] - 120)))[1]


def estimate_tempo(audio_path: Path, requested: float | None) -> tuple[float, list[str]]:
    """Estimate one stable score tempo from at most three 30 second excerpts.

    The score currently has a constant tempo. Sampling beginning, middle and end
    avoids allocating a spectrogram proportional to the length of a recording.
    Rubato and half/double-time interpretations still need a musician's review.
    """
    if requested is not None:
        return float(requested), []
    candidates = []
    with sf.SoundFile(str(audio_path)) as audio:
        window = 30 * audio.samplerate
        last_start = max(0, audio.frames - window)
        starts = sorted({0, last_start // 2, last_start})
        for start in starts:
            audio.seek(start)
            samples = audio.read(window, dtype="float32")
            if samples.ndim == 2:
                samples = samples.mean(axis=1)
            if len(samples) < 3 * audio.samplerate or np.max(np.abs(samples)) < 1e-4:
                continue
            import librosa

            envelope = librosa.onset.onset_strength(y=samples, sr=audio.samplerate,
                                                   hop_length=256)
            if not np.any(envelope):
                continue
            bpm = _tempo_from_onsets(envelope, audio.samplerate)
            if bpm is not None:
                candidates.append(bpm)
    if not candidates:
        return 120.0, ["A steady tempo could not be detected; 120 BPM was used. Set the tempo manually for a better rhythmic result."]
    # Select an observed tempo instead of averaging incompatible beat levels.
    # For example, 90 and 180 BPM are an ambiguity; their median135 is neither.
    anchor = min(candidates, key=lambda candidate: (
        sum(abs(math.log(candidate / other)) for other in candidates), abs(candidate - 120)))
    # Sections can latch onto alternate beats or twice the beat rate. Align
    # only clear octave ambiguities before consensus; never average 90 and 180.
    aligned = []
    for candidate in candidates:
        nearest = min((candidate / 2, candidate, candidate * 2),
                      key=lambda value: abs(math.log(value / anchor)))
        aligned.append(nearest if 30 <= nearest <= 240 and abs(nearest / anchor - 1) < .08
                       else candidate)
    bpm = min(aligned, key=lambda candidate: sum(abs(math.log(candidate / other))
                                               for other in aligned))
    # Snap tiny numerical offsets from an integer metronome, but retain genuine
    # fractional tempi so timing does not drift through a long recording.
    rounded = round(bpm)
    bpm = float(rounded) if abs(bpm - rounded) < 0.15 else round(bpm, 2)
    warnings = ["Tempo is estimated. Check the beat, time signature and rhythm, especially for rubato or swing."]
    if max(candidates) - min(candidates) > 12:
        warnings.append("Different sections suggest different tempi. This score uses one tempo; review tempo changes in a notation editor.")
    return bpm, warnings


def triplet_beats(notes: list, tempo_bpm: float) -> set[int]:
    """Recognize complete triplets or repeated, well-supported ternary pairs.

    A complete group needs all three slots within .06 quarter notes. A partial
    group needs three consecutive beats with the same on-beat/off-beat pair,
    every attack within .03 quarters, and a better fit than straight 16ths/32nds.
    Repeated 2:1 swing and incomplete triplets can then retain their spacing
    without letting one off-grid attack or duplicated chord imply a rhythm.
    """
    complete, partial = _triplet_evidence(notes, tempo_bpm)
    return complete | partial


def _triplet_evidence(notes: list, tempo_bpm: float) -> tuple[set[int], set[int]]:
    support, positions = defaultdict(set), defaultdict(set)
    for item in notes:
        if not math.isfinite(item.start) or item.start < 0:
            continue
        position = item.start * tempo_bpm / 60
        tick = math.floor(position * 3 + .5)
        owner = tick // 3 if abs(position - tick / 3) <= .06 else math.floor(position)
        positions[owner].add(round(position, 6))
        if abs(position - tick / 3) <= .06:
            beat, slot = divmod(tick, 3)
            support[beat].add(slot)
    chosen, partial = set(), {}
    for beat, slots in support.items():
        times = np.asarray(sorted(positions[beat]))
        residuals = times - np.floor(times * 3 + .5) / 3
        triplet_error = np.mean(residuals ** 2)
        straight_error = np.mean((times - np.floor(times * 4 + .5) / 4) ** 2)
        if len(slots) == 3 and triplet_error < .5 * straight_error:
            chosen.add(beat)
        elif len(slots) == 2 and 0 in slots and np.max(np.abs(residuals)) <= .03:
            fast_error = np.mean((times - np.floor(times * 8 + .5) / 8) ** 2)
            if triplet_error < .5 * min(straight_error, fast_error):
                partial[beat] = frozenset(slots)
    # Only the supported run changes grid; don't propagate swing across rests,
    # into straight passages, or between different partial triplet patterns.
    run, repeated = [], set()
    for beat in sorted(partial):
        if run and (beat != run[-1] + 1 or partial[beat] != partial[run[-1]]):
            if len(run) >= 3:
                repeated.update(run)
            run = []
        run.append(beat)
    if len(run) >= 3:
        repeated.update(run)
    return chosen, repeated



def precise_lattice(grid: str) -> int:
    """One clock for straight sixteenths, evidenced 32nds and eighth triplets."""
    return 24 if grid == 'sixteenth' else 2


def fast_beats(notes: list, tempo_bpm: float) -> set[int]:
    """Require a supported run of four adjacent 32nd positions within a beat.

    Chord duplication, loose timing and isolated off-grid notes cannot create
    support. Ordinary straight sixteenths do not have the required odd slots.
    """
    positions = defaultdict(set)
    for item in notes:
        if not math.isfinite(item.start) or item.start < 0:
            continue
        position = item.start * tempo_bpm / 60
        nearest = math.floor(position * 8 + .5)
        beat = nearest // 8 if abs(position - nearest / 8) <= .03 else math.floor(position)
        positions[beat].add(round(position, 6))
    chosen = set()
    for beat, values in positions.items():
        times = np.asarray(sorted(values))
        slots = {int(math.floor(at * 8 + .5)) % 8 for at in times
                 if abs(at - math.floor(at * 8 + .5) / 8) <= .03}
        if not any(set(range(first, first + 4)).issubset(slots) for first in range(5)):
            continue
        fine_error = np.mean((times - np.floor(times * 8 + .5) / 8) ** 2)
        straight_error = np.mean((times - np.floor(times * 4 + .5) / 4) ** 2)
        if fine_error < .5 * straight_error:
            chosen.add(beat)
    return chosen

def clean_notes(notes: list, *, role: str, detail: str, tempo_bpm: float,
                grid: str, _trace=None) -> list:
    """Remove detection glitches and make a conservative, playable reduction.

    Solo piano keeps polyphony. Song stems are treated according to their musical
    role: one vocal melody, one bass line, and a bounded accompaniment. Selection
    uses velocity (a salience proxy), never a claim of calibrated confidence.
    """
    import pretty_midi

    subdivisions = 4 if grid == 'sixteenth' else 2
    # A shared clock represents supported subdivisions without a second rounding.
    lattice = precise_lattice(grid)
    step = 60 / tempo_bpm / lattice
    # The supervised vocal decoder already rejects brief pitch glitches. A
    # second generic 90 ms filter deletes legitimate fast melody notes.
    minimum = 0.045 if role in ("piano", "vocals") or detail == "detailed" else 0.09
    velocity_floor = 12 if role == "piano" else 24 if detail == "detailed" else 32
    ranges = {"piano": (21, 108), "melody": (45, 96), "vocals": (21, 108),
              "bass": (21, 60), "other": (36, 96)}
    low, high = ranges[role]
    # For bass in balanced detail, brief notes with well-spaced attacks are
    # legitimate staccato, not glitch repetitions.  Also allow quiet sustained
    # bass notes — velocity is a loudness proxy, not calibrated confidence.
    if role == 'bass' and detail == 'balanced':
        # Two-pass approach: first collect notes above an absolute floor to
        # support fast-beat detection, then apply the musical context filter.
        absolute_floor_items = [
            item for item in notes
            if math.isfinite(item.start) and math.isfinite(item.end)
            and item.end - item.start >= 0.025 and item.velocity >= 12
            and low <= item.pitch <= high
        ]
        # Detect runs of genuine 32nd notes using the existing fast_beats evidence.
        # A supported run of four+ consecutive 32nd-slot attacks across two beats
        # establishes a musical passage; individual isolated short notes do not.
        fast_candidate_beats = fast_beats(absolute_floor_items, tempo_bpm)
        # Build per-pitch onset and end lists for staccato-gap detection.
        by_pitch_onsets: dict = defaultdict(list)
        by_pitch_ends: dict = defaultdict(list)
        for item in absolute_floor_items:
            by_pitch_onsets[item.pitch].append(item.start)
            by_pitch_ends[item.pitch].append(item.end)
        for lst in (*by_pitch_onsets.values(), *by_pitch_ends.values()):
            lst.sort()

        def _keep_bass(item):
            dur = item.end - item.start
            if dur < 0.025 or item.velocity < 12:
                return False
            if dur < minimum:
                # In a recognized fast-beat run (32nd notes), retain if velocity
                # passes the absolute floor. Fast runs must span two or more beats
                # to prevent isolated four-note false clusters from qualifying.
                position = max(0., item.start) * tempo_bpm / 60
                fine_tick = math.floor(position * 8 + .5)
                beat_owner = fine_tick // 8 if abs(position - fine_tick / 8) <= .03 else math.floor(position)
                if beat_owner in fast_candidate_beats:
                    # Require the run to span more than one beat: a supported run
                    # that only occupies a single beat could be a local artifact.
                    neighboring = {beat_owner - 1, beat_owner + 1}
                    if neighboring & fast_candidate_beats:
                        return item.velocity >= 12
                # Staccato: the gap between this note's release and the next
                # same-pitch onset must be large enough to indicate articulation.
                # Gap = next_onset - this_end (not IOI, which confounds duration).
                ends = by_pitch_ends.get(item.pitch, [])
                # Find next onset after this note ends.
                onsets = by_pitch_onsets.get(item.pitch, [])
                idx_o = bisect_right(onsets, item.end)
                gap_after = onsets[idx_o] - item.end if idx_o < len(onsets) else float('inf')
                # Gap before this note (from previous note's end to this onset).
                idx_prev = bisect_left(ends, item.start)
                gap_before = item.start - ends[idx_prev - 1] if idx_prev > 0 else float('inf')
                # Require all finite inter-note gaps to meet the staccato threshold.
                # A note at the boundary of a tight cluster (first or last) would
                # have one infinite gap but a small finite gap on the other side —
                # that small gap reveals the cluster, so it is correctly rejected.
                # An isolated note (no same-pitch neighbors) has both gaps infinite.
                finite_gaps = [g for g in (gap_after, gap_before) if g < float('inf')]
                return not finite_gaps or min(finite_gaps) >= 0.1
            # Sustained note below velocity floor: allow if duration ≥ 60 ms.
            if item.velocity < velocity_floor:
                return dur >= 0.06
            return True

        candidates = [item for item in absolute_floor_items if _keep_bass(item)]
    else:
        candidates = [item for item in notes
                      if math.isfinite(item.start) and math.isfinite(item.end)
                      and item.end - item.start >= minimum and low <= item.pitch <= high
                      and item.velocity >= velocity_floor]
    complete, partial = _triplet_evidence(candidates, tempo_bpm) if grid == 'sixteenth' else (set(), set())
    triplets = complete | partial
    fast = fast_beats(candidates, tempo_bpm) - triplets if grid == 'sixteenth' else set()

    def ticks(seconds):
        position = max(0., seconds) * tempo_bpm / 60
        # Give small early/late jitter near a beat boundary the same beat owner.
        nearest_triplet = math.floor(position * 3 + .5)
        beat = nearest_triplet // 3 if abs(position - nearest_triplet / 3) <= .06 else math.floor(position)
        fine_tick = math.floor(position * 8 + .5)
        fine_owner = fine_tick // 8 if abs(position - fine_tick / 8) <= .03 else math.floor(position)
        division = 3 if beat in triplets else 8 if fine_owner in fast else subdivisions
        return math.floor(position * division + .5) * (lattice // division)

    valid = []
    for item in candidates:
        # The chosen score grid also defines MIDI timing. Group near-simultaneous
        # attacks before choosing a melody, so a few ms of jitter cannot become
        # a dense run of unrelated tiny notes.
        start_tick = ticks(item.start)
        beat = start_tick // lattice
        minimum_ticks = lattice // (3 if beat in triplets else 8 if beat in fast else subdivisions)
        start = start_tick * step
        quantized_end = ticks(item.end)
        # For bass staccato notes that are intentionally shorter than the grid
        # minimum, preserve the detected articulation by rounding to the nearest
        # tick rather than snapping up to the minimum grid duration.
        # The attack-spacing guard above already confirmed this is not a glitch.
        if (role == 'bass' and detail == 'balanced'
                and item.end - item.start < minimum_ticks * step - 0.005):
            # Round detected end to nearest tick; keep at least one tick after start.
            nearest_end_tick = max(start_tick + 1,
                                   round(item.end / step))
            end = nearest_end_tick * step
        else:
            end = max(start_tick + minimum_ticks, quantized_end) * step
        if beat in partial:
            # Swing describes attack spacing, not articulation. Do not force
            # a short release to last a whole eighth-triplet. Choose a nearby
            # straight or ternary sixteenth duration on the existing 24-tick
            # notation lattice, keeping at least a ternary sixteenth duration.
            # Anchor duration at this attack, so a straight staccato duration
            # on an off-beat triplet does not need to land on an absolute grid.
            target = item.end / step
            earliest = start_tick + lattice // 6
            endings = set()
            for unit in (lattice // 4, lattice // 6):
                lower = start_tick + math.floor((target - start_tick) / unit) * unit
                endings.update(t for t in (lower, lower + unit) if t >= earliest)
                endings.add(start_tick + math.ceil((earliest - start_tick) / unit) * unit)
            end = min(endings, key=lambda t: (abs(t - target), t)) * step
        valid.append(pretty_midi.Note(velocity=int(item.velocity), pitch=int(item.pitch),
                                     start=start, end=end))
    grouped = defaultdict(list)
    for item in valid:
        grouped[round(item.start / step)].append(item)

    selected = []
    previous_pitch = None
    for _, attacks in sorted(grouped.items()):
        # Duplicate detections from different harmonics/overlapping windows do
        # not represent additional attacks of a piano key.
        by_pitch = {}
        for item in attacks:
            previous = by_pitch.get(item.pitch)
            if previous is None or item.velocity > previous.velocity:
                if previous is not None:
                    item.end = max(previous.end, item.end)
                by_pitch[item.pitch] = item
            elif previous is not None:
                previous.end = max(previous.end, item.end)
        attacks = list(by_pitch.values())
        if role in ("vocals", "melody", "bass"):
            def salience(item, previous_pitch=previous_pitch):
                continuity = min(abs(item.pitch - previous_pitch), 24) if previous_pitch is not None else 0
                # Continuity limits abrupt octave jumps caused by overtone
                # detections without forcing a vocal melody into a fixed octave.
                return item.velocity - 0.8 * continuity
            chosen = max(attacks, key=salience)
            selected.append(chosen)
            previous_pitch = chosen.pitch
        elif role == "other":
            limit = 5 if detail == "detailed" else 3
            selected.extend(sorted(attacks, key=lambda item: -item.velocity)[:limit])
        else:
            selected.extend(attacks)

    selected.sort(key=lambda item: (item.start, item.pitch))
    active = {}
    monophonic = role in ("vocals", "melody", "bass")
    for item in selected:
        # A repeated key replaces an older held key; a monophonic line replaces
        # the previous pitch. This removes tied clouds from sustained detections.
        key = 0 if monophonic else item.pitch
        previous = active.get(key)
        if previous is not None and previous.end > item.start:
            previous.end = item.start
        active[key] = item
    result = [item for item in selected if item.end > item.start]
    if _trace is not None:
        _trace(result)
    return result


def estimate_grid_phase(notes: list, *, tempo_bpm: float, grid: str) -> float:
    """Estimate a common phase without giving chord duplicates extra votes.

    Clear shifted triplet runs can support a ternary phase when the straight
    lattice is incoherent. Irregular or insufficient evidence stays unchanged.
    """
    if len(notes) < 8:
        return 0.0
    samples = np.linspace(0, len(notes) - 1, min(len(notes), 8192), dtype=int)
    finite = [notes[index] for index in samples
              if math.isfinite(notes[index].start) and notes[index].velocity >= 24]
    # The strongest attack represents each onset, rather than every chord tone.
    onsets = {}
    for item in finite:
        key = round(item.start, 3)
        if key not in onsets or item.velocity > onsets[key].velocity:
            onsets[key] = item
    unique = sorted(onsets.values(), key=lambda item: item.start)
    if len(unique) < 8:
        return 0.0
    indices = np.linspace(0, len(unique) - 1, min(len(unique), 2048), dtype=int)
    selected = [unique[index] for index in indices]
    weights = np.asarray([item.velocity for item in selected], dtype=float)

    def phase(division):
        step = 60 / tempo_bpm / division
        angles = np.asarray([item.start % step for item in selected]) * (2 * np.pi / step)
        resultant = np.average(np.exp(1j * angles), weights=weights)
        return float(abs(resultant)), float(np.angle(resultant) * step / (2 * np.pi))

    strength, offset = phase(4 if grid == 'sixteenth' else 2)
    if grid != 'sixteenth':
        return offset if strength >= .6 else 0.0
    from types import SimpleNamespace

    fine_strength, fine_offset = phase(8)
    ternary_strength, ternary_offset = phase(3)
    # Jittered swing can also weakly fit a straight phase. Prefer ternary only
    # when it clearly beats BOTH straight grids and has repeated local evidence.
    # Comparing the 32nd grid prevents sparse straight pairs being relabeled as
    # triplets after shifting their phase toward a ternary interpretation.
    if ternary_strength >= .8 and ternary_strength > max(strength, fine_strength) + .15:
        shifted = [SimpleNamespace(start=max(0., item.start - ternary_offset)) for item in selected]
        recognized = triplet_beats(shifted, tempo_bpm)
        coverage = sum(math.floor(item.start * tempo_bpm / 60 + 1e-6) in recognized for item in shifted)
        if len(recognized) >= 2 and coverage >= .75 * len(shifted):
            return ternary_offset
    if strength >= .6:
        return offset
    if fine_strength >= .8:
        shifted = [SimpleNamespace(start=max(0., item.start - fine_offset)) for item in selected]
        recognized = fast_beats(shifted, tempo_bpm)
        coverage = sum(math.floor(item.start * tempo_bpm / 60 + 1e-6) in recognized for item in shifted)
        if len(recognized) >= 2 and coverage >= .75 * len(shifted):
            return fine_offset
    return 0.0


def refine_repeat_tempo(notes: list, tempo_bpm: float) -> float:
    """Refine a near-correct automatic tempo from long regular repeated-key runs.

    This never chooses a beat level: each proposal must stay within 2% of the
    acoustic estimate. Require at least 12 intervals spanning six seconds, with
    low jitter and little drift; short, swung or expressive runs are left alone.
    """
    proposals = []
    fractions = np.array([.25, 1 / 3, .5, 2 / 3, .75, 1., 1.5, 2.])
    # Three bounded note windows retain local spacing on long recordings;
    # sampling isolated notes throughout a whole song invents large intervals.
    width = 2048
    final = max(0, len(notes) - width)
    for first in sorted({0, final // 2, final}):
        by_pitch = defaultdict(list)
        for item in notes[first:first + width]:
            if math.isfinite(item.start) and item.velocity >= 24:
                by_pitch[item.pitch].append(item.start)
        for starts in by_pitch.values():
            times = np.asarray(sorted(set(round(at, 6) for at in starts)))
            if len(times) < 13:
                continue
            intervals = np.diff(times)
            median = float(np.median(intervals))
            if median <= 0 or np.any(np.abs(intervals - median) > .06 * median):
                continue
            if times[-1] - times[0] < 6:
                continue
            # Fit the whole run, not one noisy interval. Reject gradually
            # changing tempo even when individual intervals are close.
            positions = np.arange(len(times))
            slope, intercept = np.polyfit(positions, times, 1)
            if np.max(np.abs(times - (intercept + positions * slope))) > .08 * median:
                continue
            slot = fractions[np.argmin(np.abs(fractions - slope * tempo_bpm / 60))]
            proposed = 60 * slot / slope
            if 30 <= proposed <= 240 and abs(proposed / tempo_bpm - 1) <= .02:
                proposals.append(float(proposed))
    if not proposals:
        return tempo_bpm
    center = float(np.median(proposals))
    if any(abs(value / center - 1) > .005 for value in proposals):
        return tempo_bpm
    return round(center, 3)


def remove_melody_octave_doublings(notes: list, melody: list) -> list:
    """Omit a copied octave line from balanced backing, preserving the lead.

    Require four consecutive exact attack/release matches, three distinct lead
    pitches and at least a second of music. Isolated octave chord tones, sustained
    support and repeated single-pitch accompaniment do not establish a copied line.
    This simplifies an arrangement; it does not classify original notes as false.
    """
    lead = sorted(melody, key=lambda item: item.start)
    lookup = defaultdict(list)
    for item in notes:
        lookup[(round(item.start, 6), item.pitch)].append(item)
    removed = set()
    for shift in (12, 24):
        matches = {}
        for index, item in enumerate(lead):
            candidates = lookup.get((round(item.start, 6), item.pitch - shift), [])
            copies = [n for n in candidates if abs(n.end - item.end) <= 1e-6]
            if copies:
                matches[index] = copies
        run = []
        for index in [*sorted(matches), None]:
            if run and (index is None or index != run[-1] + 1):
                if (len(run) >= 4 and len({lead[i].pitch for i in run}) >= 3
                        and lead[run[-1]].end - lead[run[0]].start >= 1.):
                    removed.update(id(n) for i in run for n in matches[i])
                run = []
            if index is not None:
                run.append(index)
    return [item for item in notes if id(item) not in removed]


_SCORING_DURATION_X_VEL = 'duration_x_velocity'
_SCORING_VELOCITY = 'velocity'
_SCORING_CAPPED = 'capped_duration_x_velocity'
_SCORING_HARMONIC = 'harmonic_weighted'

ACCOMPANIMENT_SCORING_MODES = (_SCORING_DURATION_X_VEL, _SCORING_VELOCITY,
                                _SCORING_CAPPED, _SCORING_HARMONIC)


def _accompaniment_score(item, all_candidates, scoring, duration_cap=2.0):
    """Return a non-negative scheduling weight for one note given the scoring mode.

    scoring='duration_x_velocity'   — current production default.
    scoring='velocity'               — velocity only; duration does not contribute.
    scoring='capped_duration_x_velocity' — duration capped at duration_cap seconds
                                           before multiplying, preventing very long
                                           loud notes from dominating completely.
    scoring='harmonic_weighted'      — velocity × (1 + 0.5 × fraction of same-chord
                                       pitches present), rewarding notes that land in
                                       a supported simultaneous group.
    """
    dur = item.end - item.start
    vel = item.velocity
    if scoring == _SCORING_VELOCITY:
        return float(vel)
    if scoring == _SCORING_CAPPED:
        return min(dur, duration_cap) * vel
    if scoring == _SCORING_HARMONIC:
        # Count how many other candidate notes attack within 40 ms of this one.
        # A note in a denser simultaneous cluster receives a small bonus.
        simultaneous = sum(1 for n in all_candidates
                           if n is not item and abs(n.start - item.start) <= 0.04)
        # Cap the bonus at 0.5 × velocity to avoid swamping duration/velocity signal.
        harmonic_bonus = min(simultaneous, 4) / 4 * 0.5 * vel
        return dur * (vel + harmonic_bonus)
    # Default: duration × velocity
    return dur * vel


def reduce_accompaniment(notes: list, *, detail: str, melody: list | None = None,
                         scoring: str = _SCORING_DURATION_X_VEL,
                         harmonic_analyzer=None,
                         voice_limit: int | None = None,
                         _trace=None) -> list:
    """Choose complete supporting lines without stealing a held note's release.

    Each pass selects a non-overlapping line by weighted interval scheduling.
    The scoring mode controls how notes are ranked:
      'duration_x_velocity'           — production default; sustain × loudness.
      'velocity'                      — loudness only; short and long notes equal.
      'capped_duration_x_velocity'    — duration capped at 2 s before multiplying.
      'harmonic_weighted'             — adds a bonus for simultaneous chord context.
    Balanced arrangements keep two supporting voices below an available melody;
    the separate bass and melody are never reduced here. This is arrangement,
    not a new claim about which detected pitches are correct.

    harmonic_analyzer, when provided (and detail='balanced' and melody is not None),
    applies chord-tone weighting: chord tones get ×1.2 weight, non-chord tones ×0.5.
    voice_limit overrides the default computed limit when provided.
    """
    import pretty_midi

    if voice_limit is not None:
        limit = voice_limit
    else:
        limit = 5 if detail == 'detailed' else 2 if melody else 3
    backing = remove_melody_octave_doublings(notes, melody) if detail == 'balanced' and melody else notes
    candidates = sorted(backing, key=lambda n: (n.end, n.start, n.pitch))
    if detail == 'balanced' and melody:
        # clean_notes has already made this line monophonic, so endpoints are
        # sorted too. Consider the entire overlap, not just the support attack.
        lead = sorted(melody, key=lambda n: n.start)
        starts, ends = [n.start for n in lead], [n.end for n in lead]
        candidates = [item for item in candidates
                      if all(item.pitch < n.pitch for n in lead[
                          bisect_right(ends, item.start):bisect_left(starts, item.end)])]
    # Do not thin a passage that already fits: repeated maximum-weight line
    # selection is a reduction heuristic, not an optimal multi-voice partition.
    active, peak = 0, 0
    for _, change in sorted((at, change) for item in candidates
                             for at, change in ((item.start, 1), (item.end, -1))):
        active += change
        peak = max(peak, active)
    selected = candidates if peak <= limit else []
    remaining = [] if peak <= limit else candidates
    use_harmonic = (harmonic_analyzer is not None and detail == 'balanced'
                    and (melody is not None or voice_limit is not None))
    for _ in range(limit):
        candidates = remaining
        if not candidates:
            break
        ends = [n.end for n in candidates]
        scores = [0.]
        predecessors, take = [], []
        for index, item in enumerate(candidates):
            previous = bisect_right(ends, item.start, hi=index)
            base = _accompaniment_score(item, candidates, scoring)
            if use_harmonic:
                mid = item.start + (item.end - item.start) / 2
                if harmonic_analyzer.is_chord_tone(item.pitch, mid):
                    base *= 1.2
                else:
                    base *= 0.5
            score = scores[previous] + base
            predecessors.append(previous)
            take.append(score > scores[-1])
            scores.append(max(scores[-1], score))
        chosen, index = set(), len(candidates)
        while index:
            if take[index - 1]:
                chosen.add(index - 1)
                index = predecessors[index - 1]
            else:
                index -= 1
        selected.extend(candidates[i] for i in sorted(chosen))
        remaining = [item for i, item in enumerate(candidates) if i not in chosen]
    result = [pretty_midi.Note(velocity=item.velocity, pitch=item.pitch,
                               start=item.start, end=item.end)
              for item in sorted(selected, key=lambda n: (n.start, n.pitch))]
    if _trace is not None:
        _trace(result)
    return result


def balance_piano_arrangement(parts: dict) -> None:
    """Give the lead a foreground dynamic while keeping expressive variation.

    Separate model passes do not produce comparable instrument loudness. Center
    each role on a piano dynamic, retaining local velocity differences within a
    modest range. This is an arrangement choice, not a confidence calibration.
    Timing, pitch and genuine held notes are left intact.
    """
    for role, target in {"vocals": 92, "bass": 68, "other": 54}.items():
        part = parts.get(role)
        if part is None or not part.notes:
            continue
        center = float(np.median([item.velocity for item in part.notes]))
        for item in part.notes:
            deviation = max(-14, min(14, (item.velocity - center) * 0.6))
            item.velocity = round(target + deviation)


def arrange_melody_register(parts: dict) -> int:
    """Place a low sung melody in the piano's middle register, consistently.

    One whole-line octave transposition preserves intervals and phrasing. Never
    fold individual notes into an octave or alter a solo piano transcription.
    The caller records this arrangement choice separately from recognition.
    """
    lead = parts.get('vocals')
    if lead is None or not lead.notes:
        return 0
    pitches = np.asarray([item.pitch for item in lead.notes])
    durations = np.asarray([item.end - item.start for item in lead.notes])
    order = np.argsort(pitches)
    median = pitches[order[np.searchsorted(np.cumsum(durations[order]), durations.sum() / 2)]]
    shift = max(0, math.ceil((60 - int(median)) / 12)) * 12
    # Preserve high excursions and stay in a comfortable piano register.
    shift = min(shift, max(0, (96 - int(pitches.max())) // 12) * 12)
    for item in lead.notes:
        item.pitch += shift
    return shift


def preserve_melody_releases(parts: dict) -> int:
    """Give melody attacks/releases priority when support uses the same key.

    A piano has one damper per key: a long supporting note can otherwise hold a
    melody key past its intended release. End earlier support at the melody
    attack and omit support attacks inside that note. Never invent a new attack
    at the end of the melody or shorten the melody itself.
    """
    lead = parts.get('vocals')
    if lead is None or not lead.notes:
        return 0
    return _prioritize_keys(lead.notes, [parts[role] for role in ('bass', 'other') if role in parts])


def preserve_bass_releases(parts: dict) -> int:
    """Give the bass line ownership of its keys in the full-song arrangement.

    Independent separated sources can detect the same low key. Letting backing
    attacks interrupt a bass hold creates extra piano strikes and extends its
    release. As with melody ownership, preserve the bass attack/release, omit
    competing backing attacks inside it, and retain backing notes in bass rests.
    This is source reconciliation, not a claim that a bass prediction is correct.
    """
    bass, backing = parts.get('bass'), parts.get('other')
    if bass is None or backing is None:
        return 0
    return _prioritize_keys([item for item in bass.notes if item.pitch < 60], [backing])


def _prioritize_keys(primary: list, supporting: list) -> int:
    """Resolve same-key collisions against a cleaned, monophonic priority line."""
    by_pitch = defaultdict(list)
    for item in sorted(primary, key=lambda item: item.start):
        by_pitch[item.pitch].append(item)
    starts = {pitch: [item.start for item in notes] for pitch, notes in by_pitch.items()}
    changed = 0
    for part in supporting:
        kept = []
        for item in part.notes:
            notes = by_pitch.get(item.pitch, [])
            if notes:
                index = bisect_left(starts[item.pitch], item.start)
                inside = (index > 0 and notes[index - 1].end > item.start)
                simultaneous = index < len(notes) and notes[index].start == item.start
                if inside or simultaneous:
                    changed += 1
                    continue
                if index < len(notes) and notes[index].start < item.end:
                    item.end = notes[index].start
                    changed += 1
            kept.append(item)
        part.notes = kept
    return changed


def estimate_key(notes: list) -> str | None:
    """Pitch-duration profile estimate; this never changes detected pitches."""
    from music21 import analysis, note, stream

    histogram = np.zeros(12)
    for item in notes:
        histogram[item.pitch % 12] += min(4, item.end - item.start)
    if np.count_nonzero(histogram) < 4:
        return None
    profile = stream.Stream()
    scale = max(1.0, float(histogram.max()))
    for pitch, weight in enumerate(histogram):
        if weight:
            profile.append(note.Note(pitch + 60, quarterLength=float(weight / scale)))
    detected = analysis.discrete.KrumhanslSchmuckler().getSolution(profile)
    if detected.correlationCoefficient < 0.65:
        return None
    return f"{detected.tonic.name} {detected.mode}"
