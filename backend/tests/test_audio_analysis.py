import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from app.services.audio_analysis import (
    _tempo_from_onsets,
    arrange_melody_register,
    balance_piano_arrangement,
    clean_notes,
    estimate_grid_phase,
    estimate_key,
    estimate_tempo,
    preserve_bass_releases,
    preserve_melody_releases,
    reduce_accompaniment,
    triplet_beats,
)


def n(pitch, start=0, end=1, velocity=90):
    return SimpleNamespace(pitch=pitch, start=start, end=end, velocity=velocity)


def cleaned(notes, role='piano', detail='balanced'):
    return clean_notes(notes, role=role, detail=detail, tempo_bpm=120, grid='sixteenth')


def test_cleaner_keeps_piano_chords_but_removes_glitches_and_duplicate_attacks():
    notes = [n(60), n(64), n(67), n(60, .015, .9), n(72, .1, .13), n(80, velocity=3),
             n(20), n(70, float('nan'), 1)]
    assert [(v.pitch, v.start, v.end) for v in cleaned(notes)] == [
        (60, 0, 1), (64, 0, 1), (67, 0, 1)]


def test_repeated_piano_key_trims_old_note_without_deleting_new_attack():
    notes = cleaned([n(60, 0, 2), n(60, 1, 3)])
    assert [(v.start, v.end) for v in notes] == [(0, 1), (1, 3)]


def test_common_grid_phase_prevents_jitter_from_turning_quarters_into_uneven_rhythm():
    notes = [n(60 + i % 5, .0625 + .5 * i + (-.005 if i % 2 else .005),
               .4 + .5 * i) for i in range(20)]
    offset = estimate_grid_phase(notes, tempo_bpm=120, grid='sixteenth')
    assert abs(offset) == pytest.approx(.0625)
    for item in notes:
        item.start = max(0, item.start - offset)
        item.end = max(item.start, item.end - offset)
    result = cleaned(notes)
    assert np.diff([item.start for item in result]) == pytest.approx(np.full(19, .5))


def test_phase_correction_is_zero_for_aligned_or_irregular_onsets():
    aligned = [n(60, .5 * i, .5 * i + .4) for i in range(20)]
    assert estimate_grid_phase(aligned, tempo_bpm=120, grid='sixteenth') == pytest.approx(0)
    irregular = [n(60, i * .5 + (i % 16) * .125 / 16, i * .5 + .4) for i in range(32)]
    assert estimate_grid_phase(irregular, tempo_bpm=120, grid='sixteenth') == 0


def test_melody_selects_salient_line_and_releases_old_pitch():
    notes = cleaned([n(60, 0, 2), n(72, 0, 1, 50), n(62, 1, 3), n(74, 1, 3, 85)],
                    role='vocals')
    assert [(v.pitch, v.start, v.end) for v in notes] == [(60, 0, 1), (62, 1, 3)]


def test_precise_rhythm_retains_equal_triplets_instead_of_short_long_spacing():
    notes = [n(60 + i, i / 6, (i + 1) / 6) for i in range(6)]
    result = cleaned(notes, role='vocals')
    assert [item.start for item in result] == pytest.approx([i / 6 for i in range(6)])
    assert [item.end for item in result] == pytest.approx([(i + 1) / 6 for i in range(6)])


def test_triplet_evidence_requires_distinct_slots_and_does_not_rewrite_straight_beats():
    assert triplet_beats([n(p, .165, .3) for p in range(60, 72)], 120) == set()
    assert triplet_beats([n(60, 0, .1), n(62, 1 / 3, .5)], 120) == set()
    notes = [n(60 + i, i / 8, (i + 1) / 8) for i in range(8)]
    assert triplet_beats(notes, 120) == set()
    result = cleaned(notes, role='vocals')
    assert [item.start for item in result] == pytest.approx([item.start for item in notes])
    jittered = [n(60, 0, .1), n(62, .14, .25), n(64, .36, .5)]
    assert triplet_beats(jittered, 120) == set()


def test_mixed_straight_and_triplet_beats_keep_rests_and_held_notes():
    notes = [n(60, 0, .125), n(62, .25, .375),
             n(64, .5, 2 / 3), n(65, 2 / 3, 5 / 6), n(67, 5 / 6, 2.)]
    result = cleaned(notes, role='vocals')
    assert [item.start for item in result] == pytest.approx([item.start for item in notes])
    assert [item.end for item in result] == pytest.approx([item.end for item in notes])


def test_simple_eighth_rhythm_remains_explicitly_coarse():
    notes = [n(60 + i, i / 6, (i + 1) / 6) for i in range(3)]
    result = clean_notes(notes, role='vocals', detail='balanced', tempo_bpm=120, grid='eighth')
    assert all(item.start % .25 == 0 for item in result)


def test_bass_does_not_keep_vocal_or_upper_harmonics():
    notes = cleaned([n(36), n(72, velocity=110)], role='bass')
    assert [v.pitch for v in notes] == [36]


def test_trained_vocal_cleanup_preserves_fast_notes_and_low_singers():
    result = cleaned([n(41, 0, .08), n(43, .13, .21), n(45, .26, .34)], role='vocals')
    assert [item.pitch for item in result] == [41, 43, 45]
    assert [item.start for item in result] == [0, .125, .25]


def test_low_sung_melody_moves_as_a_whole_line_without_filling_rests():
    lead = SimpleNamespace(notes=[n(48, 0, .2), n(52, 1, 1.3), n(55, 2, 2.2)])
    bass = SimpleNamespace(notes=[n(36)])
    assert arrange_melody_register({'vocals': lead, 'bass': bass}) == 12
    assert [(item.pitch, item.start, item.end) for item in lead.notes] == [
        (60, 0, .2), (64, 1, 1.3), (67, 2, 2.2)]
    assert bass.notes[0].pitch == 36
    assert arrange_melody_register({'vocals': lead}) == 0
    assert arrange_melody_register({'piano': bass}) == 0
    assert arrange_melody_register({'vocals': SimpleNamespace(notes=[])}) == 0


def test_melody_register_preserves_wide_high_excursions():
    lead = SimpleNamespace(notes=[n(48, 0, 10), n(90, 11, 12)])
    assert arrange_melody_register({'vocals': lead}) == 0
    assert [item.pitch for item in lead.notes] == [48, 90]


def test_support_cannot_hold_or_reattack_a_melody_key_through_its_release():
    lead = SimpleNamespace(notes=[n(64, 1, 2), n(64, 3, 4)])
    support = SimpleNamespace(notes=[n(64, 0, 8), n(64, 1, 1.5), n(64, 1.5, 6),
                                      n(64, 2, 2.5), n(67, 0, 8)])
    assert preserve_melody_releases({'vocals': lead, 'other': support}) == 3
    assert [(item.pitch, item.start, item.end) for item in support.notes] == [
        (64, 0, 1), (64, 2, 2.5), (67, 0, 8)]
    assert [(item.start, item.end) for item in lead.notes] == [(1, 2), (3, 4)]
    assert preserve_melody_releases({'piano': support}) == 0


def test_accompaniment_reduction_limits_actual_sounding_polyphony():
    notes = cleaned([n(60 + index, index * .25, 4, 60 + index) for index in range(8)],
                    role='other')
    result = reduce_accompaniment(notes, detail='balanced')
    for at in np.arange(0, 4, .05):
        assert sum(item.start <= at < item.end for item in result) <= 3
    assert all(item.end == 4 for item in result)


def test_bass_holds_do_not_gain_backing_reattacks_or_extended_releases():
    bass = SimpleNamespace(notes=[n(48, 1, 3), n(48, 4, 5), n(43, 6, 8)])
    before = [vars(item).copy() for item in bass.notes]
    backing = SimpleNamespace(notes=[n(48, 0, 2), n(48, 1, 4), n(48, 2, 2.5),
                                    n(48, 3, 3.5), n(48, 4, 4.5),
                                    n(48, 5, 6), n(55, 0, 8), n(43, 7, 9)])
    assert preserve_bass_releases({'bass': bass, 'other': backing}) == 5
    assert [(item.pitch, item.start, item.end) for item in backing.notes] == [
        (48, 0, 1), (48, 3, 3.5), (48, 5, 6), (55, 0, 8)]
    assert [vars(item) for item in bass.notes] == before
    assert preserve_bass_releases({'bass': bass, 'other': backing}) == 0


def test_bass_priority_leaves_piano_melody_and_nonoverlapping_support_untouched():
    bass = SimpleNamespace(notes=[n(48, 1, 2)])
    backing = SimpleNamespace(notes=[n(48, 0, 1), n(48, 2, 3), n(49, 1, 2)])
    melody = SimpleNamespace(notes=[n(72, 1, 3)])
    before = [vars(item).copy() for item in backing.notes]
    assert preserve_bass_releases({'bass': bass, 'other': backing, 'vocals': melody}) == 0
    assert [vars(item) for item in backing.notes] == before
    assert vars(melody.notes[0]) == vars(n(72, 1, 3))
    assert preserve_bass_releases({'piano': backing}) == 0


def test_accompaniment_keeps_complete_holds_instead_of_stealing_for_loud_fragments():
    notes = [n(60, 0, 4, 60), n(64, 0, 4, 70),
             n(67, 1, 1.125, 110), n(69, 2, 2.125, 110), n(71, 3, 3.125, 110)]
    before = [vars(item).copy() for item in notes]
    result = reduce_accompaniment(notes, detail='balanced', melody=[n(80, 0, 4)])
    assert [(item.pitch, item.start, item.end) for item in result] == [(60, 0, 4), (64, 0, 4)]
    assert [vars(item) for item in notes] == before


def test_arrangement_does_not_thin_a_passage_that_already_fits():
    notes = [n(60, 0, 2, 100), n(62, 1, 3, 40), n(64, 2, 4, 40), n(65, 3, 5, 100)]
    result = reduce_accompaniment(notes, detail='balanced', melody=[n(80, 0, 5)])
    assert [(item.pitch, item.start, item.end) for item in result] == [
        (item.pitch, item.start, item.end) for item in notes]


def test_support_stays_below_melody_for_the_entire_overlap_and_keeps_rest_fills():
    melody = [n(72, 0, 2), n(67, 2, 3)]
    notes = [n(64, 0, 3), n(69, 0, 3), n(72, 0, 2), n(70, 3, 4)]
    result = reduce_accompaniment(notes, detail='balanced', melody=melody)
    assert [(item.pitch, item.start, item.end) for item in result] == [(64, 0, 3), (70, 3, 4)]
    assert [(item.pitch, item.start, item.end) for item in melody] == [(72, 0, 2), (67, 2, 3)]


def test_detailed_accompaniment_can_retain_five_notes():
    notes = cleaned([n(60 + i) for i in range(8)], role='other', detail='detailed')
    assert len(notes) == 5


def test_arrangement_places_melody_above_accompaniment_without_changing_notes():
    parts = {role: SimpleNamespace(notes=[n(60, 0, 8, 40), n(64, 8, 9, 100)])
             for role in ('vocals', 'bass', 'other')}
    balance_piano_arrangement(parts)
    assert min(item.velocity for item in parts['vocals'].notes) > max(
        item.velocity for item in parts['other'].notes)
    assert [item.velocity for item in parts['bass'].notes] == [54, 82]
    for part in parts.values():
        assert [(item.pitch, item.start, item.end) for item in part.notes] == [(60, 0, 8), (64, 8, 9)]
        assert part.notes[0].velocity < part.notes[1].velocity
    # Missing stems and silent recordings are valid.
    balance_piano_arrangement({'vocals': SimpleNamespace(notes=[])})


def test_tempo_override_does_not_import_or_read_audio(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'librosa', None)
    assert estimate_tempo(tmp_path / 'does-not-exist.wav', 87) == (87.0, [])


def test_tempo_analysis_samples_bounded_beginning_middle_and_end(tmp_path, monkeypatch):
    audio = tmp_path / 'long.wav'
    sf.write(str(audio), np.full(22050 * 240, .01, dtype='float32'), 22050)
    lengths = []

    def envelope(*, y, **kwargs):
        lengths.append(len(y))
        return np.ones(100)

    librosa = SimpleNamespace(onset=SimpleNamespace(onset_strength=envelope),
                              beat=SimpleNamespace(beat_track=lambda **kwargs: (np.array([96.2]), np.arange(20))))
    monkeypatch.setitem(sys.modules, 'librosa', librosa)
    bpm, warnings = estimate_tempo(audio, None)
    assert bpm == 96.2
    assert lengths == [30 * 22050] * 3
    assert warnings


def test_tempo_does_not_average_half_and_double_time_into_unobserved_bpm(tmp_path, monkeypatch):
    audio = tmp_path / 'ambiguous.wav'
    samples = np.full(22050 * 100, .01, dtype='float32')
    samples[:22050 * 30] = 0
    sf.write(str(audio), samples, 22050)
    candidates = iter([90.0] * 4 + [180.0] * 4)
    librosa = SimpleNamespace(onset=SimpleNamespace(onset_strength=lambda **kwargs: np.ones(100)),
                              beat=SimpleNamespace(beat_track=lambda **kwargs: (next(candidates), np.arange(20))))
    monkeypatch.setitem(sys.modules, 'librosa', librosa)
    bpm, warnings = estimate_tempo(audio, None)
    assert bpm in (90, 180)
    assert any('Different sections' in message for message in warnings)


def test_silence_reports_tempo_fallback(tmp_path):
    audio = tmp_path / 'silent.wav'
    sf.write(str(audio), np.zeros(22050), 22050)
    bpm, warnings = estimate_tempo(audio, None)
    assert bpm == 120
    assert 'could not be detected' in warnings[0]


def test_c_major_profile_estimates_key_without_changing_pitches():
    notes = [n(pitch, end=weight) for pitch, weight in
             [(60, 4), (62, .8), (64, 2), (65, 1), (67, 3), (69, .8), (71, .8)]]
    assert estimate_key(notes) == 'C major'
    assert [item.pitch for item in notes] == [60, 62, 64, 65, 67, 69, 71]
    assert estimate_key([n(60)]) is None


@pytest.mark.parametrize('bpm', [80, 100, 120, 150])
def test_real_beat_tracker_finds_regular_click_tempo(tmp_path, bpm):
    pytest.importorskip('librosa')
    rate = 22050
    samples = np.zeros(20 * rate, dtype='float32')
    rng = np.random.default_rng(22)
    for at in np.arange(.5, 19.5, 60 / bpm):
        onset = int(at * rate)
        click = rng.normal(0, .2, 600) * np.exp(-np.arange(600) / 80)
        samples[onset:onset + 600] += click
    audio = tmp_path / 'clicks.wav'
    sf.write(str(audio), samples, rate)
    detected, _ = estimate_tempo(audio, None)
    assert detected == pytest.approx(bpm, abs=3)


def test_competing_syncopated_pulse_does_not_force_the_120_bpm_prior():
    librosa = pytest.importorskip('librosa')
    rate = 22050
    frames = np.arange(30 * rate // 256)
    envelope = np.zeros(len(frames))
    # Main beat at 96 BPM, with a competing 128 BPM rhythmic layer. The former
    # single-prior tracker selects ~129; compare acoustic support instead.
    for spacing, strength in [(.625, 2.25), (.46875, 2)]:
        for at in np.arange(.3, 29.5, spacing):
            envelope += strength * np.exp(-.5 * ((frames - at * rate / 256) / 1.2) ** 2)
    old, _ = librosa.beat.beat_track(onset_envelope=envelope, sr=rate,
                                   hop_length=256, trim=False)
    assert float(np.asarray(old).reshape(-1)[0]) == pytest.approx(129, abs=2)
    assert _tempo_from_onsets(envelope, rate) == pytest.approx(96, abs=.2)


def test_dense_chord_duplicates_cannot_change_the_common_onset_phase():
    regular = [n(72, .06 + .5 * i, .4 + .5 * i) for i in range(20)]
    crowded = regular + [n(p, .06 + .5 * i, .4 + .5 * i)
                         for i in range(20) for p in range(36, 70)]
    assert estimate_grid_phase(crowded, tempo_bpm=120, grid='sixteenth') == pytest.approx(
        estimate_grid_phase(regular, tempo_bpm=120, grid='sixteenth'))


def test_shifted_repeated_triplets_keep_equal_spacing_after_phase_alignment():
    notes = [n(64, .06 + i / 6, .06 + (i + 1) / 6) for i in range(18)]
    offset = estimate_grid_phase(notes, tempo_bpm=120, grid='sixteenth')
    assert offset == pytest.approx(.06)
    corrected = [n(item.pitch, max(0., item.start - offset), item.end - offset) for item in notes]
    result = cleaned(corrected, role='vocals')
    assert len(result) == 18
    assert np.diff([item.start for item in result]) == pytest.approx(np.full(17, 1 / 6))


def test_triplet_phase_requires_repeated_evidence_for_missing_slots():
    notes = [n(64, .06 + i * .5, .2 + i * .5) for i in range(10)]
    # A regular quarter line fits the existing straight grid, preserving its phase.
    assert estimate_grid_phase(notes, tempo_bpm=120, grid='sixteenth') == pytest.approx(.06)
    incomplete = [n(64, .06 + beat * .5 + slot / 6, .16 + beat * .5 + slot / 6)
                  for beat in range(8) for slot in (0, 1)]
    # Three or more consistent pairs now supply the previously missing evidence.
    assert estimate_grid_phase(incomplete, tempo_bpm=120, grid='sixteenth') == pytest.approx(.06)
    assert estimate_grid_phase(incomplete[:4], tempo_bpm=120, grid='sixteenth') == 0


def test_repeated_key_evidence_refines_small_tempo_error_without_guessing_beat_level():
    from app.services.audio_analysis import refine_repeat_tempo

    notes = [n(64, .04 + i * .5, .4 + i * .5) for i in range(48)]
    assert refine_repeat_tempo(notes, 121.2) == pytest.approx(120)
    assert refine_repeat_tempo(notes, 96) == 96
    assert refine_repeat_tempo(notes[:12], 121.2) == 121.2
    assert refine_repeat_tempo([], 121.2) == 121.2
    # Distinct beat interpretations stay near their acoustic estimate.
    assert refine_repeat_tempo(notes, 60.6) == pytest.approx(60)


def test_repeated_key_tempo_does_not_flatten_swing_or_changing_tempo():
    from app.services.audio_analysis import refine_repeat_tempo

    swing = np.cumsum([.33, .17] * 24)
    varying = np.cumsum(np.linspace(.49, .51, 48))
    assert refine_repeat_tempo([n(64, at, at + .1) for at in swing], 121.2) == 121.2
    assert refine_repeat_tempo([n(64, at, at + .1) for at in varying], 121.2) == 121.2
    contradictory = [n(64, i * .5, i * .5 + .1) for i in range(48)]
    contradictory += [n(67, i * .495, i * .495 + .1) for i in range(48)]
    assert refine_repeat_tempo(contradictory, 121.2) == 121.2


def test_balanced_backing_omits_a_complete_octave_copy_of_the_melody():
    melody = [n(p, i * .5, i * .5 + .5) for i, p in enumerate([72, 74, 76, 74, 72, 79])]
    echo = [n(item.pitch - 12, item.start, item.end, 75) for item in melody]
    support = [n(48, 0, 3, 70)]
    before = [vars(item).copy() for item in melody + echo + support]
    result = reduce_accompaniment(echo + support, detail='balanced', melody=melody)
    assert [(item.pitch, item.start, item.end) for item in result] == [(48, 0, 3)]
    assert [vars(item) for item in melody + echo + support] == before


def test_octave_copy_rule_preserves_isolated_chords_holds_and_repeated_single_pitch():
    from app.services.audio_analysis import remove_melody_octave_doublings

    melody = [n(p, i * .5, i * .5 + .5) for i, p in enumerate([72, 74, 76, 74, 72, 79])]
    isolated = [n(item.pitch - 12, item.start, item.end) for item in melody[:3]]
    held = [n(60, 0, 4), n(62, .5, 4), n(64, 1, 4), n(62, 1.5, 4)]
    assert remove_melody_octave_doublings(isolated, melody) == isolated
    assert remove_melody_octave_doublings(held, melody) == held
    repeated = [n(72, i * .5, i * .5 + .5) for i in range(10)]
    repeated_bass = [n(60, item.start, item.end) for item in repeated]
    assert remove_melody_octave_doublings(repeated_bass, repeated) == repeated_bass
    complete_copy = [n(item.pitch - 12, item.start, item.end) for item in melody]
    detailed = reduce_accompaniment(complete_copy, detail='detailed', melody=melody)
    assert len(detailed) == len(complete_copy)


# ---------------------------------------------------------------------------
# Sub-Task 3: bass cleanup deletion fixes
# Fast/staccato/quiet bass notes must be retained; glitch fragments still deleted.
# ---------------------------------------------------------------------------

def bass(notes):
    """Run clean_notes with role='bass', detail='balanced' at 120 BPM."""
    return clean_notes(notes, role='bass', detail='balanced', tempo_bpm=120,
                       grid='sixteenth')


def test_fast_bass_32nds_are_retained():
    """16 consecutive 62.5 ms bass notes must survive (previously all 16 deleted)."""
    notes = [n(48, i * 0.0625, (i + 1) * 0.0625) for i in range(16)]
    result = bass(notes)
    assert len(result) == 16, f"Expected 16 fast bass notes, got {len(result)}"
    assert all(r.pitch == 48 for r in result)


def test_staccato_bass_with_spaced_attacks_is_retained():
    """8 staccato 70 ms notes with 250 ms attack spacing must survive."""
    notes = [n(48, i * 0.25, i * 0.25 + 0.07) for i in range(8)]
    result = bass(notes)
    assert len(result) == 8, f"Expected 8 staccato bass notes, got {len(result)}"


def test_quiet_bass_notes_above_minimum_duration_are_retained():
    """Quiet bass notes (velocity 28) with 250 ms duration must survive."""
    notes = [n(48, i * 0.5, i * 0.5 + 0.25, velocity=28) for i in range(8)]
    result = bass(notes)
    assert len(result) == 8, f"Expected 8 quiet bass notes, got {len(result)}"


def test_staccato_bass_does_not_get_extended_to_full_grid_minimum():
    """95 ms staccato bass note must not be extended to 125 ms (one sixteenth at 120 BPM)."""
    notes = [n(48, i * 0.25, i * 0.25 + 0.095) for i in range(8)]
    result = bass(notes)
    assert len(result) == 8
    # None of the notes should be extended to >= 125 ms
    for r in result:
        assert r.end - r.start < 0.125, (
            f"Staccato bass note extended to {(r.end - r.start) * 1000:.1f} ms, expected < 125 ms"
        )


def test_very_short_bass_glitch_fragments_are_still_deleted():
    """20 ms notes with no spacing context are still deleted (genuine glitch)."""
    notes = [n(48, i * 0.02, i * 0.02 + 0.02) for i in range(10)]
    result = bass(notes)
    assert len(result) == 0, f"Expected 0 glitch fragments, got {len(result)}"


def test_very_quiet_bass_glitch_is_still_deleted():
    """Velocity 10 notes are always deleted regardless of duration."""
    notes = [n(48, i * 0.5, i * 0.5 + 0.3, velocity=10) for i in range(5)]
    result = bass(notes)
    assert len(result) == 0, f"Expected 0 very-quiet glitch notes, got {len(result)}"


def test_short_bass_note_with_close_repeat_is_deleted():
    """50 ms notes spaced only 60 ms apart (IOI < 150 ms) are deleted as glitch repeats."""
    # IOI = 60 ms < 150 ms threshold
    notes = [n(48, i * 0.06, i * 0.06 + 0.05) for i in range(8)]
    result = bass(notes)
    assert len(result) == 0, (
        f"Expected glitch repeats to be deleted, got {len(result)}"
    )


def test_bass_cleanup_does_not_affect_other_roles():
    """The bass-specific filter must not change behavior for 'other' or 'vocals'."""
    # Same quiet notes that would survive bass cleanup should still be filtered for 'other'
    quiet_notes = [n(60, i * 0.5, i * 0.5 + 0.25, velocity=28) for i in range(4)]
    other_result = clean_notes(quiet_notes, role='other', detail='balanced',
                               tempo_bpm=120, grid='sixteenth')
    # 'other' velocity floor is 32 so velocity=28 should be filtered out
    assert len(other_result) == 0, (
        f"Expected other-role quiet notes filtered, got {len(other_result)}"
    )


def test_bass_cleanup_does_not_affect_detailed_mode():
    """In detailed mode, the original minimum and velocity floor remain unchanged."""
    # Velocity 28 short note should survive in detailed mode (velocity_floor=24)
    notes = [n(48, i * 0.5, i * 0.5 + 0.3, velocity=28) for i in range(4)]
    detailed_result = clean_notes(notes, role='bass', detail='detailed',
                                  tempo_bpm=120, grid='sixteenth')
    assert len(detailed_result) == 4, (
        f"Expected detailed bass to retain velocity-28 notes, got {len(detailed_result)}"
    )
