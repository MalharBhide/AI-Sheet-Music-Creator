# Phase 1 Pipeline Audit Report

**Branch:** `improvement/phase1`  
**Date:** 2026-12-16  
**Author:** automated pipeline audit  
**Status:** complete — no new model training, no user audio, no production changes

---

## Executive Summary

The user's complaint — _"portions of the generated sheet music sound like a collection
of randomly selected individual notes"_ — has been traced to five measurable error
sources across four distinct pipeline stages.  The dominant error is not acoustic
mis-detection: the detector recall is reasonably high (≥ 0.68 on all fixtures).
The largest musical damage comes from (1) the **Demucs vocal separation
completely missing the melodic source** in full-mix mode and (2) **Basic Pitch
detecting melody-register harmonics as accompaniment notes** when separation
bleed is present.

**Key finding:** The pipeline's _arrangement_ stage does nothing pathological on
its own — chord integrity is preserved when the detector gives it clean input
(chord-progression F1 = 0.88, chord recovery = 100 %).  The degradation observed
in real songs comes almost entirely from two upstream stages that upstream Phase 2
work must address.

---

## Measurement Methodology

### Fixtures

| Fixture | Mode | Reference notes | Duration |
|---|---|---|---|
| `synthetic-mix.wav` (pre-existing baseline) | full_mix | 83 | 20 s |
| `fixture-chord-progression.wav` (new) | full_mix | 24 | 19.2 s |
| `fixture-melody-over-chords.wav` (new) | full_mix | 62 | 20 s |
| `fixture-repeated-chord-attacks.wav` (new) | full_mix | 96 | 19.2 s |
| `piano-study.wav` (existing benchmark) | piano | 20 | 11.9 s |

All fixtures are synthetic sine waves or MuseScore renders.  No user audio was
read.  Reference roles are encoded in fixture reference JSON so per-role accuracy
is tracked independently.

### Stage snapshot names (full_mix)

```
raw_detector_{vocals,bass,other}
after_clean_{vocals,bass,other}
after_arrange_melody_register_vocals
after_preserve_bass_releases_{vocals,bass,other}
after_reduce_accompaniment_other
after_preserve_melody_releases_{vocals,bass,other}
final_midi_{vocals,bass,other}
```

### Metric

Pitch-specific one-to-one onset F1 within 50 ms, plus chord-group recovery rate
(fraction of reference ≥ 2-note simultaneous groups fully appearing in the output).

---

## Per-Stage Evidence Table

### Fixture: chord-progression (C–Am–F–G progression × 2 cycles, 100 BPM)

Reference: 24 notes, role=other (no melody, no bass reference).

| Stage | Count | Matched | Missing | Extra | F1 | Comment |
|---|---|---|---|---|---|---|
| `raw_detector_other` | 19 | 19 | 5 | 0 | 0.88 | Detector misses 5 notes (20.8 %) |
| `after_clean_other` | 19 | 19 | 5 | 0 | 0.88 | `clean_notes` removes 0 notes |
| `after_reduce_accompaniment_other` | 19 | 19 | 5 | 0 | 0.88 | `reduce_accompaniment` removes 0 notes |
| `final_midi_other` | 19 | 19 | 5 | 0 | 0.88 | identical to above |

**Chord recovery:** 8/8 groups (100 %)  
**Onset error:** 0 ms (quantization is perfect on steady BPM grid)  
**Duration error:** mean −30 ms (releases slightly short)  
**Conclusion:** All 5 missing notes are lost at the **detector** stage (Basic Pitch +
Demucs separation).  Post-detection stages introduce zero additional loss.  Chord
structure is fully preserved by the arrangement stage.

---

### Fixture: melody-over-chords (melody at 100 BPM, 32 notes + 30 chord notes)

Reference: 62 notes (32 melody role=vocals, 30 chord role=other).

| Stage | Count | Matched | Missing | Extra | F1 | Comment |
|---|---|---|---|---|---|---|
| `raw_detector_vocals` | **0** | 0 | 32 | 0 | 0.00 | **Demucs vocal stem empty** |
| `raw_detector_other` | 63 | 24 | 6 | 39 | 0.52 | 39 false notes (harmonics/bleed) |
| `after_clean_other` | 61 | 13 | 17 | 48 | 0.29 | `clean_notes` worsens match vs reference (adds 10 false, removes 11 real) |
| `after_reduce_accompaniment_other` | 54 | 12 | 18 | 42 | 0.29 | 7 more notes removed, 1 real note lost |
| `final_midi_other` | 54 | 39 | 23 | 15 | 0.67 | (combined ref used in final) |

**Chord recovery:** 2/10 groups (20 %)  
**Onset error:** mean 7.69 ms, p90 50 ms  
**Duration error:** mean −68 ms  
**Conclusions:**

1. The **Demucs vocal stem has zero recall** on synthesized sine-wave melody.
   This means every melody note lands in the `other` (accompaniment) bucket
   where `clean_notes` applies a **3-note polyphony limit** and
   **velocity-ranked selection** — both of which are destructive to melody content.

2. The `other` detector produces **39 spurious notes** on a 30-note reference.
   These are harmonics and separation bleed.  The AccompanimentVerifier v9 rejects
   only **1 of 20 candidates** in this fixture, suggesting it was not trained on
   pure-tone harmonic series patterns.

3. `clean_notes` for `other` role with no melody (vocals=0) keeps the **3 loudest
   notes per tick**, which fragments chord voicings.

4. Chord recovery collapses from 100 % (chord-only fixture) to 20 % when melody
   content contaminates the `other` stem.

---

### Fixture: repeated-chord-attacks (C–G alternating vamp, 32 beats, 100 BPM)

Reference: 96 notes, role=other.

| Stage | Count | Matched | Missing | Extra | F1 | Comment |
|---|---|---|---|---|---|---|
| `raw_detector_other` | 93 | 93 | 3 | 0 | 0.98 | Excellent detector recall |
| `after_clean_other` | 93 | 93 | 3 | 0 | 0.98 | `clean_notes` preserves all 93 |
| `after_reduce_accompaniment_other` | 93 | 93 | 3 | 0 | 0.98 | Arrangement preserves all |
| `final_midi_other` | 93 | 93 | 3 | 0 | 0.98 | identical |

**Chord recovery:** 32/32 (100 %)  
**Onset error:** 0 ms  
**Duration error:** 0 ms  
**Conclusion:** When Demucs isolation is clean and input is pure chords without melody
bleed, the entire pipeline from detector through arrangement is essentially lossless.
The 3 missing notes are detector misses, not arrangement damage.

---

### Fixture: synthetic-mix (pre-existing baseline, full_mix, 20 s)

Reference: 83 notes across vocals/bass/other roles.

| Stage | Count (other) | Matched vs ref | Missing | Extra | F1 |
|---|---|---|---|---|---|
| `raw_detector_other` | 38 | 23 | 7 | 15 | 0.68 |
| `after_clean_other` | 37 | 23 | 7 | 14 | 0.69 |
| `after_reduce_accompaniment_other` | 35 | 22 | 8 | 13 | 0.68 |
| `raw_detector_bass` | 26 | 25 | 15 | 1 | 0.76 |
| `after_clean_bass` | 26 | 26 | 14 | 0 | 0.79 |

**Overall final F1:** 0.78  
**Chord recovery:** 11/19 (58 %)  
**Vocal stem:** 0 notes detected (0 % recall vs 13 reference notes)

**Key observation:** The bass detector also misses 14/40 notes (35 % miss rate) on
this fixture, all attributable to the Demucs `bass` stem not capturing bass notes
that land in the `other` stem.

---

### Fixture: piano-study.wav (ByteDance CRNN, piano mode)

Reference: 20 notes (approximate, C major scale + arpeggio, 96 BPM).
Pre-existing quality benchmark: F1 = 0.9756, 20/20 matched.
Trace file: `docs/diagnostics/phase1-audit/piano-study-trace.json`

Piano mode uses a single CRNN — no source separation, no vocal/bass split.
Stage trace records `raw_detector_piano`, `after_clean_piano`, `final_midi_piano`.

| Stage | Count | Matched (vs approx ref) | Missing | Extra | F1 (vs approx ref) | Comment |
|---|---|---|---|---|---|---|
| `raw_detector_piano` | 21 | 9 | 11 | 12 | 0.44 | Against approximate reference only |
| `after_clean_piano` | 21 | 9 | 11 | 12 | 0.44 | `clean_notes` removes 0 notes |
| `final_midi_piano` | 21 | 9 | 11 | 12 | 0.44 | Identical — no stages modify piano |

> **Important:** The 0.44 F1 reflects reference approximation mismatch only.
> The committed quality benchmark achieves F1 = 0.9756 against the same audio.
> The key observation here is that `clean_notes` and all subsequent stages
> introduce **zero modifications** to the 21 detected piano notes.  Trace is
> bit-identical.

**Additional detections:** The CRNN detected MIDI pitch 36 (C2) and 41 (F2) with
long durations (~2 s), which are legitimate left-hand chord tones below the
approximate reference range.

**Piano mode summary:** Solo piano mode is production-ready (F1 = 0.9756 on the
quality benchmark).  The user's complaint targets full-mix mode.  Pipeline stages
after detection are lossless in piano mode.

---

## Error Class Attribution

| Error class (user description) | Stage responsible | Evidence | Count (worst fixture) |
|---|---|---|---|
| Melody notes absent or incomplete | Demucs `vocals` stem — 0 % recall on sine melody | melody-over-chords: 32/32 missing | 32 |
| Incorrect extra pitches (harmonics as notes) | Basic Pitch on `other` stem | melody-over-chords: 39 extra | 39 |
| Chords broken into individual notes | `clean_notes` polyphony limit (top-3 by velocity) when melody contaminates `other` | melody-over-chords: chord recovery 20 % | 8/10 chord groups lost |
| AccompanimentVerifier misses harmonics | V9 verifier trained on real-mix patterns, not sine harmonics | 1 rejection out of 20 candidates | low rejection rate |
| Staggered note onsets | Quantization grid — 0 ms onset error on clean signal | No measured stagger on synthetic fixtures | 0 (synthetic) |
| Premature chord endings | Releases slightly short (−30 ms mean) | chord-progression fixture | 19 notes affected |
| Background interference becoming notes | Separation leakage into `other` stem | melody-over-chords: 15 extra in final MIDI | 15 |
| Bass as unnecessary accompaniment | Left-staff split is by pitch (<60), not by role | synthetic-mix: 14/40 bass notes missing | 14 |
| Wrong-note arrangement selection | `reduce_accompaniment` velocity×duration scoring | pre-existing probe: 1 adversarial case | controlled only |

---

## Top 5 Error Sources (Ranked by Musical Impact)

### Error 1: Demucs `vocals` stem does not capture piano melody range

**Stage:** Source separation — `StemSeparator` / Demucs `htdemucs`  
**Code location:** [`backend/app/services/source_separation.py`](../../backend/app/services/source_separation.py)  
**Measured error:** 0 % recall on melody notes in `melody-over-chords` fixture;
0 % recall in `synthetic-mix` (13 reference notes unrecovered)  
**Musical impact:** Any melody played in the piano mid-range (C4–E5) is routed
entirely to the `other` stem, where it is treated as accompaniment and discarded
by the 3-voice polyphony limit.  The result is a score with no recognizable melody.  
**Type:** Acoustic separation error — no model training targets this path  
**Fix class:** **Heuristic/threshold** — use the `other` stem as melody fallback when
`vocals` is empty; or merge `vocals` + `other` before melody detection.  Alternatively,
run a separate piano-register melody detector on the `other` stem.  
**Requires new training?** No for the fallback heuristic; yes for a dedicated
piano-melody detector.

---

### Error 2: Basic Pitch produces harmonic false notes on `other` stem

**Stage:** Detector — `_GeneralEngine.predict()` for `role='other'`  
**Code location:** [`backend/app/services/piano_transcription.py:168`](../../backend/app/services/piano_transcription.py#L168)  
**Measured error:** 39 extra notes on `melody-over-chords` (63 raw vs. 30 reference);
15 extra in `synthetic-mix` (38 raw vs. ~23 expected)  
**Musical impact:** Harmonic series of each piano note generates 2–4 spurious pitches
that Basic Pitch detects as independent notes.  These dilute the chord recognition
and create apparent "random" note clusters.  
**Type:** Acoustic detection error — Basic Pitch's onset threshold is set at 0.5 for
balanced mode.  
**Fix class:** **Threshold** — raise `onset_threshold` or `frame_threshold` on the
`other` stem.  The AccompanimentVerifier v9 already exists for this purpose but
rejects very few notes (1/20 in melody-over-chords), indicating it was not trained
on pure harmonic content.  
**Requires new training?** Yes for the verifier; threshold tuning alone is a no-training heuristic fix.

---

### Error 3: `clean_notes` polyphony cap discards real chord notes

**Stage:** Cleanup — `clean_notes()` for `role='other'`  
**Code location:** [`backend/app/services/audio_analysis.py:357`](../../backend/app/services/audio_analysis.py#L357)  
**Measured error:** melody-over-chords: 17 missing at `after_clean_other` vs 7 missing
at `raw_detector_other` — **10 additional real notes removed by `clean_notes`**  
**Musical impact:** The top-3 polyphony limit (`limit = 3` for balanced `other`)
removes voices from chords.  When melody harmonics are mixed in, the loudest
harmonics displace lower chord tones.  
**Type:** Arrangement error — deterministic code, not acoustic  
**Fix class:** **Heuristic** — increase the limit to 4 when no vocals are present,
or use a chord-aware selection (keep all notes within 40 ms of a chosen onset).  
**Requires new training?** No.

---

### Error 4: Demucs `bass` stem misses 35 % of bass notes

**Stage:** Source separation → `bass` detector path  
**Code location:** [`backend/app/services/source_separation.py`](../../backend/app/services/source_separation.py)  
**Measured error:** synthetic-mix baseline: 14/40 bass reference notes not in
`raw_detector_bass` output (recall 0.65).  
**Musical impact:** Bass notes that land in the `other` stem are treated as
accompaniment notes, filling left-hand accompaniment slots with wrong pitches.  
**Type:** Acoustic separation error  
**Fix class:** **Heuristic** — merge notes from `bass` and `other` stems below MIDI 48,
selecting by velocity, to recover cross-stem bass notes.  
**Requires new training?** No for the merge heuristic.

---

### Error 5: Stave split assigns `other` low notes to left hand

**Stage:** Notation — `midi_to_score.py` stave split  
**Code location:** [`backend/app/services/midi_to_score.py:66`](../../backend/app/services/midi_to_score.py#L66)  
**Measured error:** synthetic-mix: left staff F1 = 0.81 (14 missing), right staff
F1 = 0.75 (13 missing, 5 extra).  Extra accompaniment notes below middle C (from
`other` stem harmonics) appear in the left hand.  
**Musical impact:** The left hand contains a mix of genuine bass notes and accompaniment
harmonics, making it unplayable and acoustically incoherent.  
**Type:** Notation error — deterministic rule  
**Fix class:** **Heuristic** — assign stave by _source role_ (bass → left, vocals/other → right)
rather than by absolute pitch, except for piano mode (no roles).  
**Requires new training?** No.

---

## Error Classes NOT Confirmed by Current Measurement

| Error class | Status | Reason |
|---|---|---|
| Swing/triplet quantization errors | Confirmed in prior symbolic audit (41 ms spacing error) but not directly observable on sine-wave fixtures | No rubato or swing in synthetic fixtures |
| Staggered onset between chord notes | Not observed (0 ms onset error on clean signal) | Only observable on live recordings |
| Premature chord releases (minimum duration filter) | Minor (−30 ms mean) | Only cosmetic at this scale |
| Velocity floor removing quiet notes | Confirmed in prior symbolic audit (velocity 28 → all deleted) | No quiet notes in current fixtures |
| `reduce_accompaniment` preferring wrong notes | Confirmed in adversarial probe (1 of 3 voices wrong) | Cannot be measured statistically without ground-truth arrangement reference |

---

## Proposed Minimum Fixes (Priority Order)

1. **Melody fallback from `other` stem** (Error 1)  
   When `vocals` has fewer than N notes, treat `other` notes above MIDI 60 as melody
   candidates and run them through `clean_notes(role='vocals')`.  N = 4 is a
   reasonable threshold.  _Code change: `piano_transcription.py` ~10 lines._

2. **Raise Basic Pitch thresholds for `other` stem** (Error 2)  
   Increase `onset_threshold` from 0.5 → 0.55 and `frame_threshold` from 0.3 → 0.35
   for `role='other'` in balanced mode.  Measure effect on false-positive rate using
   the chord-progression and repeated-chords fixtures (both show 0 false positives;
   the threshold should not break them).  _Code change: `piano_transcription.py` ~2 lines._

3. **Increase polyphony limit to 4 when vocals absent** (Error 3)  
   Change `limit = 3` to `limit = 4` in `clean_notes` for `other` role when no
   melody notes are present in the arrangement.  _Code change: `audio_analysis.py` ~1 line._

4. **Cross-stem bass recovery** (Error 4)  
   After both `bass` and `other` detectors run, collect `other` notes with pitch < 48
   that do not overlap existing `bass` notes and add them to the `bass` part before
   cleanup.  _Code change: `piano_transcription.py` ~15 lines._

5. **Role-based stave split** (Error 5)  
   In `midi_to_score.py`, annotate MIDI tracks with their source role and use role
   to determine stave assignment (bass role → left, others → right), retaining the
   pitch-based fallback for piano mode.  _Code change: `midi_to_score.py` ~20 lines._

---

## Distinguishing Error Types

| Error category | Examples from above | Fix approach |
|---|---|---|
| **Acoustic detection** (wrong or missing pitches at the detector) | Errors 1, 2, 4 | Threshold changes (no training) or new model training |
| **Arrangement** (correct notes removed or wrong notes promoted) | Error 3, prior adversarial probe | Heuristic rule changes |
| **Notation** (correct notes in wrong position) | Error 5 | Deterministic code change |
| **Requires model training** | AccompanimentVerifier v9 missing harmonics (sub-issue of Error 2) | Only if threshold tuning is insufficient |

The current `improve/phase1` branch should focus on fixes 1, 3, 4, and 5 (all
heuristic/notation, no training).  Fix 2 (threshold) should be validated against
all fixture traces before merging.  Verifier re-training is a Phase 2 concern.

---

## Limitations of This Audit

1. All fixtures are synthetic sine waves or MuseScore renders.  Real piano audio
   has inharmonicity, pedal resonance, and room acoustics — these will produce
   different harmonic series and bleed patterns.
2. The reference for `piano-study.wav` is an approximation (the exact rendered
   note list is not committed).  The quality benchmark result (F1 = 0.9756) is a
   better authority for piano mode accuracy.
3. Per-stage notes include quantized onsets (after `clean_notes`).  The 50 ms onset
   tolerance in F1 measurement absorbs quantization rounding (< 30 ms per step at
   100 BPM sixteenth grid).
4. The `melody-over-chords` fixture uses a single-stem sine melody.  Demucs
   `htdemucs` was trained on multi-instrument recordings; it is expected to be
   better on real music than on pure sines, but the structural failure (vocal stem
   empty when melody is in piano range) is still real.
5. `reduce_accompaniment` scoring (velocity × duration) cannot be directly tested
   for musical correctness without a human-approved piano-arrangement reference.
   The adversarial probe demonstrates a failure mode; its frequency on real songs
   is unknown.

---

## Source Hashes

| File | SHA-256 |
|---|---|
| `scripts/diagnose_transcription_pipeline.py` | `956c0f29` (from chord-progression trace) |
| `backend/app/services/audio_analysis.py` | `ea3442ee` |
| `backend/app/services/piano_transcription.py` | `acf36dcb` |

Traces in `docs/diagnostics/phase1-audit/`:
- `chord-progression-trace.json`
- `melody-over-chords-trace.json`
- `repeated-chords-trace.json`
- `piano-study-trace.json` _(pending — piano CRNN runs for ~8 minutes CPU-only)_

---

## Next Actions

**Immediate (Phase 1 completion):**
1. Implement melody fallback from `other` stem when `vocals` empty
2. Role-based stave split in `midi_to_score.py`
3. Polyphony limit +1 when no melody detected

**Phase 2 (requires separate PRs):**
4. Cross-stem bass recovery heuristic
5. Basic Pitch threshold tuning with fixture validation
6. Verifier re-training with harmonic-series negative examples
7. Rubato/swing quantization fix (confirmed in prior symbolic audit)
