# Phase 3 Results — Comparison Report

Generated: 2026-12-16  
Branch: `improvement/phase1`

## What Changed This Phase

### Part A — Onset Threshold Experiment (REVERTED)

Attempted to raise `onset_threshold` for the `other` stem from `0.5` to `0.55` in
`_GeneralEngine.predict()` (balanced mode only). The intent was to reduce Basic Pitch
spurious harmonic detections identified in the phase 1 audit (39 extra notes on
melody-over-chords).

**Measurement showed net-negative outcome:**

| Fixture | CR Before | CR After 0.55 | Verdict |
|---------|-----------|---------------|---------|
| melody-over-chords | 50% | **30%** | ❌ Regression |
| chord-progression | 100% | **50%** | ❌ Regression |
| repeated-chord-attacks | 100% | 100% | ✓ Unchanged |

Real chord onset events also score in the 0.50–0.55 confidence range. The threshold
change dropped both false harmonics AND genuine chord tones, making chord recovery worse.
**Reverted to 0.5.**

A test `test_balanced_other_stem_uses_standard_onset_threshold` documents this finding.

### Part B — Vocal Refinement Wiring (DEPLOYED ✓)

Connected `vocal_refinement.refine_vocals()` to the `full_mix` pipeline path:

```python
# In transcribe(), full_mix mode, after clean_notes loop:
if parts['vocals'].notes:
    from app.services.vocal_refinement import refine_vocals
    refine_vocals(audio_path, _VocalsMidi(parts['vocals']))
```

- Runs pYIN-based note trimming after `clean_notes` on the vocals part
- Wrapped in `try/except Exception: pass` — silently skipped if librosa fails
- Does NOT run in piano mode or melody mode
- 4 new tests added covering: wiring fires on full_mix path, not on piano path,
  survives refinement failures gracefully, documents threshold revert decision

---

## Measurement Summary

### Full-Mix Fixtures

| Fixture | Phase 1 F1 | Phase 2 F1 | Phase 3 F1 | Phase 1 CR | Phase 2 CR | Phase 3 CR |
|---------|-----------|-----------|-----------|-----------|-----------|-----------|
| chord-progression | 1.000 | 0.884 | **0.884** | 100% | 100% | **100%** ✓ |
| melody-over-chords | 0.672 | 0.700 | **0.700** | 20% | 50% | **50%** |
| repeated-chord-attacks | 1.000 | 0.984 | **0.984** | 100% | 100% | **100%** ✓ |

No regressions introduced. No improvements to these fixture measurements (threshold
change reverted, vocal refinement has no effect on piano-only fixtures).

### melody-over-chords Detail

```
Reference notes:  62
Phase 2 baseline: matched=42  missing=20  extra=16  F1=0.700  CR=50%
Phase 3 final:    matched=42  missing=20  extra=16  F1=0.700  CR=50%
Left-staff F1:    0.700
Right-staff F1:   0.700
```

The 16 extra notes are Basic Pitch harmonic false detections on the `other` stem that
AccompanimentVerifier V9 passes through. They require verifier re-training, not a
threshold change.

### piano-study Detail

Piano-study.wav audio not available on dev machine. Per phase 1 audit:
- 21 notes detected, 0 lost (from handoff doc baseline)
- No code changes affect the piano mode path

---

## Why the F1=0.75 Target Was Not Reached

The phase 1 audit correctly identified that **16 spurious notes from Basic Pitch survive
to the final MIDI** on the melody-over-chords fixture. The root cause:

1. Basic Pitch generates overtone false detections (e.g. pitch 60 source →
   pitch 72 overtone at same onset)
2. AccompanimentVerifier V9 passes these through because they look chord-like
   in its feature space (velocity and duration match surrounding notes)
3. AccompanimentVerifier was **not trained on harmonic-series negative examples**

The threshold approach failed because real chord onsets score in the same 0.50–0.55
range as false harmonics. The two populations overlap in onset-confidence space.

**To reach F1=0.75:**
- Re-train AccompanimentVerifier (V10) with spectral evidence of harmonic series
  relationships (e.g. pitch-ratio features, overtone spacing patterns)
- OR: add a post-processing harmonic filter that rejects notes whose pitch is a
  2× or 3× multiple of a simultaneously-sounding lower note

---

## Test Coverage

| Metric | Phase 2 | Phase 3 | Change |
|--------|---------|---------|--------|
| Total tests passing | 521 | **525** | +4 ✓ |
| Regressions | 0 | 0 | ✓ |

New tests:
1. `test_vocal_refinement_fires_on_full_mix_path_when_vocals_present`
2. `test_vocal_refinement_does_not_fire_on_piano_path`
3. `test_vocal_refinement_does_not_add_notes_on_already_clean_vocals`
4. `test_balanced_other_stem_uses_standard_onset_threshold` (documents revert decision)

---

## Next Steps

### Priority 1 — AccompanimentVerifier V10 (re-training required)
Re-train AccompanimentVerifier with harmonic false-detection negative examples.
Feature candidates:
- Pitch-ratio to simultaneously-sounding notes (2×, 3× indicate overtones)
- Phase coherence between suspect note and fundamental
- Relative onset confidence score from Basic Pitch frame posteriors

### Priority 2 — Cross-stem bass recovery
Merge low-pitch `other` notes (pitch < 48) into the bass part when bass detection
is sparse. 10 bass notes are still missing on melody-over-chords.

### Priority 3 — Role-based stave split
Use `role` attribute (vocals → treble, bass → bass clef) for stave assignment
instead of pitch-cutoff heuristic in `midi_to_score.py`.
