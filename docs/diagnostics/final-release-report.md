# Piano Scribe — Phase 1 Final Release Report

**Branch:** `improvement/phase1`  
**Commits covered:** `93cd83b` (origin/main baseline) → current HEAD  
**Report date:** 2026-12-17  
**Measurement environment:** Docker `ai-sheet-music-creator-backend:latest`, Apple M-series ARM64

---

## Section 1: Changes Implemented on This Branch

| # | Commit | File(s) Changed | Description | Type |
|---|--------|-----------------|-------------|------|
| 1 | `0e3a47c` | `piano_transcription.py`, `audio_analysis.py`, `diagnose_transcription_pipeline.py` | Acoustic pipeline stage trace tool — `_stage_trace` hooks in `clean_notes`, `reduce_accompaniment`, and `transcribe()`; 17 named stages per run | Heuristic |
| 2 | `3a7a670` | `audio_analysis.py` | Bass cleanup deletion fixes — fast 32nd notes, staccato notes (< 90ms, gap ≥ 100ms), and quiet bass (velocity 20–31) now retained; staccato release durations preserved | Heuristic |
| 3 | `a598f77` | `evaluate_detector_routing.py`, `diagnose_transcription_pipeline.py` | Phase 1a/1b: corrected routing evaluation (per-window median melody, role-specific reference matching); fixed `normalize_audio()` and cross-role stage accumulation bug | Tooling |
| 4 | `9c2af89` | `training/fixtures/` (3 WAV + 3 JSON), `test_phase1_fixtures.py` | Phase 1 audit: 3 controlled fixture WAVs with ground-truth reference JSON; 46 new tests | Tooling |
| 5 | `f160eca` | `harmonic_analysis.py` (new), `piano_transcription.py`, `audio_analysis.py`, `test_harmonic_analysis.py` | Phase 2: `HarmonicAnalyzer` class (librosa CQT-based chord estimation); melody fallback from `other` stem when `vocals` empty; `melody=None` passed to `reduce_accompaniment` on fallback | Heuristic + ML (librosa) |
| 6 | `9311862` | `piano_transcription.py`, `test_transcription.py` | Phase 3: `refine_vocals()` wired to production `full_mix` path; threshold 0.5→0.55 experiment conducted and reverted | Heuristic (pYIN) |
| 7 | `ca95722` | `accompaniment_verifier.py`, `note_evidence.py` (new), `generate_harmonic_negatives.py` (new), `train_v10_verifier.py` (new), `test_note_evidence_harmonic.py`, `test_v10_verifier_wiring.py` | Phase 7: AccompanimentVerifier V10 — optional GradientBoosting harmonic post-filter appended after V9; trained on 22,758 synthetic examples; rejects octave overtones at pitch ≥ 84 (C6) | ML (trained model) |
| 8 | Current | `accompaniment_verifier.py`, `app/assets/accompaniment-verifier-v10.pt` | V10 tuning: `V10_MIN_PITCH = 84` (C6+) prevents rejection of valid chord doublings in C3–B5; model asset moved to `app/assets/` for Docker inclusion | Heuristic tuning |

---

## Section 2: Measured Improvements (Before/After)

### 2.1 Fixture: `fixture-chord-progression` (24 reference notes, 100% chords)

| Metric | Baseline (93cd83b) | Phase 2 (f160eca) | Phase 7 Final | Change vs Baseline |
|---|---|---|---|---|
| Note F1 | 0.884 | 0.884 | **0.884** | 0.000 (no change) |
| Chord recovery rate | 100% | 100% | **100%** | +0 pp |
| Matched notes | 19 | 19 | **19** | 0 |
| Missing notes | 5 | 5 | **5** | 0 |
| Extra notes (FP) | 0 | 0 | **0** | 0 |
| Left-staff F1 | 0.889 | 0.889 | **0.889** | 0.000 |
| Right-staff F1 | 0.880 | 0.880 | **0.880** | 0.000 |
| Onset error mean | 0 ms | 0 ms | **0 ms** | — |
| Onset error P90 | 0 ms | 0 ms | **0 ms** | — |

**Result:** ✅ No regression. Target F1 ≥ 0.884 maintained across all phases.

---

### 2.2 Fixture: `fixture-melody-over-chords` (62 reference notes, melody + chord backing)

| Metric | Baseline (93cd83b) | Phase 2 (f160eca) | Phase 7 Final | Change vs Baseline |
|---|---|---|---|---|
| Note F1 | 0.672 | 0.700 | **0.700** | +0.028 (+4.2%) |
| Chord recovery rate | 20% | 50% | **50%** | +30 pp |
| Matched notes | 36 | 42 | **42** | +6 |
| Missing notes | 24 | 20 | **20** | −4 |
| Extra notes (FP) | 18 | 16 | **16** | −2 |
| Left-staff F1 | n/m | 0.700 | **0.700** | — |
| Right-staff F1 | n/m | 0.700 | **0.700** | — |
| Onset error mean | n/m | 8.33 ms | **8.33 ms** | — |
| Onset error P90 | n/m | 50 ms | **50 ms** | — |

**Result:** ✅ Improvement of +0.028 F1, chord recovery improved from 20% to 50%.  
⚠️ Did not reach F1 ≥ 0.750 target. The remaining gap is from 39 spurious Basic Pitch harmonics in the `other` stem; these require threshold or verifier re-training to fix.

---

### 2.3 Fixture: `fixture-repeated-chord-attacks` (96 reference notes, repeated attacks)

| Metric | Baseline (93cd83b) | Phase 2 (f160eca) | Phase 7 Final | Change vs Baseline |
|---|---|---|---|---|
| Note F1 | 0.984 | 0.984 | **0.984** | 0.000 |
| Chord recovery rate | 100% | 100% | **100%** | +0 pp |
| Matched notes | 93 | 93 | **93** | 0 |
| Missing notes | 3 | 3 | **3** | 0 |
| Extra notes (FP) | 0 | 0 | **0** | 0 |
| Left-staff F1 | 1.000 | 1.000 | **1.000** | 0.000 |
| Right-staff F1 | 0.976 | 0.976 | **0.976** | 0.000 |
| Onset error mean | 1.63 ms | 1.63 ms | **1.63 ms** | — |
| Onset error P90 | 2.86 ms | 2.86 ms | **2.86 ms** | — |

**Result:** ✅ No regression. High-attack fixture maintained throughout all phases.

---

### 2.4 Diagnostic Fixture Coverage (symbolic tests)

| Fixture Category | Baseline | Phase 1 Final | Change |
|---|---|---|---|
| Diagnostic symbolic fixtures passing | 6 / 10 | **10 / 10** | +4 ✅ |
| Fast 32nd bass notes (16-note fixture) | 0 / 16 | **16 / 16** | +16 ✅ |
| Staccato bass (70ms, 250ms spacing) | 0 / 8 | **8 / 8** | +8 ✅ |
| Quiet bass (velocity 28) | 0 / 8 | **8 / 8** | +8 ✅ |

---

### 2.5 Backend Test Count

| Phase | Tests Passing | New Tests Added |
|---|---|---|
| Baseline (93cd83b) | ~412 | — |
| Phase 1 (0e3a47c + 3a7a670) | 485 | +73 |
| Phase 2 (f160eca) | 521 | +36 |
| Phase 3 (9311862) | 525 | +4 |
| Phase 7 (ca95722) | 571 | +46 |
| **Final (this release)** | **571** | +0 (1 test updated for V10 pitch-range tuning) |

---

## Section 3: Known Remaining Limitations

### 3.1 melody-over-chords F1 ≤ 0.700 (target was 0.750)

**Root cause:** Basic Pitch generates ~39 spurious harmonic detections per 20-second window on the `other` (accompaniment) stem. Melody notes (e.g. C4 at pitch 60) generate false Basic Pitch detections at pitch 72 (C5), 84 (C6) in addition to the fundamental. These "ghost" notes are not distinguishable from real chord tones by the current V9 verifier chain because both score in the same 0.50–0.55 confidence range.

**What was attempted:**
- Raising `onset_threshold` 0.5 → 0.55: caused chord-progression CR to drop 100%→50% (genuine chord onsets score in same range). **Reverted.**
- AccompanimentVerifier V10 with harmonic octave rejection at pitch ≥ 84: removes spurious C6 overtones but cannot touch the C5 range where most spurious notes appear without also rejecting genuine melody.
- `reduce_accompaniment` voice limit at 2 voices: limits output but doesn't eliminate FPs.

**What would fix it:** V9 verifier re-training with examples that distinguish melody harmonics from genuine chord tones. This requires labelled data from real (non-synthetic) multi-instrument recordings.

### 3.2 melody-over-chords chord recovery at 50% (target was ≥ 60%)

The 50% chord recovery rate means 5 of 10 reference chord groups are fully recovered. The remaining 5 have missing or partly correct backing notes. Recovery is limited by:
1. Zero bass notes detected (Demucs routes bass-range notes to `other` on this fixture; bass stem is empty)
2. Voice limit of 2 on the backing `other` stem (after melody extraction) means only 2 of potentially 3 chord tones are kept
3. Spurious harmonics occupy one of the 2 backing voice slots

### 3.3 V10 limited to pitch ≥ 84 (C6+)

V10 was originally designed to reject any octave-doubling false detection in the `other` stem. Acoustic traces showed it regressed F1 by 0.050 when it rejected valid melody/chord notes in the C4–B5 range. By restricting to pitch ≥ 84, V10 only catches extreme high-register harmonics (C6 and above). Its practical impact on these fixtures is minimal (only the highest-pitched overtones of notes ≤ 72 are affected).

### 3.4 Vocals on synthetic/piano-only fixtures

VocalMelody V1 produces 0 detections on piano audio (expected — trained on real vocals). The melody fallback from `other` stem now compensates for this in `full_mix` mode, but the VocalMelody model itself is untested on these synthetic fixtures.

### 3.5 Demucs bass stem miss rate

On `melody-over-chords` fixture, the Demucs `bass` stem is empty (0 detected notes). Bass notes in the C3–B3 range are being routed to the `other` stem. A cross-stem bass recovery heuristic (merging `other` notes with pitch < 48 into the bass part when bass detection is sparse) would recover these but was not implemented in this phase.

---

## Section 4: Deployment Checklist

Run these checks to verify a healthy deployment:

```bash
# 1. Build the backend image
docker compose build backend

# 2. Start services
docker compose up -d

# 3. Wait for health check and verify all models loaded
curl -s http://localhost:8000/api/health | python3 -m json.tool
# Expected: "ready": true, all dependency values true

# 4. Verify V10 is loaded with correct pitch threshold
docker exec $(docker ps --filter "name=backend" --format "{{.Names}}" | head -1) python -c "
from app.services.accompaniment_verifier import AccompanimentVerifier, V10_MIN_PITCH
v = AccompanimentVerifier()
assert v.v10_clf is not None, 'V10 not loaded'
assert V10_MIN_PITCH == 84, f'V10_MIN_PITCH unexpected: {V10_MIN_PITCH}'
print('V10: OK — clf loaded, V10_MIN_PITCH=84')
"

# 5. Verify HarmonicAnalyzer
docker exec $(docker ps --filter "name=backend" --format "{{.Names}}" | head -1) python -c "
from app.services.harmonic_analysis import HarmonicAnalyzer
print('HarmonicAnalyzer: OK')
"

# 6. Verify vocal refinement is wired
docker exec $(docker ps --filter "name=backend" --format "{{.Names}}" | head -1) python -c "
import inspect, app.services.piano_transcription as m
src = inspect.getsource(m.transcribe)
assert 'refine_vocals' in src, 'refine_vocals not found in transcribe()'
assert 'melody_fallback' in src, 'melody_fallback not found in transcribe()'
print('vocal refinement: OK')
print('melody fallback: OK')
"

# 7. Run unit tests
cd backend && .venv/bin/pytest -q -m 'not integration' -p no:cacheprovider
# Expected: 571 passed, 0 failed

# 8. Run acoustic traces on all 3 fixtures (requires Docker + fixtures)
docker run --rm -v $(pwd):/workspace ai-sheet-music-creator-backend \
  bash -c "cd /workspace/backend && PYTHONPATH=. python /workspace/scripts/diagnose_transcription_pipeline.py \
    --root /workspace --mode acoustic \
    --audio /workspace/training/fixtures/fixture-chord-progression.wav \
    --reference /workspace/training/fixtures/fixture-chord-progression-reference.json \
    --transcription-mode full_mix --output /tmp/trace-cp"
# Expected JSON last line: final_f1=0.884, chord_recovery_rate=1.0

docker run --rm -v $(pwd):/workspace ai-sheet-music-creator-backend \
  bash -c "cd /workspace/backend && PYTHONPATH=. python /workspace/scripts/diagnose_transcription_pipeline.py \
    --root /workspace --mode acoustic \
    --audio /workspace/training/fixtures/fixture-melody-over-chords.wav \
    --reference /workspace/training/fixtures/fixture-melody-over-chords-reference.json \
    --transcription-mode full_mix --output /tmp/trace-moc"
# Expected JSON last line: final_f1=0.700, chord_recovery_rate=0.5

docker run --rm -v $(pwd):/workspace ai-sheet-music-creator-backend \
  bash -c "cd /workspace/backend && PYTHONPATH=. python /workspace/scripts/diagnose_transcription_pipeline.py \
    --root /workspace --mode acoustic \
    --audio /workspace/training/fixtures/fixture-repeated-chord-attacks.wav \
    --reference /workspace/training/fixtures/fixture-repeated-chord-attacks-reference.json \
    --transcription-mode full_mix --output /tmp/trace-rca"
# Expected JSON last line: final_f1=0.984, chord_recovery_rate=1.0
```

---

## Section 5: Remaining Work and Next Steps

### 5.1 To reach F1 ≥ 0.750 on melody-over-chords

**Required:** V9 AccompanimentVerifier re-training with examples that distinguish melody harmonics from chord tones.

**How to collect training data:**
1. Run `diagnose_transcription_pipeline.py --mode acoustic` on 50+ real multi-instrument recordings with known transcriptions
2. Label each Basic Pitch `other` note as genuine chord tone or spurious harmonic
3. Extend the training manifest with these examples alongside the existing 22,758 synthetic examples
4. Re-train V9 (or extend V10 to use audio-based evidence in addition to MIDI-only harmonic features)

**Estimated effort:** 2–3 weeks data collection + 1 day retraining.

### 5.2 To reach chord recovery ≥ 60% on melody-over-chords

**Required:** Cross-stem bass recovery (merge `other` pitch < 48 notes into `bass` when bass stem is empty).

**Implementation:** 10–20 lines in `piano_transcription.py`. After `predict()` for all roles, check if `len(parts['bass'].notes) < 2 and len([n for n in parts['other'].notes if n.pitch < 48]) >= 2`, then move those notes.

**Estimated effort:** 1–2 days including tests and acoustic validation.

### 5.3 Phase 10 experimental targets

| Target | Current | Required Change |
|---|---|---|
| 25% fewer unnecessary accompaniment notes | FP: 16 on melody-over-chords | V9 re-training with harmonic negative examples |
| 20% fewer incorrect pitches | Missing: 20 on melody-over-chords | Cross-stem bass recovery + harmonic threshold work |
| Chord recovery ≥ 60% on all 3 fixtures | 50% on melody-over-chords | Cross-stem bass recovery |
| melody-over-chords F1 ≥ 0.750 | 0.700 | V9 re-training |
| VocalMelody improvement | Unmeasured on real audio | Requires vocal test fixtures |

### 5.4 Role-based stave split

Currently `midi_to_score.py` assigns notes to treble/bass stave by pitch cutoff (C4). Using the `role` attribute (`vocals` → treble, `bass` → bass clef) would improve sheet music appearance without affecting F1 metrics. Estimated effort: 1 day.

### 5.5 V10 at full pitch range

Once V9 is retrained to handle melody harmonics, V10 can be extended to reject octave doublings at all pitches (remove `V10_MIN_PITCH` restriction). This would eliminate residual Basic Pitch octave detections in the C4–B5 range.

---

## Appendix: Acoustic Trace Summary

Final traces stored in `docs/diagnostics/final-traces/`:

| Fixture | F1 | CR | Extra | Missing | Trace file |
|---|---|---|---|---|---|
| chord-progression | 0.884 | 100% | 0 | 5 | `chord-progression/acoustic-trace-report.json` |
| melody-over-chords | 0.700 | 50% | 16 | 20 | `melody-over-chords/acoustic-trace-report.json` |
| repeated-chord-attacks | 0.984 | 100% | 0 | 3 | `repeated-chord-attacks/acoustic-trace-report.json` |

All traces have `trace_bit_identical: true` — stage-trace instrumentation does not alter MIDI output.

**V10 configuration in final traces:**
- `V10_MIN_PITCH = 84` (C6 and above only)
- `V10_HARMONIC_THRESHOLD = 1.0` (exact octave doublings only)
- V10 clf loaded from `app/assets/accompaniment-verifier-v10.pt`
