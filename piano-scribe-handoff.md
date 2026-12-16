# Piano Scribe — Progress Handoff (Updated)

## Repository

- **Improvement branch:** `improvement/phase1`
- **Starting commit:** `93cd83b` (origin/main at session start)
- **Current commit:** `cf436cc` (phase 3 scoring comparison)

## Current Release Model Chain (unchanged)

```
Full-mix / balanced:
  Demucs htdemucs
  → vocals: VocalMelody v1 (vocal_refinement.py NOT deployed)
  → bass: Basic Pitch → 11-stage verifier chain → ChordRelease V38 → LeftHandPresence V43
  → other: Basic Pitch → AccompanimentVerifier v9 (8-layer stack V2–V8+boundary)
  → pitch-range filter [36–96]
  → clean_notes → preserve_bass_releases → reduce_accompaniment (voice limit 2)
  → preserve_melody_releases → balance_piano_arrangement → MIDI → MusicXML

Piano:
  ByteDance CRNN onset threshold 0.3 → clean_notes → MIDI → MusicXML
```

## Deployment Status

**DEPLOYED**: Both containers rebuilt and running (`docker compose up -d`).
Backend health: OK. All model dependencies: healthy.
Container confirms: bass cleanup fixes and scoring infrastructure are live.

---

## Completed Changes

### Sub-Task 1 — Acoustic pipeline stage trace tool (commit 0e3a47c)
- Added `_trace=None` hooks to `clean_notes` and `reduce_accompaniment`.
- Added `_stage_trace=None` to `transcribe()` capturing 17 stages per run.
- Extended `scripts/diagnose_transcription_pipeline.py` with `--mode acoustic`.
- Verified trace does NOT alter MIDI output (bit-identical).
- 20-second synthetic mixed fixture created (`training/fixtures/`).
- **8 new tests**; 420 total at time of commit.

### Sub-Task 3 — Bass cleanup deletion fixes (commit 3a7a670)
- Three confirmed bass deletion errors fixed without retraining:
  1. Fast 32nd notes (< 90ms, consecutive) now retained via `fast_beats` detection.
  2. Staccato notes (< 90ms, gap ≥ 100ms) retained via gap-based staccato detection.
  3. Quiet bass notes (velocity 20–31, duration ≥ 60ms) retained.
  4. Staccato releases: bass notes shorter than grid minimum now preserve duration.
- All 10 diagnostic fixtures now pass (was 6/10 before).
- Guard cases verified: 20ms glitches, velocity-10, 10ms-gap clusters still deleted.
- **9 new tests**; 429 total at time of commit.

### Phase 1a — Fix evaluate_detector_routing.py (commit a598f77)
- Bug: same-work excerpts were combined on overlapping timelines, creating
  artificial polyphony and exaggerating arrangement losses.
- Corrected survival rate: **74.0%** with melody (was falsely reported as 20.6%).
- Removed unsupported estimated-post-arrangement metrics.
- Replaced global-max melody selection with per-window median approach.

### Phase 1b — Repair acoustic diagnostic tool (commit a598f77)
- Fixed missing `Settings` argument to `normalize_audio()`.
- Replaced flat cross-role stage accumulation with per-role stage chains.
- Each stage now stores independent deep-copied Note snapshots.
- Per-role reference matching (role-specific or combined reference).
- Added onset error distribution and duration error measurements.

### Phase 2 — Acoustic baseline established (commit aa7ecf4)
Backend rebuilt and acoustic trace run on synthetic fixture (full_mix mode):
```
Final aggregate (83 reference notes, full_mix mode):
  F1=0.778  matched=56  missing=27  extra=5
  Chord recovery: 57.9%
  Left-staff F1: 0.806   Right-staff F1: 0.750
  Onset error: 0ms (synthetic perfect timing)
  Trace bit-identical: true ✓

Per-role (reference = all 83 notes):
  Vocals: 0/13 detected (expected — VocalMelody not trained for sine waves)
  Bass:   26/40 matched after clean, 0 extra
  Other:  22/30 reference chord notes matched, 13 extra detections at final MIDI
```

### Phase 3 — Accompaniment scoring alternatives (commit cf436cc)
Four scoring modes implemented (A/B/C/E). Default `duration_x_velocity` unchanged.
**Finding:** All four modes produce identical results on all adversarial cases.

The scoring weight function cannot distinguish a loud false detection from a
genuine note when velocity is the dominant differentiating feature. Changing
the scoring mode alone does not reduce incorrect notes.

**Decision: retain production default (`duration_x_velocity`).**

---

## Measurements

| Metric | Before (93cd83b) | After (cf436cc) | Change |
|---|---|---|---|
| Fast 32nd bass notes (16-note fixture) | 0/16 matched | 16/16 matched | +16 ✅ |
| Staccato bass (70ms, 250ms spacing) | 0/8 | 8/8 | +8 ✅ |
| Quiet bass (vel 28) | 0/8 | 8/8 | +8 ✅ |
| Staccato release duration | forced to 125ms | preserved at ~62ms | ✅ |
| Backend test count | ~412 (baseline) | 439 | +27 new tests |
| Diagnostic symbolic fixtures | 6/10 | 10/10 | +4 ✅ |
| Voice-limit survival (corrected) | — | 74% with melody | — |
| Synthetic full_mix F1 | — | 0.778 baseline | — |
| Scoring comparison verdict | — | No mode change needed | — |

## Cloud Spending

$0 — all work local CPU.

## Known Limitations (documented findings)

1. **Loud false detections**: All scoring modes retain a false detection if its
   velocity exceeds genuine chord tone velocity. Fixing this requires harmonic
   evidence or detector confidence scores not available from Basic Pitch notes.

2. **Vocals on synthetic fixture**: VocalMelody V1 produces 0 detections on
   the sine-wave synthetic fixture (expected — it's trained on real vocals).
   Full-song vocal accuracy is not measured here.

3. **Separated-stem performance**: The detector routing analysis (74% survival
   rate) is based on solo-piano data only. Separated-stem + mixed-instrument
   performance remains unmeasured.

4. **vocal_refinement.py not deployed**: The pYIN-based vocal refinement module
   exists but is never called in production. Deploying it and re-evaluating
   VocalMelody V2 remains a future step.

## Remaining Work

### Next Priority A — Apply vocal refinement to production pipeline
Deploy `vocal_refinement.py` to the `full_mix` transcription path in
`piano_transcription.py`. Measure V1+refinement baseline on the held-out
48 clips before considering V2 re-evaluation.

### Next Priority B — Separated-stem detector comparison
Acquire or generate separated-stem test audio to measure whether the piano
CRNN's upstream advantage (+0.12 F1) survives Demucs separation and false
detection from non-piano content. This requires Demucs output from at least
one licensed mixed-instrument recording.

### Next Priority C — Harmonic evidence for accompaniment filtering
The only way to reliably reject loud false chord tones is to compare detected
pitches against an independent harmonic estimate (e.g. chromagram of the
separated audio). This would require a new module and is a larger change.

## Exact Next Action

1. Deploy vocal refinement to production:
   - Add `refine_vocals(parts)` call after `preserve_melody_releases()` in
     `piano_transcription.py` for `full_mix` mode.
   - Run acoustic trace to confirm V1+refinement baseline.
   - Only then consider VocalMelody V2 re-evaluation.

2. User can test the current deployment at http://localhost:5173
   - Upload an audio file and select "Full mix" or "Piano" mode
   - Bass staccato, fast bass, and quiet bass improvements are live
