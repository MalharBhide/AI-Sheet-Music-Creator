# Piano Scribe — Progress Handoff

## Repository

- **Improvement branch:** `improvement/phase1`
- **Starting commit:** `93cd83b` (origin/main at session start)
- **Current commit:** see `git log --oneline -1` (committed below)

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

## Completed Changes

### Preliminary — Rhythm fix verified in checkout
- Commit `2e8aa3d` confirmed as ancestor of `93cd83b`.
- Docker not running at start; launched successfully.
- **Baseline test count:** 412 passed, 15 skipped, 6 deselected (non-integration).
- Note: Docker containers not rebuilt yet; running website may not include rhythm fix.
  Next deploy action: `docker compose up -d --build`.

### Sub-Task 1 — Acoustic pipeline trace tool (COMPLETE)
- Added `_trace=None` keyword hooks to `audio_analysis.py` `clean_notes` and
  `reduce_accompaniment` — zero behavior change when `None`.
- Added `_stage_trace=None` to `piano_transcription.py` `transcribe()` — captures
  note snapshots at: `raw_detector_{role}`, `after_clean_{role}`,
  `after_arrange_melody_register_vocals`, `after_preserve_bass_releases_{role}`,
  `after_reduce_accompaniment_other`, `after_preserve_melody_releases_{role}`,
  `final_midi_{role}`.
- Extended `scripts/diagnose_transcription_pipeline.py` with `--mode acoustic`:
  - Accepts `--audio`, `--reference`, `--transcription-mode`, `--detail`, `--tempo-bpm`,
    `--checkpoint`.
  - Runs `transcribe()` with and without `_stage_trace` and **asserts bit-identical MIDI**.
  - Reports per-stage F1 vs reference, chord recovery, left/right staff accuracy.
  - Writes `acoustic-trace-report.json` to `--output` directory.
- Created synthetic 20-second mixed fixture:
  `training/fixtures/synthetic-mix.wav` + `synthetic-mix-reference.json` (83 notes:
  13 melody, 30 chord, 40 bass).
- Added 8 new tests in `backend/tests/test_pipeline_trace.py`:
  - Hook receives result and is not called when `None`.
  - Traced output = untraced output for both `clean_notes` and `reduce_accompaniment`.
  - `_stage_trace` parameter accepted by `transcribe()`.
  - Acoustic helper functions importable and return correct metrics.
- **Test count after:** 420 passed, 15 skipped, 6 deselected (+8 new tests, 0 regressions).

## Measurements Collected

None yet from acoustic trace (requires real model run). The symbolic diagnostic
fixtures (baseline) are available at:
- `docs/diagnostics/pipeline-audit-v1/report.json` (archived V70 symbolic fixtures)
- `docs/diagnostics/ternary-rhythm-v1/updated-report.json` (rhythm fixture results)

## Cloud Spending

$0 — all work local CPU.

## Completed Changes (continued)

### Sub-Task 3 — Bass cleanup deletion fixes (COMPLETE, commit TBD)
- **What changed:** `clean_notes` for `role='bass', detail='balanced'` now uses a
  two-pass approach. First, all notes >= 25ms and velocity >= 12 are collected.
  `fast_beats` is run on these to detect genuine 32nd-note runs. Then:
  - Short notes (< 90ms): retained if in a confirmed fast-beat run spanning ≥ 2 beats,
    OR if the inter-note rest gap (not IOI) to all same-pitch neighbors is >= 100ms
    (indicating intentional staccato), OR if the note is isolated.
  - Quiet notes (velocity 20–31): retained if duration >= 60ms.
  - Staccato release: for notes shorter than the minimum grid duration (125ms at 120 BPM),
    end is rounded to nearest tick rather than snapped to the minimum floor.
  - All other roles and detail='detailed' unchanged.
- **Measured outcomes (10/10 diagnostic fixtures now pass):**
  - `fast_bass_32nds`: 16/16 matched (was 0/16 — all deleted)
  - `staccato_bass`: 8/8 matched (was 0/8 — all deleted)
  - `soft_bass` (vel 28): 8/8 matched (was 0/8 — all deleted)
  - `short_bass_releases` (95ms): 8/8 matched with correct short durations
  - All 6 regression fixtures unchanged (straight, triplets, swing, chord holds)
- **9 new tests** in `test_audio_analysis.py`; all pass. 429 total, 0 regressions.
- **Guard cases verified:** genuine glitch fragments (20ms, gap 10ms, velocity 10)
  still deleted.

## Remaining Work

### Sub-Task 2 — Detector routing analysis (COMPLETE, commit 01e5531)
- **What changed:** `scripts/evaluate_detector_routing.py` uses existing detector
  comparison report + embedded reference notes to measure voice-limit survival.
- **Key finding:** The 2-voice arrangement limit drops 79% of reference accompaniment
  notes before the detector choice even matters. Fixing `reduce_accompaniment` scoring
  is higher-impact than changing the upstream detector.
- **Piano CRNN advantage confirmed:** +0.12 F1, +0.22 chord recovery, -280 false positives
  vs Basic Pitch + V9 on solo-piano development data. But this advantage exists only
  upstream; most of it is lost in the voice-limit scheduler.
- **Scope limitation documented:** solo-piano only; separated-stem performance not measured.
- **8 new tests** in `test_evaluate_detector_routing.py`; 429 total backend tests pass.
- **Decision:** Investigate arrangement scoring (duration × velocity) before routing change.

## Pending Deployment
- `docker compose up -d --build` needed to deploy all three completed sub-tasks to website
- Confirm running container SHA matches current source after rebuild

## Remaining Work

### Next Priority — Arrangement scoring investigation
The evidence from Sub-Task 2 reveals that `reduce_accompaniment` with the duration × velocity
scheduling drops 79% of reference notes. The recommended next investigation:

1. **Replace duration × velocity with note-velocity-only scoring** in `reduce_accompaniment`
   as a controlled experiment. This would give sustained quiet chord tones equal standing with
   loud fragments. Measure using the diagnostic fixtures and the synthetic mixed fixture.

2. **Run the acoustic trace tool** (`scripts/diagnose_transcription_pipeline.py --mode acoustic`)
   on the existing piano-study fixture with the piano CRNN to get a live baseline.

3. **Acquire separated-stem test data** to measure whether the CRNN's upstream advantage
   survives separation artifacts before any detector routing change.

## Exact Next Action

Deploy the three committed milestones to the running website containers:
```sh
docker compose up -d --build
```
Then present the findings to the user and propose the arrangement scoring investigation
as the next bounded sub-task.
