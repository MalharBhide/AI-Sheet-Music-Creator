# Piano Scribe — Revised Improvement Plan

## Repository State

- **Starting commit:** `93cd83b` (current HEAD, matches origin/main — no sync needed)
- **Branch to create:** `improvement/phase1` from `93cd83b`
- **Total commits in history:** 145
- **Local `.training` directory:** not present — dataset audio and training caches are absent
- **Test count at baseline:** 432 passed (from `docs/repeated-ternary-rhythm.md`)
- **Local training storage:** approximately 18.4 GB used (committed assets only)

---

## Verified Production Model Chain

### Full-mix / balanced path (`full_mix`, `balanced` detail)

```
Audio → Demucs htdemucs four-stem separation
  ├── vocals → VocalMelody v1 (Vocadito temporal decoder)
  │             ↓  vocal_refinement.py IS NOT CALLED in production
  ├── bass   → Basic Pitch → BassVerifier → BassArticulation → BassResidual
  │             → BassTexture → BassHarmonic → BassTemporal
  │             → BassTemporalRefinement → BassAttackDeclutter
  │             → BassEmbeddingDeclutter → LeftHandPresence (V43)
  │             + ChordRelease (V38, corrects releases before V43 mask)
  └── other  → Basic Pitch → AccompanimentVerifier v9
                (V2 neural + V3 context [2 trees] + V4 residual
                 + V5 left-hand + V6 refinement + V7 consensus
                 [relations+guardian] + V8 broad-pitch
                 + repeat-boundary merger)
                → pitch-range filter [36–96]
         ↓
clean_notes (per role) → preserve_bass_releases → reduce_accompaniment
→ preserve_melody_releases → balance_piano_arrangement → MIDI write
→ midi_to_musicxml → score_render → export_score_playback
```

### Piano path (`piano`)
```
Audio → _PianoEngine (ByteDance CRNN, onset threshold 0.3 balanced)
→ clean_notes (role='piano') → MIDI write → midi_to_musicxml
```

---

## Verified Previous Findings

| Claim | Verified? | Evidence |
|---|---|---|
| Recent V66–V70 bass filter cannot improve timing, only deletes | **Verified** | `docs/pipeline-diagnostic-2026-10-19.md` §1 |
| V43 (LeftHandPresence) only covers bass stem, MIDI 21–59, balanced mode | **Verified** | `piano_transcription.py` lines 196–270, `left_presence.py` eligible condition |
| Left staff assigned by pitch < 60, not by source role | **Verified** | `midi_to_score.py` stave split |
| Wrong `other` notes below MIDI 60 appear in left hand, untouched by recent training | **Verified** | Pipeline code confirms `other` path only has AccompanimentVerifier V9 |
| Duration × velocity scheduler retains loud wrong tone over quiet correct chord tone | **Verified with measurement** | `docs/pipeline-diagnostic-2026-10-19.md` §3, controlled adversarial fixture |
| Fast bass notes (< 90 ms) deleted by minimum duration filter | **Verified with measurement** | `docs/pipeline-diagnostic-2026-10-19.md` §2, all 16 deleted |
| Staccato bass notes (70 ms) deleted even with 250 ms attack spacing | **Verified** | Same document |
| Quiet bass notes (velocity 28) deleted by velocity floor 32 | **Verified** | Same document |
| Cleanup/notation does NOT corrupt correct chord holds and straight/triplet rhythms | **Verified** | §2 and §4 show holds and clean rhythms survive |
| `vocal_refinement.py` is NOT deployed in production | **Verified** | Grep search: `refine_vocals` appears only in training scripts and tests, never in `piano_transcription.py` |
| Dedicated piano detector F1 0.751 vs accompaniment verifier F1 0.631 (common register) | **Verified with numbers** | `docs/diagnostics/chord-notes-v1/piano-detector-comparison.json` |
| Dedicated piano detector complete-chord recall 67.4% vs verifier 45.2% | **Verified** | Same document |
| ChordNoteVerifier (V1 candidate) failed development gate at all 7 thresholds | **Verified** | `docs/chord-note-training.md` gate failures, archived |
| Swing and incomplete-triplet timing was fixed in latest commit | **Verified** | `docs/repeated-ternary-rhythm.md`, commit `2e8aa3d` |
| Stage trace tool `diagnose_transcription_pipeline.py` exists and covers symbolic fixtures | **Verified** | File read; covers 10 fixture cases + arrangement probe |
| Stage trace does NOT trace live acoustic pipeline — only symbolic cleanup and archived V70 diagnostics | **Verified** | File read; no audio inference, no separation |
| Existing benchmark does NOT measure separate-stem accuracy, full-song arrangement, or vocal melody accuracy | **Verified** | `docs/pipeline-diagnostic-2026-10-19.md` §5 |

---

## Three Most Consequential Current Problems (Revised)

### Problem 1 — The accompaniment detector (Basic Pitch) is too weak for chord recovery

**Root cause:** The full-mix `other` stem uses Basic Pitch, whose note F1 on solo-piano-register material is 0.625 and complete-chord recovery is only 45.2%. The dedicated piano CRNN achieves 0.751 F1 and 67.4% chord recovery on the same material — **26% more complete chords, 356 more correct note attacks, 280 fewer false detections**. After this measurement:
- All subsequent verifier layers (V2–V9) are running deletion-only filters on a weak starting set.
- 44% of complete reference chord groups are missing from Basic Pitch's raw output entirely — these cannot be recovered by any downstream filter.
- The chord-note training experiment (latest commit) independently confirms this and explicitly recommends evaluating "stronger upstream polyphonic detection."

**What is not established:** Whether the piano CRNN handles separation artifacts, non-piano accompaniment, and partial stems. It was tested on solo-piano audio only.

**Impact class:** Missing chord tones, unrecognizable melody accompaniment, poor left-hand content.

---

### Problem 2 — The arrangement scheduler selects by duration × velocity and can keep a loud wrong tone over a quieter correct one

**Root cause:** `reduce_accompaniment` uses a weighted interval scheduling algorithm where score = `(end - start) × velocity`. A loud false detection that happens to be long can outrank multiple genuine sustained chord tones. This is confirmed by the controlled adversarial fixture in `docs/pipeline-diagnostic-2026-10-19.md`: two correct backing tones (velocity 80 and 70) are discarded in favor of a false tone (velocity 110) under the voice limit of 2.

Additionally, `clean_notes` with `role='other'` already limits each simultaneous group to 3 voices before `reduce_accompaniment` sees them. With a melody present, `reduce_accompaniment` then further reduces to 2. A four-note chord therefore loses at least 2 of its tones structurally, before any arrangement-quality consideration.

**Impact class:** Extra chord tones, missing chord tones, incorrect left-hand accompaniment.

---

### Problem 3 — Four known deletion errors in bass cleanup have not been fixed

**Root cause:** The pipeline diagnostic confirmed four categories of correct bass notes deleted by the production cleanup:
1. Notes shorter than 90 ms (the `minimum` threshold for bass in balanced mode)
2. Notes with velocity < 32 (the `velocity_floor` for bass)
3. Notes with 95 ms release extended to 125 ms minimum grid duration (incorrect staccato expansion)
4. The velocity floor removes a musically important quiet-bass dynamic technique

The documentation is explicit: "Removing the cutoff without acoustic evidence could also retain false detections." But the existing evidence now shows the threshold is binary (all 16 fast-bass notes deleted, all 8 quiet-bass notes deleted), which suggests the cutoffs are too aggressive relative to legitimate musical content.

**Impact class:** Missing bass attacks, wrong bass durations, lost staccato, lost quiet notes.

---

## Production Deployment Status

The most recent commit (`93cd83b`) contains the swing/triplet rhythm fix (`2e8aa3d`) and the chord-note training result. The rhythm fix is coded but the document says "source change is ready for review and a subsequent backend rebuild." The website containers have not been confirmed updated. This should be verified before treating `2e8aa3d` as deployed.

---

## Proposed Plan — Three Sequential Sub-Tasks

### Sub-Task 1 — Extend the acoustic pipeline trace to live sources
**Type:** Functional / maintainability  
**Status:** `[ ] pending`

The existing `scripts/diagnose_transcription_pipeline.py` covers symbolic fixtures and archived V70 validation diagnostics only. It explicitly does not load audio, run models, or trace separation. The pipeline diagnostic document lists "add opt-in stage traces to an offline benchmark runner" as the next required step.

#### Intent
Extend the existing diagnostic runner to optionally trace a known-reference audio excerpt through the **complete production pipeline** (Demucs → per-role detector → verifier chain → cleanup → arrangement → MIDI → MusicXML → playback export), recording note identities, counts, and what changed at each stage. This is the evidence infrastructure required for all subsequent decisions.

#### Expected Outcomes
- A new `--mode acoustic --audio <path> --reference <path>` mode added to `scripts/diagnose_transcription_pipeline.py` that:
  - Accepts a mono 22050 Hz WAV and a reference note list JSON.
  - Calls `transcribe()` with injected trace callbacks using `_trace=None` keyword hooks in `piano_transcription.py` and `audio_analysis.py` (no behavior change in normal operation).
  - Records at each stage: note count, role, pitch/onset/offset/velocity, operation name, and notes added/removed vs. previous stage.
  - Computes pitch+onset F1 (50 ms, 50 cent tolerance) at stages: raw detector, after verifier, after `clean_notes`, after `reduce_accompaniment`, after final MIDI write.
  - Writes one JSON per stage to the output directory.
  - Reports per-role and both-staff accuracy separately.
- Two controlled fixtures:
  - **Solo-piano fixture:** The 20-note soundfont piano study already in `backend/app/assets/piano-study.wav` (used in `docs/quality-benchmark.json`), with its known reference.
  - **Synthetic full-mix fixture:** A 20-second synthetic file (sine-wave chord progression + bass impulses, generated with `numpy`/`soundfile`) with a known reference note list, committed under `training/fixtures/`.
- The trace flag is off by default; enabling it adds no output to production runs.
- Tracing does not alter any note event (verified by asserting that final MIDI note lists are bit-identical with and without tracing enabled).
- A pytest test (`backend/tests/test_pipeline_trace.py`) confirms: (a) all stage files written, (b) no notes invented post-detection, (c) trace-on = trace-off for final MIDI.
- A second fixture pair (full-mix mode) measures both hands and all source roles independently as specified.

#### Measurement Targets
Produce the first baseline numbers for:
- Stage 3 (raw Basic Pitch `other`) vs stage 7 (after AccompanimentVerifier V9): how many notes survive?
- Stage 7 vs stage 9 (after `reduce_accompaniment`): how many correct chord tones are discarded by the voice limit?
- Right-staff vs left-staff note accuracy separately.
- Repeated-note spacing accuracy using the existing `compare()` function.

#### Relevant Context
- `scripts/diagnose_transcription_pipeline.py` — extend, do not replace
- `backend/app/services/piano_transcription.py` `transcribe()` — add `_trace=None` hooks
- `backend/app/services/audio_analysis.py` — add `_trace=None` hooks to `clean_notes`, `reduce_accompaniment`
- `docs/pipeline-diagnostic-2026-10-19.md` — section "Concrete next work, in order" #2
- `docs/diagnostics/pipeline-audit-v1/report.json` — existing symbolic fixture results

---

### Sub-Task 2 — Evaluate the piano CRNN as the accompaniment detector for the `other` stem
**Type:** Musical investigation + candidate detector evaluation  
**Status:** `[ ] pending`

The chord-note training experiment (commit `93cd83b`) established a 26% chord-recovery advantage for the dedicated piano CRNN over Basic Pitch + AccompanimentVerifier V9 on solo piano development material. It explicitly concludes that "the next justified architecture experiment is better upstream polyphonic detection." This sub-task evaluates that hypothesis by routing the `other` stem through the existing piano CRNN under controlled conditions and measuring the net effect including:

- Missed non-piano accompaniment (the solo-piano benchmark cannot measure this)
- Separation artifact handling
- Repeated-note accuracy
- False detection changes in both directions
- Complete-chord recovery vs. the current Basic Pitch path

No production routing changes in this sub-task. The piano CRNN is called offline on the same development excerpts that were used for the chord-note training comparison, plus any available separated `other` stems.

#### Intent
Determine, with measured evidence, whether routing the separated `other` stem through the piano CRNN produces a net improvement or net degradation on the target musical quality criteria. This is a prerequisite for any routing change.

#### Expected Outcomes
- A new offline evaluation script `scripts/evaluate_detector_routing.py` that:
  - Loads the existing 15 MusicNet development excerpts (used in `docs/diagnostics/chord-notes-v1/`).
  - Runs Basic Pitch (current path) and the piano CRNN on the same audio.
  - Runs AccompanimentVerifier V9 on Basic Pitch output (current full pipeline).
  - Runs `clean_notes` and `reduce_accompaniment` on both detector outputs.
  - Measures note F1, complete-chord recall, false detections, and repeated-note spacing for each path.
  - If separated `other` stems are available locally (from Demucs on any licensed track), runs both detectors on those stems and reports the difference.
- Results in `docs/diagnostics/detector-routing-v1/report.json`.
- A short decision document `docs/detector-routing-v1.md` answering:
  1. Does the piano CRNN on solo-piano audio produce better end-to-end results (after arrangement) than the current Basic Pitch + V9 path?
  2. Does any measured advantage survive the arrangement voice limit (2 voices)?
  3. What evidence exists or is needed for separated accompaniment stems (non-piano content)?
  4. Next action: proceed to routing experiment, acquire separated-stem test data, or investigate arrangement instead.
- Compare at least these four configurations:
  - A: Basic Pitch raw (no verifier)
  - B: Basic Pitch + AccompanimentVerifier V9 (current production)
  - C: Piano CRNN raw (balanced threshold 0.3)
  - D: Piano CRNN + pitch-range filter [36–96]
  - Plus: B and D after `reduce_accompaniment`

#### Measurement Requirements
- Note precision, recall, F1 (50 ms onset tolerance)
- Complete-chord recovery (40 ms group window)
- Extra chord tones (unmatched detections)
- Missing chord tones (unmatched reference notes)
- Repeated-note spacing error
- Notes matched vs. lost by `reduce_accompaniment` (voice limit effect)
- Both hands independently

#### Relevant Context
- `docs/diagnostics/chord-notes-v1/piano-detector-comparison.json` — baseline numbers
- `docs/chord-note-training.md` — experiment conclusions and architecture
- `training/compare_piano_chords.py` — existing comparison infrastructure to extend
- `backend/app/services/piano_transcription.py` `_PianoEngine` — existing piano CRNN wrapper
- `docs/pipeline-diagnostic-2026-10-19.md` §3 — arrangement adversarial probe
- Limitation to document: 15 MusicNet solo-piano excerpts are not separated accompaniment stems

---

### Sub-Task 3 — Fix three verified bass cleanup errors
**Type:** Functional / musical quality  
**Status:** `[ ] pending`

Three specific bass cleanup errors are confirmed by the pipeline diagnostic with exact measurements:
1. Notes shorter than 90 ms are deleted (all 16 fast-bass 32nd notes gone)
2. Notes with velocity < 32 are deleted (all 8 quiet-bass notes gone)  
3. 95 ms staccato notes are extended to 125 ms minimum grid duration (all 8 affected)

The diagnostic is explicit that blindly disabling the cutoffs could retain false detections, but it also shows that the current thresholds delete *all* of a specific legitimate musical pattern. The correct fix is to make these thresholds less aggressive based on acoustic evidence already available in the pipeline — specifically, the attack spacing (which the diagnostic shows can be 250 ms even when the note itself is 70 ms) and the existing velocity-as-proxy design.

This sub-task does not retrain any model. It modifies the existing threshold logic in `audio_analysis.py` `clean_notes` for the bass role, with explicit regression controls ensuring the existing 432 tests continue to pass and the specific deletion cases become non-deletions.

#### Intent
Recover demonstrably lost correct bass notes by adjusting the minimum-duration and velocity-floor thresholds for the bass role, with acoustic-attack-spacing context to distinguish legitimate staccato from glitch fragments.

#### Expected Outcomes
- Modified `clean_notes` in `audio_analysis.py`:
  - For `role='bass'`, reduce the minimum duration to 50 ms (from 90 ms) when the inter-onset interval to the next note of the same pitch is ≥ 150 ms (distinguishes staccato from glitch repetitions).
  - For `role='bass'`, reduce the velocity floor to 20 (from 32) when the note is longer than 60 ms (retains quiet sustained bass, still removes very quiet glitch fragments).
  - Staccato release extension: when a bass note's quantized duration exceeds its detected duration by more than 60 ms, cap the extension at the detected duration + 30 ms instead of the full grid minimum.
- New tests in `backend/tests/test_audio_analysis.py` covering:
  - Fast repeated bass notes (32nd notes) are retained
  - Staccato bass notes (70 ms, 250 ms spacing) are retained
  - Quiet bass notes (velocity 28, sustained) are retained
  - Genuine 30 ms glitch fragment is still deleted
  - Genuine very-quiet (velocity 10) glitch is still deleted
  - Existing tests all continue to pass
- The pipeline diagnostic run on updated code shows the three deletion cases now produce the expected retained notes.
- 432+ tests pass. No existing test expected result changes except the three newly passing deletion tests.

#### Relevant Context
- `backend/app/services/audio_analysis.py` `clean_notes` — `minimum` and `velocity_floor` variables for bass
- `docs/pipeline-diagnostic-2026-10-19.md` §2 — exact measurements confirming deletions
- `scripts/diagnose_transcription_pipeline.py` — run before and after to confirm change
- Existing test: `test_bass_does_not_keep_vocal_or_upper_harmonics` must still pass

---

## What This Plan Excludes (With Reasons)

| Item | Why excluded |
|---|---|
| Sub-Task 3 from previous plan (vocal V2 re-evaluation) | `vocal_refinement.py` is confirmed NOT deployed in production. Must first deploy it, then measure V1+refinement baseline, then compare V2+refinement. The previously consumed 48 clips cannot be used for a promotion decision — independent evaluation needed. This becomes a later sub-task only after refinement deployment is confirmed. |
| Switching `other` stem to piano CRNN in production | Sub-Task 2 must first produce evidence on separated stems. The comparison so far is solo-piano-only. |
| Increasing the accompaniment voice limit | The diagnostic shows the problem is not voice count — it is that wrong notes score higher than correct ones. Raising the limit without fixing the scoring objective would add more wrong notes, not more correct ones. |
| New bass model training | Sub-Task 3 uses threshold changes only. If Sub-Task 3 regression tests show threshold changes increase false detections, then targeted training becomes the next step. |
| Any GPU training | No training is justified until Sub-Task 2 establishes which detector target reduces the highest-impact error class. The `.training` directory is absent; dataset availability must be verified before committing to a training workload. |
| Aria-AMT evaluation | Requires unverified VRAM budget; unconfirmed CPU throughput; dataset license (CC BY-NC-SA 4.0) needs assessment for the project's commercial use. Deferred. |

---

## Dataset Status

- **Local `.training` directory:** not present
- **Assets present in `backend/app/assets/`:** all deployed model files (`.npz`, `.pt`) confirmed present
- **MusicNet excerpts required for Sub-Task 2:** these are referenced in `training/results/` metadata but not present locally (paths point to `/training/`). To run Sub-Task 2 offline, the 15 MusicNet development WAVs (~60 MB at 48 kbps MP3) must be re-downloaded from the MusicNet dataset (CC BY 4.0, download size ~7 GB full; only the 15 specific piano excerpts needed).
- **Training target for future GPU work:** if Sub-Task 2 justifies a routing change, the existing `training/train_chord_notes.py` infrastructure can be reused. The 63 training + 15 development MusicNet excerpts are the minimum needed. No new data acquisition is required for the detector comparison.

---

## Compute and Cost Estimate

| Sub-Task | Compute | Cost |
|---|---|---|
| Sub-Task 1 (trace tool) | Local CPU; no model inference for synthetic fixture; model inference for piano-study fixture | $0 |
| Sub-Task 2 (detector comparison) | Local CPU; piano CRNN inference on 15 × 20s = 5 minutes of audio | $0 (local only); Modal GPU session only if inference is too slow locally (< $2 expected) |
| Sub-Task 3 (bass threshold fix) | Local CPU; no model inference | $0 |

No cloud GPU spending is required or authorized until a justified training target is identified.

---

## Measurable Success Criteria

A candidate change is acceptable only when ALL of the following hold:

1. **Chord recovery:** Complete-chord recall on the 15 MusicNet development excerpts does not decrease.
2. **Note preservation:** No previously matched note (pitch + onset) becomes unmatched.
3. **False note reduction:** Unmatched detections decrease or stay the same.
4. **Timing accuracy:** Repeated-note spacing error does not increase by more than 5 ms on the diagnostic fixtures.
5. **Bass deletions:** The three confirmed deletion categories (fast, quiet, staccato) are recovered.
6. **Regression:** All existing 432 tests pass with no expected-result changes except for explicitly targeted new test cases.
7. **Pipeline trace:** Note counts at every stage are as expected (no notes invented, no stage that removes > 60% of correct notes without explicit documentation).
8. **Website functionality:** Upload, score editing, synchronized playback, click-to-seek, and PDF/MIDI/MusicXML export continue to work.

**NOT success criteria:**
- Higher aggregate F1 alone (can be achieved by deleting hard cases)
- Lower training loss
- More test cases passing
- A larger or smaller score

---

## Handoff Document

After each sub-task commit, update `piano-scribe-handoff.md` with:
- Starting commit `93cd83b` and current commit
- Current release model chain (unchanged until a sub-task explicitly deploys a change)
- Completed changes with test counts
- Measurements collected
- Cloud spending (currently $0)
- Remaining work
- Exact next action
