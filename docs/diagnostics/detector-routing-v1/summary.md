# Detector Routing Analysis — Solo-Piano Development Set

## Upstream Detector Comparison (before arrangement)

| Metric | Basic Pitch + V9 | Piano CRNN | Delta |
|---|---|---|---|
| Note F1 | 0.6307 | 0.7509 | +0.1202 |
| Complete-chord recall | 0.4523 | 0.6741 | +0.2218 |
| False positives | 1055 | 775 | -280 |
| True positives | 1718 | 2074 | +356 |

## Voice-Limit Survival (after reduce_accompaniment)

| Configuration | Candidates | Survived | Survival Rate |
|---|---|---|---|
| 2 voices (with melody, full-mix mode) | 2714 | 560 | 20.6% |
| 3 voices (without melody) | 2730 | 861 | 31.5% |

**The 2-voice limit drops 79% of accompaniment notes even with correct input. The 3-voice limit drops 68%. This structural loss applies equally to both detectors — improving detection alone cannot recover notes discarded by the voice limit. However, correct detections are more likely to survive scheduling than false detections (which also compete for slots).**

## Staff Split (reference notes)

| Staff | Notes | Pct |
|---|---|---|
| Left (pitch < 60) | 1282 | 47.0% |
| Right (pitch ≥ 60) | 1448 | 53.0% |

## Decision

**Evidence strength on solo-piano data:** strong

CRNN improves F1, chord recovery, and false positives simultaneously on solo-piano development data.

The 2-voice limit discards 79% of accompaniment candidates. Even a substantially better detector would lose most of its advantage at arrangement time. Fixing the arrangement scoring objective may be higher impact than improving upstream detection.

**Recommendation:** Investigate arrangement scoring before detector routing

**Next step:** Run acoustic trace tool on a licensed mixed-song fixture to measure per-stage note survival through separation, detection, and arrangement. Compare arrangement scoring (duration × velocity) against a confidence-weighted alternative on the same fixture.

## Scope Limitations

- Separated-stem performance (requires Demucs + detector on actual songs)
- Mixed-instrument accompaniment accuracy
- False detection rate on non-piano content in separated stems
- Production pipeline end-to-end accuracy

This analysis is limited to 15 development excerpts from 5 solo-piano works (Bach, 
Beethoven, Schubert). It does not measure separated-stem or mixed-song performance,
which is the actual production use case for the other-stem path.
