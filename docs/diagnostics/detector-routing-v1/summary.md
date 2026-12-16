# Detector Routing Analysis — Solo-Piano Development Set (v2)

**Methodology:** Each excerpt evaluated independently; counts aggregated.
Prior v1 incorrectly combined same-work excerpts, overstating polyphony and arrangement loss.

## Upstream Detector Comparison (before arrangement)

| Metric | Basic Pitch + V9 | Piano CRNN | Delta |
|---|---|---|---|
| Note F1 | 0.6307 | 0.7509 | +0.1202 |
| Complete-chord recall | 0.4523 | 0.6741 | +0.2218 |
| False positives | 1055 | 775 | -280 |
| True positives | 1718 | 2074 | +356 |

## Voice-Limit Survival (per-excerpt independent evaluation, 15 excerpts)

| Configuration | Candidates | Survived | Survival Rate |
|---|---|---|---|
| 2 voices (with melody, full-mix mode) | 2364 | 1749 | 74.0% |
| 3 voices (without melody) | 2730 | 2448 | 89.7% |

**Voice-limit survival is 74.0% with melody; detector improvements would meaningfully carry through to the arrangement.**

## Per-Work Survival Rates

| Work | Excerpts | With-melody | Without-melody |
|---|---|---|---|
| WTK I, No. 17: Prelude and Fugue in A-flat major | 3 | 77.1% | 92.6% |
| WTK I, No. 19: Prelude and Fugue in A major | 3 | 77.0% | 100.0% |
| Piano Sonata No 18 in E-flat major | 3 | 46.5% | 71.7% |
| Piano Sonata No 21 in C major | 3 | 77.8% | 91.6% |
| Piano Sonata in C minor | 3 | 81.7% | 89.6% |

## Staff Split (reference notes across all 15 excerpts)

| Staff | Notes | Pct |
|---|---|---|
| Left (pitch < 60) | 1282 | 47.0% |
| Right (pitch ≥ 60) | 1448 | 53.0% |

## Decision

**Evidence strength on solo-piano data:** strong

CRNN improves F1, chord recovery, and false positives simultaneously on solo-piano development data.

Voice-limit survival is 74.0% with melody; detector improvements would meaningfully carry through to the arrangement.

**Recommendation:** Acquire separated-stem test data before routing change

**Next step:** Run acoustic trace tool on the synthetic fixture and MusicNet excerpts to establish an end-to-end baseline with actual detector outputs. Then compare arrangement scoring alternatives on those results.

## Scope Limitations

- Separated-stem performance (requires Demucs + detector on actual songs)
- Mixed-instrument accompaniment accuracy
- False detection rate on non-piano content in separated stems
- Production pipeline end-to-end accuracy with real audio
- Actual post-arrangement detector accuracy (requires running detectors on audio)

This analysis is limited to 15 development excerpts from 5 solo-piano works (Bach, 
Beethoven, Schubert). It does not measure separated-stem or mixed-song performance,
which is the actual production use case for the other-stem path.  Post-arrangement
detector accuracy is not estimated here — that requires running actual detectors.
