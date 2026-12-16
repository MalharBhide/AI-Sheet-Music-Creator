# Accompaniment Scoring Comparison (Phase 3)

## Adversarial Case Results (matched correct, -extra incorrect)

| Case | A: duration×velocity (baseline) | B: velocity only | C: capped duration×velocity | E: harmonic weighted |
|---|---|---|---|---|
| loud_incorrect_chord_tone | F1=0.50 (+1 -1) | F1=0.50 (+1 -1) | F1=0.50 (+1 -1) | F1=0.50 (+1 -1) |
| short_false_vs_sustained_correct | F1=0.20 (+1 -8) | F1=0.20 (+1 -8) | F1=0.20 (+1 -8) | F1=0.20 (+1 -8) |
| quiet_genuine_bass | F1=0.50 (+1 -1) | F1=0.50 (+1 -1) | F1=0.50 (+1 -1) | F1=0.50 (+1 -1) |
| chord_transitions | F1=1.00 (+8 -0) | F1=1.00 (+8 -0) | F1=1.00 (+8 -0) | F1=1.00 (+8 -0) |
| dense_chord_all_correct | F1=0.67 (+2 -0) | F1=0.67 (+2 -0) | F1=0.67 (+2 -0) | F1=0.67 (+2 -0) |
| staccato_accompaniment | F1=0.94 (+8 -1) | F1=0.94 (+8 -1) | F1=0.94 (+8 -1) | F1=0.94 (+8 -1) |



## Recommendation

**Selected mode:** `duration_x_velocity`

Selected 'duration_x_velocity' based on adversarial fixture scoring (reward correct, penalise extra). Score vs baseline: 4.5 vs 4.5.

**Caveat:** This selection is based on controlled adversarial cases only. Measure on the acoustic baseline before deploying any change.

### Improvements Over Baseline (A: duration×velocity)

None — baseline (A) is not outperformed on these cases.
