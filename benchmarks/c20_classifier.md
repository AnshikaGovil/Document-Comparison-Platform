# C20 — change classifier

Fitted on **T1** (C31 mutation engine), labels derived from the mutation log.
461 labelled examples. Machine: see `docs/system_profile.md`.

## Results (held-out test split)

| metric | value |
|---|---|
| accuracy | 0.8387 |
| ECE, uncalibrated | 0.0861 |
| **ECE, isotonic-calibrated** | **0.0191** |
| gate (`plan.md` §6.2: ECE <= 0.05) | PASS |

### Reliability

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| (0.2, 0.3] | 1 | 0.296 | 1.000 |
| (0.5, 0.6] | 30 | 0.536 | 0.533 |
| (0.9, 1.0] | 62 | 1.000 | 0.984 |

### Label distribution

| category | examples |
|---|---|
| structural | 77 |
| scope_reduced | 74 |
| formatting | 67 |
| scope_expanded | 65 |
| duration_change | 63 |
| obligation_reversed | 54 |
| obligation_weakened | 51 |
| editorial | 10 |

## Method

Three-way split: train / **calibration** / test. Isotonic calibration is fitted
on its own held-out split, never on the training data — calibrating on training
predictions produces an ECE that looks excellent and means nothing, because the
model is already near-perfect on data it has memorised.

Rules run **before** the model at inference (`app/classifier.py`). The model may
sharpen the confidence of a rule it agrees with; it never overrides the rule's
category. This is §4.5.4 Layer 7 applied at the classifier level, and it is what
keeps the component honest when the model is absent — which is the default
state, since `models/c20_classifier.json` is a build artefact rather than a
shipped file.

## Caveat

The label distribution above is the **mutator's** distribution, not the
distribution of edits real revisions contain. Accuracy here measures separability
of the C19 signal vector on synthetic categories; it is not evidence about real
contract revisions. T2 remains the missing piece (`plan.md` §6.1).
