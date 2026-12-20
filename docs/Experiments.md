# Experiment guide

[Project overview](../README.md) · [Reproduction commands](Reproduction.md) · [Course slides](presentation/EEP-596A_Masked_Face_Recognition_Yuyang_Lu.pptx)

The original [proposal](Project_Proposal_Draft.md) records the early plan.
The results below describe what was implemented. Report links open locally
after the corresponding experiment has run. Keep the JSON protocols in this
directory. Scripts read them directly and verify their hashes.

[CelebA and MFR2 photo examples](../output/figures/CelebA_MFR2_Examples.png) · [Baseline review PDF](../output/pdf/Baseline_Review_ArcFace_Plan.pdf)

## Three evaluations with different purposes

| Dataset | Question | Result |
|---|---|---|
| Georgia Tech | Does changing the detector and recognizer help on identical synthetic masks? | HOG + dlib correctly accepted 38 of 150 employee queries. SCRFD + ArcFace accepted 150 correctly. False accepts fell from 13 to 2 in 300 outsider attempts. |
| MFR2 | Does handling tight crops help on real masks? | On the same 92 employee queries, correct accepts rose from 20 to 87. Each employee had one enrollment photo. |
| CelebA | Which rule best controls outsider acceptance in a 90-person gallery? | Strict full-face matching correctly accepted 349 of 450 masked employee queries and falsely accepted 1 of 1,546 processed random outsider queries. |

On Georgia Tech both pipelines used the closest template. The baseline accepted
40 employees but named the wrong person twice. Only 38 count as correct.
On MFR2, padding, three detection scales and target selection increased successful
enrollments from 9 to 30. Both runs had zero false accepts in 65 outsider attempts,
but the original detector failed on 45 of those attempts. This was a regression
check on previously examined images. Its 94.6% employee result does not measure
the final multi-template rule on real masks.

## Feature comparisons

The same 90-person CelebA gallery, calibration identities and test queries were
used for E0–E5. All methods use a top-three mean per employee. The employee
denominator includes failures. Random masked outsiders contribute one image
per identity. Keep the separately selected hard cases and repeated queries
out of the random false accept rate.

| Experiment | Method | Correct employees / 450 | False accepts / 1,546 |
|---|---|---:|---:|
| E0 | Full-face ArcFace, strict global threshold | 349 | 1 |
| E1 | Gray out the lower face on both sides of the match | 397 | 3 |
| E2 | Eye-region HOG and local binary patterns | 4 | 0 |
| E3 | E0 and E2 must agree and pass | 4 | 0 |
| E4 | E0 and E1 must agree and pass | 347 | 1 |
| E5 | Average E0 and E1 scores per employee before ranking | 399 | 4 |

E2 and E3 rejected 446 employee attempts. E4 retained the original false accept.
E5 used a separate calibration threshold for the combined scores. The extra
25% and 75% full-face weights were sensitivity checks.

### Why the two highlighted errors differ

- **Outsider 3704 → employee 4910.** Both ArcFace views chose employee 4910 and exceeded their thresholds. Requiring agreement did not catch the error.
- **Outsider 4231 → employee 7180.** The earlier hybrid rule accepted this query. Strict E0 and E1 rejected it separately. Their mean score of 0.3904 exceeded the separately calibrated fusion cutoff of 0.3750.

[Photo comparisons](../results/case_diagnostics/report.html) · [Fusion decisions](../results/fusion/cases.json) · [Full metrics](../results/fusion/metrics.json)

## Experiment index

| Stage | Plan or settings | Local evidence |
|---|---|---|
| dlib baseline | [Baseline review](Baseline_Review_ArcFace_Plan.html) | [Metrics](../results/dlib_baseline/metrics.json) |
| Frozen ArcFace | [Comparison design](Reproduction.md#frozen-arcface-study-2026) | [Detector and recognizer comparisons](../results/arcface_study/report.html) |
| Generalization | [Plan](Generalization_Evaluation_Plan.html) · [Protocol](generalization_protocol.json) | [Mask styles and real masks](../results/generalization/report.html) |
| Crop adaptation | [Plan](Detection_Adaptation_Plan.html) · [Protocol](detection_adaptation_protocol.json) | [Detection and enrollment](../results/detection_adaptation/report.html) |
| Joint calibration | [Plan](Joint_Calibration_Plan.html) · [Protocol](joint_calibration_protocol.json) | [Enrollment count and cutoff](../results/joint_calibration/report.html) |
| Pose and templates | [Protocol](pose_matching.json) | [Top-three selection](../results/pose_matching/report.html) |
| Outsider evaluation | [Protocol](outsider_protocol.json) | [Random and hard groups](../results/outsiders/report.html) |
| Enrollment growth | [Protocol](incremental_thresholds.json) | [30, 60 and 90 employees](../results/incremental/report.html) |
| Hybrid thresholds | [Protocol](hybrid_thresholds.json) | [Global and personal rules](../results/hybrid/report.html) |
| Error analysis | [Paired diagnostics](../diagnose_hybrid_cases.py) | [Two false accepts](../results/case_diagnostics/report.html) |
| E0–E3 | [Protocol](upper_face_protocol.json) | [Upper-face and eye features](../results/upper_face/report.html) |
| E4–E5 | [Protocol](fusion_protocol.json) | [Agreement and fusion](../results/fusion/report.html) |

For future fine-tuning, start with the [cumulative exclusion list](../results/outsiders/exclude_from_training.json),
including screened identities. Check any additional cohorts before training.
Reusing this historical split cannot provide a new blind test.
