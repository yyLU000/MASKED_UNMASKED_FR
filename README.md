# Masked Face Recognition for Secure Access Control

EE P 596A · Yuyang Lu · December 2026

This offline prototype enrolls employees from unmasked photos and searches the
gallery when a visitor arrives. The primary goal is to keep outsiders out, even
if some employees have to retry.

[Final report](docs/report/EEP-596A_Masked_Face_Recognition_Yuyang_Lu.pdf) · [LaTeX source](docs/report/EEP-596A_Masked_Face_Recognition_Yuyang_Lu.zip) · [Course presentation](docs/presentation/EEP-596A_Masked_Face_Recognition_Yuyang_Lu.pptx) · [Experiments and reports](docs/Experiments.md) · [Setup and reproduction](docs/Reproduction.md) · [2024 workshop archive](docs/Legacy_2024.md)

## Final configuration

1. **Enroll.** SCRFD detects a face and five landmarks. Align each face to 112 × 112 pixels. Frozen ArcFace produces a normalized 512-dimensional vector for each usable photo. The 90-person gallery contains 877 templates from 900 planned photos.
2. **Match.** Encode the query the same way. For each employee, average the three highest cosine similarities. Only the highest-scoring employee is eligible.
3. **Decide.** Accept that employee if the score reaches the strict global threshold. Otherwise reject, including when processing fails. The threshold of 0.368463 (rounded) belongs to this gallery and calibration set. Recalibrate when the gallery changes.

## What the final system achieved

Historical CelebA evaluation with 90 employees. Masks were synthetic. Unmasked
queries used tight crops. Each view has 450 employee attempts.

| Query | Correct employee accepts | Random outsider false accepts |
|---|---:|---:|
| Masked | 349 / 450 (77.56%) | 1 / 1,546 (0.065%) |
| Unmasked | 430 / 450 (95.56%) | 0 / 156 (0%) |

Employee rates include processing failures. Outsider rates use successfully
processed queries. Of 1,600 masked outsider attempts, 54 failed processing.
The one-sided 95% upper confidence limit for the masked false accept rate is
**0.306%**. These data cannot establish a rate below 0.1%.

Equal-weight fusion correctly accepted 50 more masked employee attempts but
increased false accepts from one to four. We retained full-face ArcFace with
the strict threshold. [Compare the alternatives and inspect the errors](docs/Experiments.md#feature-comparisons).

## Running the project

Use Python 3.12. From the repository root, with the ArcFace environment installed,
run the tests with `.venv-arcface/bin/python -m unittest discover -s tests`.
For a fresh checkout, follow the [ordered setup guide](docs/Reproduction.md).
The datasets, pretrained weights, virtual environments and generated reports
are local. Git does not include them.

| Location | Purpose |
|---|---|
| `mufr/` | Detection, alignment, embeddings, matching, calibration and evaluation |
| `prepare_*.py`, `extract_*.py`, `run_*.py`, `verify_*.py` | Experiment entry points, run from the project root |
| `scripts/`, `tests/` | Asset setup and automated tests |
| `docs/` | Protocols, historical plans, course presentation and guides |
| `results/` | Generated HTML reports, locked settings, metrics, decisions and caches |
| `1_beginner/`, `2_expert/`, `3_bonus/`, `archive/` | Earlier work and superseded materials |

## Remaining work

Validate the locked method on more independent people wearing real masks.
Test whether a separately trained recognizer catches errors shared by the two
ArcFace views. The prototype has no liveness checks or live door integration.
The pretrained model weights are intended for non-commercial research.
