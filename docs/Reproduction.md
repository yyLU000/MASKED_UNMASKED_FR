# Reproducing the experiments

[Project overview](../README.md) · [Results and protocols](Experiments.md) · [2024 workshop](Legacy_2024.md)

Run the commands below **from the repository root**, in order. The early stages
prepare inputs used by later runs. Python 3.12 and CPU inference were used.
The commands write to `results/`. Keep a separate copy of any previous run you
want to compare. Do not remove lock files to bypass a failed integrity check.

## Inputs and environments

- Place the dlib 68-point predictor at `models/shape_predictor_68_face_landmarks.dat`.
- Supply the original Georgia Tech images under `data/georgia_tech/Dataset_1/s01/01.jpg` through `s50/15.jpg`.
- Supply CelebA under `data/celeba/` with `identity_CelebA.txt` and `img_align_celeba/`. The pre-split ZIP is not an input.
- The setup scripts below obtain the ArcFace assets, mask templates and MFR2 data. Keep the original folder structure and respect the dataset and model licenses.
- Use `.venv` for the initial dlib run and ArcFace input preparation. Use `.venv-arcface` for inference, later stages and the full test suite.
- If the frozen features and preceding results already exist, skip directly to [fusion replay](#fusion-replay).

## Reproducible dlib baseline (2026)

The new baseline uses `run_baseline.py` and `mufr/`; run it **from the project root**.
The historical notebooks above are preserved. Python 3.12 is the tested environment.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-baseline.txt
.venv/bin/python run_baseline.py
```

For a data-only check, add `--manifest-only`. For one real image, add `--smoke`.
Use `--workers 1` for serial execution, or the default four CPU workers. No GPU is required.
Run the baseline checks with `.venv/bin/python -m unittest discover -s tests -p "test_baseline.py"`.

Protocol:

- Original GT identities `s01`–`s30`: photos 01–10 are unmasked enrollment templates;
  11–15 are employee probes. All photos of `s31`–`s50` are outsider probes.
  Counts: 300 gallery, 150 employee probes, 300 outsider probes.
- CelebA: reserve 500 identities using seed 2026 before selecting images. From these,
  select 50 identities with at least 15 local images and simulate the same gallery/probe
  counts as GT. The first 30 identities are enrolled; the next 20 are outsiders.
  Future fine-tuning must exclude **all** identities in `reserved_celeba_validation_ids.json`.
- Each source keeps its original identity, filename and SHA256. Identical photo bytes
  cannot occur in both gallery and probes. A gallery identity and its genuine probes
  intentionally share identity, but never the source photo.
- Three probe conditions: `unmasked`; `masked_controlled` uses the original detected
  bounding box; `masked_redetected` detects the masked image again. Controlled mode
  has an oracle face location and is diagnostic. Both masked conditions re-estimate
  alignment landmarks from masked pixels. dlib uses its native five-point alignment,
  not the proposed 112×112 ArcFace input.
- Masks are landmark polygons, in three deterministic solid colours. This is an initial
  synthetic-occlusion baseline, not a realistic-mask or real-mask benchmark.
- Match by minimum Euclidean distance across successful enrollment templates. One
  threshold is selected to maximize acceptance while keeping empirical FAR at or below
  1% on **successfully encoded masked-redetected validation outsiders**. Freeze and
  reuse that threshold for all GT conditions. GT scores never select the threshold.
- No/multiple faces, unreadable images and missing encodings are recorded. Failed probes
  reject and remain in end-to-end denominators; always interpret FAR with coverage.
  An identity with zero successful enrollment templates stops evaluation explicitly.
- ROC-AUC/EER describe **probe-to-gallery employee membership**, on successful probes.
  These are not pairwise verification metrics. Correct accepted identity and employee
  acceptance are reported separately. Wilson 95% intervals are provided as descriptive
  per-probe intervals; repeated photos of one person are correlated, so these are not
  identity-bootstrap confidence intervals. With only 300 outsider probes, GT cannot establish
  a reliable 0.1% FAR claim. CelebA may overlap dlib pretraining; identity labels alone do
  not establish cross-dataset identity disjointness.

Outputs in `results/dlib_baseline/`:

- `manifest.csv`, reserved validation identities, and `config.json` (parameters,
  dependency versions, data/code/model hashes).
- `processing.csv` (including failed gallery/probe images), `predictions.csv`
  (per-probe scores, identities, decisions), and `metrics.json` (including ROC points).
- `previews/` contains sample original/masked pairs. Embedding caches are keyed by
  data, code, models and environment; rerunning the same command reuses compatible
  results. Generated data/results and `.venv/` are ignored by version control.

This baseline does not retrain the recognizer, reproduce the old threshold/voting
experiment, or implement a mask detector. Its purpose is a reproducible reference for
the next ArcFace comparison. The dlib API is documented in the
[official face_recognition source](https://github.com/ageitgey/face_recognition/blob/master/face_recognition/api.py).

First measured GT results (2026-12-06, seed 2026, shared validation threshold ≈0.5039):

| Probe condition | Employee acceptance | Outsider false acceptance | Probe coverage |
|---|---:|---:|---:|
| Unmasked | 100.0% (150/150) | 22.0% (66/300) | 100.0% |
| Masked, original face box | 56.0% (84/150) | 20.7% (62/300) | 100.0% |
| Masked, detect again | 26.7% (40/150) | 4.3% (13/300) | 37.6% (169/450) |

The calibration condition accepts 1/130 successfully encoded validation outsiders
(0.77%, at or below the requested 1%). GT has a different score distribution, so the
validation target does **not** guarantee 1% FAR on GT. The lower end-to-end FAR with
masked redetection is partly caused by failed detection: 281/450 probes have no detected
face, and FAR among successfully encoded GT outsiders is 13/112 = 11.6%. Correct
accepted identity rates are 100.0%, 52.7% and 25.3%, respectively. These results expose
both detection failures and threshold transfer problems; they are not comparable to
the historical accuracy figures measured under different protocols.

## Frozen ArcFace study (2026)

The frozen comparison lives in `prepare_arcface.py`, `run_arcface.py`, and the new
`mufr/arcface.py`, `experiments.py`, `study.py`, `study_report.py`, and `frozen_data.py`.
The original dlib pipeline and historical outputs are preserved.

Run from the project root:

```bash
python3.12 -m venv .venv-arcface
.venv-arcface/bin/python -m pip install -r requirements-arcface-lock.txt
python3 scripts/setup_arcface_assets.py
.venv/bin/python prepare_arcface.py
.venv-arcface/bin/python run_arcface.py --smoke
.venv-arcface/bin/python run_arcface.py
```

The setup command downloads the official `buffalo_l` release and extracts only
`w600k_r50.onnx` (recognition) and `det_10g.onnx` (detection). It also retrieves
the MIT-licensed SCRFD adapter at the official v0.7 source revision; its license,
revision and digests are in `mufr/vendor/insightface/`. Weight provenance is saved
under `models/arcface/buffalo_l/`. Official weights are for non-commercial research.
The full InsightFace SDK is not installed. All inference uses explicit CPU sessions
with one ONNX thread per worker; the four-worker default avoids nested CPU pools.

Stages:

- M0: verify the existing baseline manifest, original image hashes and reserved
  validation identities. Freeze lossless mask pixels, original boxes and failure
  reasons in `results/arcface_inputs/`. There are 881 generated masks and 19 probe
  mask-generation failures; none are silently removed.
- M1: inspect the actual 112x112 RGB input / 512-dimensional output, normalized
  embeddings, repeated inference and unchanged model hashes. `--smoke` checks four
  real sources (GT/CelebA enrollment/probe) and writes alignment previews.
- M2: run the factorial study below on the same frozen inputs and data split.
- M3: export predictions, processing records, paired identity-bootstrap intervals,
  score distributions, common-success membership ROC, enrollment sheets and report.

| Arm | Detector | Alignment / recognizer |
|---|---|---|
| R0 (historical reference) | HOG | Original dlib five-point baseline |
| C00 | HOG | dlib68 and native dlib recognition |
| C01 | HOG | Same dlib68 source, conventional five points, ArcFace |
| C10 | SCRFD boxes | dlib68 and native dlib recognition |
| C11 | SCRFD boxes | Same dlib68 source, conventional five points, ArcFace |
| N1 | SCRFD | Native SCRFD five points and ArcFace |

For the C arms, use the intersection of successful enrollment **photos** across all
four arms; retain the same probe denominators. Each recognizer keeps its native
alignment template, so a C00/C01 difference is not exclusively an embedding-network
effect. In `masked_controlled`, all C arms use the same frozen original HOG box and
re-estimate landmarks from masked pixels; unmasked enrollment still follows each
arm's detector. N1 uses its own successfully enrolled templates and has no oracle-box
condition, because its native five points depend on detecting the current image.

dlib's five points are not ArcFace's conventional five points. The controlled
adapter derives eye centres, nose and mouth corners from 68 points. ArcFace vectors
are L2-normalized and matched by maximum cosine similarity; dlib is adapted to a
higher-is-better negative Euclidean score. Each arm selects its own threshold on
successful CelebA masked-redetected outsider probes (empirical target <=1%), then
reuses that threshold across its probe conditions. The historical numeric dlib
threshold is never reused for ArcFace.

Outputs are in `results/arcface_study/`: `report.html`, `comparison.csv`, `metrics.json`,
`predictions.csv`, `processing.csv`, `bootstrap.json`, `common_gallery.csv`,
`timings.json`, plus `plots/` and `previews/`. The report includes six enrollment
contact sheets covering all 60 enrolled identities. Bootstrap intervals resample
employee and outsider **identities**, conditional on fixed galleries and validation
thresholds. Stage times exclude disk IO; frozen HOG boxes are not timed as fresh
unmasked detections. GT is now a development benchmark, not a newly sealed test.

Run `.venv-arcface/bin/python -m unittest discover -s tests -v` for all checks.
Use the smaller `.venv` only for baseline checks and input preparation.

Measured results (2026-12-07), GT masked-redetected probes, validation-only thresholds:

| Arm | Processing coverage | Correct identity accepted | Outsider false acceptance |
|---|---:|---:|---:|
| R0 original baseline | 37.6% | 25.3% (38/150) | 4.3% (13/300) |
| C00 HOG / dlib68 / dlib | 37.6% | 22.0% (33/150) | 3.3% (10/300) |
| C01 HOG / dlib68 / ArcFace | 37.6% | 38.0% (57/150) | 0.7% (2/300) |
| C10 SCRFD / dlib68 / dlib | 100.0% | 29.3% (44/150) | 12.3% (37/300) |
| C11 SCRFD / dlib68 / ArcFace | 100.0% | 100.0% (150/150) | 0.3% (1/300) |
| N1 SCRFD native / ArcFace | 100.0% | 100.0% (150/150) | 0.7% (2/300) |

N1 correctly accepts 132/150 (88.0%) validation employees, with successful-outsider
FAR 2/278 (0.72%). C11 correctly accepts 121/150 (80.7%) validation employees.
The one-photo GT FAR difference between C11 and N1 is not sufficient to rank them.
N1 remains the predefined native pipeline; no threshold or model was selected by
optimizing GT results. Frozen-frame C01 reaches 149/150 correctly accepted GT employees,
while its redetected condition is capped by HOG's 57/150 employee coverage.

These improvements are on the existing small synthetic-mask benchmark. They motivate
an independent real-mask / unseen-style evaluation before mask-aware fine-tuning,
rather than a claim of perfect real-world recognition. Full ROC and clustered intervals
are in the generated report. Run `.venv-arcface/bin/python verify_arcface.py` to audit
all 12,600 decisions, 1,500 source caches, calibration, provenance and model integrity;
`verification.json` also records hardware and stage timing summaries.

## Preregistered generalization evaluation

The generalization test is specified in `docs/Generalization_Evaluation_Plan.html` and
`docs/generalization_protocol.json`, written before new recognition scores were
computed. It keeps the N1 cosine threshold `0.28562491984807653`, R0 distance
threshold `0.5039150484024111`, models and detector settings fixed. There is no
training or threshold calibration in this stage.

```bash
python3 scripts/setup_generalization_assets.py
.venv-arcface/bin/python prepare_generalization.py --select-only
.venv-arcface/bin/python prepare_generalization.py --preview-only
.venv-arcface/bin/python prepare_generalization.py
.venv-arcface/bin/python run_generalization.py --smoke
.venv-arcface/bin/python run_generalization.py
.venv-arcface/bin/python verify_generalization.py
```

Data and input protocol:

- Select 250 CelebA identities outside all 500 prior validation-reserved identities,
  seed `20261207`, in five disjoint 30-employee / 20-outsider episodes. Each episode
  has 300 enrollment images, 150 employee probes and 300 outsider probes.
- Each source probe has unmasked, polygon, surgical, N95-template and checker-textured
  cloth conditions. Official MaskTheFace assets are pinned to revision
  `caf4d6ca2328f6f97c5f1947db4f03b3197fb62a`; rendering uses a documented local
  six-anchor homography, not the entire upstream pipeline. The original SCRFD box
  is used only to synthesize masks; masked inference re-detects the actual image.
- Download MFR2 using its official published link. Audit: 53 identities / 269 images.
  The metadata-only seeded split uses 30 staff, 20 outsiders, one unmasked gallery
  image per employee, and 157 real-mask probes (92 employee / 65 outsider). Its
  30-template gallery differs from the 300-template synthetic episodes; this is an
  access-control evaluation, not the original MFR2 pair protocol.
- Input freezing yields 12,937 jobs: 8,872 successfully synthesized masks, 128
  synthesis failures, and 3,937 original-image jobs. Generation failures remain in
  denominators and are distinguished from detection failures. No detector-success
  filtering is used for identity or image selection. Enrollment failures do not
  remove staff probes or use their true identity to alter the prediction.
- `selection_audit.json` reserves the union of 750 validation/test identities against
  future training. Identity overlap between public pretraining, CelebA and MFR2
  remains unknown. GT is not used to set any parameters for this stage.

Inputs, provenance and preparation caches are in `results/generalization_inputs/`;
outputs are in `results/generalization/`: `report.html`, `comparison.csv`,
`metrics.json`, `predictions.csv`, `intervals.json`, `failure_cases.csv`, and
`verification.json`. Feature caching depends on inference code and input hashes,
independently of report changes. Bootstrap resampling preserves each episode and
resamples identities within employee/outsider roles. The primary readout is full
denominator coverage, correct identity acceptance and outsider acceptance; successful
subsets are supplementary.

Measured generalization results (2026-12-07), N1 with the original frozen threshold:

| Test condition | Processing coverage | Correct identity accepted | Outsider false acceptance |
|---|---:|---:|---:|
| New CelebA identities, unmasked | 98.6% | 97.6% | 1.20% |
| New identities, polygon | 95.3% | 91.7% | 0.53% |
| New identities, surgical template | 97.6% | 92.7% | 0.27% |
| New identities, N95 template | 97.6% | 94.0% | 0.40% |
| New identities, cloth template | 97.5% | 93.2% | 0.40% |
| MFR2 real masks | 33.1% (52/157) | 21.7% (20/92) | 0/65 |

Synthetic-condition correct acceptance uses 750 employee probes and FAR uses 1,500
outsider probes per condition. Original R0 correct acceptance on the same masked
synthetic inputs is 4.3%-14.5%; on MFR2 it is 5/92 (5.4%). These are complete-pipeline
results, not isolated embedding-network comparisons.

On MFR2, N1 enrolls only 9/30 planned staff, while R0 enrolls 30/30. The N1 employee
probe partition is 60 processing failures, 11 processed probes without their own
enrollment template, one threshold rejection and 20 correct accepts. This is a
partition by operational status, not a complete causal annotation: inspection found
a case where the sole SCRFD detection was a tiny background face instead of the
foreground target. Consequently `status=ok` does not establish target-face accuracy.
The reported 0/65 outsider acceptance also includes 45 processing failures; only
20 outsiders were successfully processed, so it is not evidence of zero population
risk. The report includes boxes, landmarks, registration images and the diagnostics.

## Detection and enrollment adaptation (2026-12-08)

This stage addresses tight-crop detection and missing enrollment before
changing ArcFace weights. Its protocol was saved before inference in
[the plan](Detection_Adaptation_Plan.html) and
[machine-readable settings](detection_adaptation_protocol.json).

```bash
.venv-arcface/bin/python prepare_adaptation.py
.venv-arcface/bin/python run_detection_adaptation.py --stage tune
.venv-arcface/bin/python run_detection_adaptation.py --stage evaluate
.venv-arcface/bin/python verify_detection_adaptation.py
```

Twenty previously unused reserved CelebA identities select the detector using
geometry only; another 50 confirm recognition and nested 1/3/5/10-image enrollment.
Both groups exclude earlier validation identities and the 250-identity test pool.
The selected crop profile combines padding, three detector scales, duplicate
merging and dominant-target filtering. Callers explicitly declare `face_crop`;
`frame` inputs delegate to the original detector. ArcFace weights and the cosine
threshold stay frozen. There is no weight training in this phase.

Read [the report](../results/detection_adaptation/report.html) for the comparison,
registration curves, actual face boxes and limitations. The MFR2 run reuses the
same 30 registration images and 157 probes as a regression check. It is not a new
sealed test. Synthetic crop labels are HOG/landmark-derived pseudo annotations,
and generation failures remain in the end-to-end denominators.

MFR2 regression: enrollment **9/30 → 30/30**, processing **52/157 → 157/157**,
correct employee acceptance **20/92 → 87/92**, outsider false accepts **0/65 → 0/65**.
Zero false accepts in this small, previously examined set do not establish safety.
In the separate CelebA confirmation set, adapted masked-crop correct acceptance
rises from **82.0% to 94.7%** with 1 versus 10 registration images, while FAR rises
from **0.67% to 3.67%**. The next stage jointly calibrates enrollment count and threshold.

## Joint enrollment/threshold calibration (2026-12-08)

[The saved protocol](Joint_Calibration_Plan.html) separates the previously
observed 50-identity development scores from 50 fresh reserved CelebA identities.
The SCRFD crop profile and ArcFace weights stay frozen. For each planned enrollment
count (1/3/5/10), select a common threshold that holds empirical FAR at or below
1% among successfully processed outsiders in **each** raw/tight/masked condition.
Then choose the count with the highest masked correct-identity acceptance, with
the predefined tie-breaks. Development chooses **10 images and cosine ≥ 0.342968**.

```bash
.venv-arcface/bin/python prepare_calibration.py --manifest-only
.venv-arcface/bin/python run_joint_calibration.py --stage calibrate
.venv-arcface/bin/python prepare_calibration.py
.venv-arcface/bin/python run_joint_calibration.py --stage confirm
.venv-arcface/bin/python verify_joint_calibration.py
```

The operating point is saved before fresh confirmation inference and is never
reselected using those outcomes. Compare the original 10-image/old-threshold
setting, selected-count/old-threshold setting, and calibrated setting. Failed
generation, detection and enrollment stay in all end-to-end denominators.
Read [the calibration report](../results/joint_calibration/report.html) for the new
identity results, uncertainty and the five existing MFR2 rejection diagnostics.
Empirical 1% is a development constraint, not a guarantee of population FAR.

The fresh confirmation **does not meet the target in every condition**. Conditional
outsider FAR changes from **1.69% → 0%** (raw), **7.99% → 2.08%** (tight), and
**0.71% → 0%** (masked). Masked correct acceptance drops **86.7% → 81.3%**;
raw/tight correct acceptance stays **96.0% / 94.7%**. The remaining six outsider
accepts involve two identities; one tight-crop employee probe is accepted as the
wrong identity. Keep the locked result and expand development coverage before
another independent confirmation. All 4,050 fresh decisions replay in the audit.

## Multi-template and pose-aware comparisons (2026-12-16)

The [protocol](pose_matching.json) uses two previously observed CelebA
cohorts for development and a separate 50-person cohort for confirmation.
All methods use the same frozen feature extractor and ten planned images per
employee. The enrollment and probe images come from different source photos.

```bash
.venv-arcface/bin/python prepare_pose.py
.venv-arcface/bin/python run_pose.py
.venv-arcface/bin/python extract_pose.py
.venv-arcface/bin/python run_pose.py --confirm
.venv-arcface/bin/python verify_pose.py
```

The [comparison](../results/pose_matching/report.html) includes the old locked
maximum-score baseline, seven independently calibrated matchers at three
identity margins, and a breakdown by estimated head direction. The three-vote
rule ranks employees by their third-best score. The margin compares distinct
employees. Pose uses a signed eye–nose projection and has no angular ground
truth. These scripts run offline and do not change the earlier pipeline.

## Outsider evaluation (2026-12-16)

The [sampling protocol](outsider_protocol.json) freezes the previous
30-employee gallery and both operating points before evaluating new CelebA
identities. Run the following commands from the project root after the pose study.

```bash
.venv-arcface/bin/python run_outsiders.py
.venv-arcface/bin/python verify_outsiders.py
```

The [report](../results/outsiders/report.html) separates random masked attempts
(one per identity), the paired unmasked crop subset, and a stress test selected
from a disjoint pool by similarity on an unused screening photo. Never combine
the stress-test rate with random FAR. For future training, exclude all IDs in
[the cumulative exclusion list](../results/outsiders/exclude_from_training.json),
including unselected screening identities. The older 750-ID list alone is
insufficient after this study.

## Incremental and hybrid thresholds

The following stages replay the historical CelebA splits. Keep the employee
order, source IDs and both views intact. Calibration identities must remain
separate from the evaluation identities.

```bash
.venv-arcface/bin/python run_incremental.py
.venv-arcface/bin/python verify_incremental.py
.venv-arcface/bin/python run_hybrid.py
.venv-arcface/bin/python hybrid_report.py
.venv-arcface/bin/python diagnose_hybrid_cases.py
```

The gallery grows from 30 to 60 to 90 employees. The case report examines
two errors from the hybrid rule. Only the first also passes the strict E0 cutoff.

## Upper-face and eye-region comparisons

```bash
.venv-arcface/bin/python extract_upper.py
.venv-arcface/bin/python run_upper.py
.venv-arcface/bin/python verify_upper.py
```

These scripts reuse the full-face templates, extract the occluded ArcFace and
eye-region features, then write E0–E3 decisions, diagnostics and an HTML report.

## Fusion replay

With the prior galleries, query features, hybrid lock and verified upper-face
outputs in place, run the following from the repository root.

```bash
.venv-arcface/bin/python run_fusion.py
.venv-arcface/bin/python fusion_report.py
.venv-arcface/bin/python -m unittest discover -s tests
```

The replay checks that E0 and E1 scores and decisions match the earlier run.
E4 requires both branches to pass and name the same employee. E5 combines
scores **per employee before ranking**. It recalibrates each weight on outsider
calibration probes. Equal weights are the primary comparison. The 25% and 75%
full-face weights are sensitivity checks.

Read [the report](../results/fusion/report.html) alongside
[thresholds](../results/fusion/thresholds.json), [metrics](../results/fusion/metrics.json)
and [per-query decisions](../results/fusion/decisions.json). A rerun on these
identities is a reproducibility check, not an independent evaluation.
