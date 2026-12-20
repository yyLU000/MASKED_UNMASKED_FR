# 2024 workshop archive

These results come from the original notebooks and use different splits and metrics.
Use the [current evaluation](../README.md) for the course project. The current pipeline
uses CelebA even though the original eye-crop dataset is missing.

[Original specification](MaskedUnmaskedFaceRecognition.pdf) · [Workshop slides](Group%207%20-%20MUFR.pptx) · [Original speaker notes](presentation.docx)

## Layout

```
1_beginner/   synthetic masks + HOG/SVM mask detector
2_expert/     face recognition with / without mask (sklearn + face_recognition only)
3_bonus/      deep models (ResNet-50, VGG16) and CelebA
data/
  georgia_tech/   Georgia Tech Face DB (GT) + derived sets
  celeba/         CelebA (aligned) + identities
models/       dlib landmark model, trained weights
docs/         original spec, 2024 slides and speaker script
archive/      unrelated or duplicate files kept for reference
```

The original workshop code uses paths relative to its stage folder (`../data/...`, `../models/...`).
Run each workshop script or notebook **from inside its own folder**. The 2026 scripts run from the repository root.

## Workshop data inventory

| Path | Contents | Produced by | Used by |
|---|---|---|---|
| `data/georgia_tech/Dataset_1/` | GT raw: 50 subjects `s01`–`s50` × 15 images, 640×480 (read-only) | original | beginner, expert_t2, bonus.py, face_eye_search |
| `data/georgia_tech/Dataset_2/` | Same 50 × 15, unpadded names (`s1/1.jpg`), re-encoded | unknown | nothing |
| `data/georgia_tech/rotated_dataset/` | 664 images, rotated so the eyes are level | `2_expert/face_eye_search.py` | expert, expert_t3 |
| `data/georgia_tech/upper_face_dataset/` | 586 upper-face crops, 150×75 | `2_expert/expert.ipynb` cell 7 | expert, expert_t3, bonus, bonus_PCA |
| `data/georgia_tech/dataset_50.zip` | GT split into `train/` and `test/` | unknown | expert_knn (unzip in place first) |
| `data/celeba/img_align_celeba/` | 202,599 aligned CelebA images | download | not used by these notebooks |
| `data/celeba/identity_CelebA.txt` | image → identity (10,177 identities) | download | not used by these notebooks |
| `data/celeba/dataset.zip` | CelebA pre-split: 159,258 train / 43,330 test, named `<identity>_<image>.jpg` | unknown | not used by these notebooks |
| `data/celeba/eye_crops/` | **Missing.** Eye-region crops used by `bonus_vgg.ipynb` | — | bonus_vgg |

## Workshop models

| File | What | From |
|---|---|---|
| `models/shape_predictor_68_face_landmarks.dat` | dlib 68-point landmark model | dlib download |
| `models/resnet_model_weights_25.pth` | ResNet-50, 50-class head, trained on GT upper faces | `3_bonus/bonus.ipynb` |
| `models/resnet_model_weights.pth` | ResNet-50 weights, different from the one above | not saved by any current code |
| `models/trained_knn_model.clf` | KNN on `face_recognition` encodings | `2_expert/expert_knn.ipynb` (labels are wrong) |
| `models/vgg16_pretrained_eye.pth` | **Missing.** VGG16 trained on eye crops | `3_bonus/bonus_vgg.ipynb` |

## Stages: what was done (2024)

| Stage | File | Train data | Test data | Method | Reported |
|---|---|---|---|---|---|
| Beginner T1–T4 | `1_beginner/beginner.ipynb` (`starter.py` = template, `project_v1.py` = early draft) | GT `Dataset_1`, unmasked + synthetic masked, random 80/20 | same pool | dlib crop → 150×150 gray → landmark polygon mask → HOG + linear SVM | mask detection 100% |
| Expert T1 | `2_expert/face_eye_search.py` | — | — | Haar eye detection → rotate face level | preprocessing only |
| Expert T2 (no mask) | `2_expert/expert_t2.ipynb` | GT s(1–30), 13 imgs each | 2 imgs × 30 employees + 15 × 20 outsiders | dlib 128-d `face_recognition` encodings, `compare_faces(tol=0.25)` voting | 96.38% |
| Expert T3 (mask) | `2_expert/expert.ipynb`, `expert_t3.ipynb` | upper-face crops, 30 employees | 60 employee + 237 outsider crops | gray/RGB PCA-50, HOG, LBP + 1-NN with a distance threshold | 84.85% (RGB PCA) |
| Expert (alt.) | `2_expert/expert_knn.ipynb` | `dataset_50/train` | `dataset_50/test` | `face_recognition` + KNN | broken (no result) |
| Bonus, GT | `3_bonus/bonus.ipynb`, `bonus.py` | GT upper faces, random 80/20 | same pool | ImageNet ResNet-50 fine-tuned, 50 classes | 92.7% / 90.7% in saved output; 99.65% on slides |
| Bonus, GT classic | `3_bonus/bonus_PCA.ipynb` | upper faces, 50 classes | last 2 imgs per subject | PCA / HOG + KNN, SVM, RF | best 59% |
| Bonus, CelebA | `3_bonus/bonus_vgg.ipynb` | CelebA eye crops (missing) | CelebA eye crops | ImageNet VGG16 fine-tuned | 55.9% test (95% train) |

`3_bonus/dataset.py` is a minimal PyTorch `Dataset`; `3_bonus/effnetv2.py` is an unused EfficientNetV2 implementation.

## Known issues in the 2024 work

1. **Accuracy hides the class imbalance.** Rejecting every probe already scores 79.8% on the Expert T3 test set (237/297) and 83.3% on T2 (300/360).
2. **Thresholds were tuned on the test set** (Expert T3 ROC sweep), so 84.85% is optimistic.
3. **The bonus never follows the MUFM protocol** (train unmasked → test masked). It uses random splits of the same upper-face images.
4. **The mask detector leaks.** The masked and unmasked versions of the same photo are split independently, and the mask is a solid white polygon.
5. `best_model_wts = model.state_dict()` without `copy.deepcopy`, so "best" weights are the last epoch.
6. Test loaders reuse the training transforms (random flip). `torch.device("auto")` is invalid.
7. When dlib finds no face, the image is skipped but its label is kept, so `X` and `y` can fall out of step.
8. The order from `os.listdir` is not sorted, so the employee/outsider split depends on the file system.
9. Saved notebook outputs do not always match the code in the cell (re-run before quoting numbers).
