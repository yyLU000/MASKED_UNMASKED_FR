# Project Proposal Draft — Masked-to-Unmasked Face Recognition

Live version: https://claude.ai/artifact/WsgcQgTNaeBYJUqhNZ28eZ

## 1. Problem Statement

We want a face recognition system that enrolls people with **unmasked** photos and still verifies them correctly when they later appear **wearing a mask**. This is masked-to-unmasked face matching (MUFM): the gallery is unmasked, every probe is masked, and no masked photo of the person is ever enrolled.

We frame it as open-set verification for building access. Thirty employees are enrolled; twenty outsiders are never seen in training. For each masked probe the system outputs ACCEPT (an enrolled employee) or REJECT (an outsider).

A mask hides the nose, mouth and jaw, which is roughly the lower half of the face. The model has to identify people from the eyes, brows and forehead, and it has to do so without having seen masked faces at enrollment time.

## 2. Problem Relevance

Face recognition is deployed for door access, phone unlock, airport e-gates and border control, and almost all of it enrolls people with full-face photos. Masks became common during COVID-19 and remain routine in hospitals, labs, cleanrooms and during flu season, so the probe often differs from the enrollment photo.

- **Accuracy drops sharply.** NIST's 2020 evaluation of pre-pandemic algorithms found that digitally masked probes raised the false non-match rate of many algorithms several-fold, even for the best ones.
- **Re-enrollment is costly.** Collecting new masked photos for every user, every mask style, is impractical; a system that generalizes from unmasked enrollment avoids it.
- **The lesson is broader than masks.** The same question, recognizing a person from a partly hidden face, applies to scarves, sunglasses, helmets and medical equipment.

The problem is also a clean test bed for a course project: the occlusion is controlled, it can be synthesized at any scale, and the gap between classical features and modern embeddings is easy to measure.

**Why we are continuing it.** We built a first prototype of this system in the 2024 NUS SoC Summer Workshop: a synthetic-mask dataset, a HOG + SVM mask detector, and classical recognizers for masked and unmasked faces. That prototype stopped at hand-crafted features and an informal evaluation. This course gives us the tools to finish it properly: a sound train/validation/test protocol, modern deep embeddings, and fine-tuning. My goal is a clearly better masked-face recognizer than our own 2024 baseline, measured under a stricter protocol.

## 3. Prior Art

Approaches moved from hand-crafted features on small datasets to margin-loss deep embeddings trained on millions of faces; masked-face work then adapted those embeddings with synthetic masks.

| Family | Representative work | Idea | Limitation for masked probes |
| --- | --- | --- | --- |
| Subspace / hand-crafted | Eigenfaces [1]; HOG [2]; LBP [3] + KNN or SVM | Project pixels or gradient histograms, match by distance | Sensitive to pose, light and occlusion; half the face is gone |
| Deep metric embeddings | FaceNet [4]; ArcFace [5]; AdaFace [6] | CNN maps a face to a unit vector; additive angular margin separates identities | Trained on unmasked faces; masked probes drift away from their own gallery |
| Masked-face adaptation | MaskTheFace [7]; NIST FRVT masks [8]; ICCV 2021 MFR challenge [9]; self-restrained triplet loss [10] | Add synthetic masks during training, or learn a mapping from masked to unmasked embeddings | Synthetic masks may not match real ones; needs careful protocol |
| Foundation features | DINOv2 [11]; CLIP [12] | General self-supervised or image-text features, used frozen | Not trained for identity; unclear how well they separate faces |

**Our own starting point (2024 workshop).** We built the classical pipeline on the Georgia Tech Face Database (50 people, 15 images each):

| Task | Method | Reported |
| --- | --- | --- |
| Mask detection | dlib crop + HOG + linear SVM | 100% |
| Recognition, no mask | dlib 128-d encodings + distance voting | 96.4% |
| Recognition, upper face only | RGB PCA-50 + 1-NN + distance threshold | 84.9% |
| Bonus, CelebA eye crops | ImageNet VGG16 fine-tuned | |

On re-examination these numbers are optimistic. Rejecting every probe already scores 79.8% on the upper-face test set, because outsiders outnumber employees 237 to 60. Thresholds were tuned on the test images, and the deep "bonus" models used random splits rather than unmasked-train / masked-test. These results become our baselines once they are re-run under a strict protocol.

## 4. Proposed Method

We will replace hand-crafted features with a pretrained ArcFace embedding, then fine-tune it on CelebA with synthetic-mask augmentation. Every method is scored under one strict protocol: unmasked gallery, masked probes, identity-disjoint splits.

```
Enroll photo (unmasked) ─┐                                   ┌─> Gallery (30 employees) ─┐
                         ├─> Align face ─> Embedding net ────┤                           v
Masked probe ────────────┘   (5-pt, 112x112)  (ArcFace)      └─> Similarity (max cosine) ─> Decision: ACCEPT if >= t, else REJECT
                                                ^                                          (t from validation)
                     Stage 3 fine-tuning data: CelebA train identities + synthetic masks
```

Enrollment and verification run through the same alignment and embedding network; only the network changes between Stages 2 and 3. In the demo, a mask detector flags masked probes before they reach the network.

### Datasets and splits

| Dataset | Size | Role | Split |
| --- | --- | --- | --- |
| CelebA (aligned) | 10,177 identities, 202,599 images | Fine-tuning and large-scale test | By identity: about 8,000 train / 500 validation / 1,000 test |
| Georgia Tech Face DB | 50 identities, 750 images | Test only: the access-control demo | s01–s30 employees, s31–s50 outsiders; each employee's first 10 unmasked images form the gallery, the last 5 are masked probes; every outsider image is a masked probe |
| MFR2 (optional) | about 53 identities, real masks | Test only | Checks whether synthetic-mask training transfers to real masks |

Masks are synthesized from facial landmarks with several shapes, colours and textures. Training and test use different mask styles, so the model cannot just learn one pattern. Thresholds are chosen on CelebA validation identities, never on a test set.

### Stages

Each stage ends with a usable result, so the project still has an answer if a later stage slips.

1. **Protocol and baselines (week 1).** Build the loaders, 5-point alignment to 112×112, the mask synthesizer and the evaluation script. Re-run the 2024 methods as baselines:
   - B0: RGB PCA-50 + 1-NN (best 2024 classical method)
   - B1: dlib 128-d `face_recognition` encodings
   - B2: ImageNet ResNet-50 features
2. **Pretrained embeddings, no training (weeks 1–2).** Score an ArcFace model (InsightFace iResNet) and two foundation models (DINOv2, CLIP ViT) as frozen feature extractors, on full faces and on upper-face crops.
3. **Mask-aware fine-tuning (week 2).** Fine-tune the ArcFace model on CelebA training identities with ArcFace loss, masking each image with probability p. Optionally add a loss that pulls together the masked and unmasked embeddings of the same image. On a laptop GPU we start with a frozen backbone and a small trainable head, and unfreeze the last blocks if time allows.
4. **End-to-end demo and write-up (week 3).** Chain mask detection, alignment, embedding and thresholding into the Georgia Tech ACCEPT/REJECT demo, then write the report and slides.

### Evaluation

- Verification: ROC curve, ROC-AUC, equal error rate, and true-accept rate at false-accept rates of 1% and 0.1%.
- Identification: rank-1 accuracy, unmasked gallery against masked probes.
- Georgia Tech demo: false-accept and false-reject rates at the validation threshold, shown next to the trivial reject-everything baseline.

### Planned ablations

- Masked versus unmasked probes for every method (the size of the masking gap)
- Full face versus upper-face crop
- With versus without mask augmentation, and the masking probability p
- Frozen backbone versus partial fine-tuning
- Mask style seen in training versus unseen
- Face-specific (ArcFace) versus general (DINOv2, CLIP) features

### Risks and fallbacks

- **Compute.** Development runs on an Apple M2 with 16 GB. The whole plan is sized to run locally: Stage 3 trains a small head on a frozen backbone, on a CelebA subset if needed. Partial fine-tuning is a stretch goal, and cloud GPUs are not required.
- **Overlap with pretraining data.** Public ArcFace weights were trained on web celebrity data that may include CelebA people. Georgia Tech and MFR2 give cleaner tests.
- **Synthetic versus real masks.** MFR2 checks transfer to real masks.

## References

Cited from memory; check each entry before submission.

1. M. Turk and A. Pentland, "Eigenfaces for Recognition," Journal of Cognitive Neuroscience, 1991.
2. N. Dalal and B. Triggs, "Histograms of Oriented Gradients for Human Detection," CVPR 2005.
3. T. Ahonen, A. Hadid and M. Pietikäinen, "Face Description with Local Binary Patterns," IEEE TPAMI, 2006.
4. F. Schroff, D. Kalenichenko and J. Philbin, "FaceNet: A Unified Embedding for Face Recognition and Clustering," CVPR 2015.
5. J. Deng, J. Guo, N. Xue and S. Zafeiriou, "ArcFace: Additive Angular Margin Loss for Deep Face Recognition," CVPR 2019.
6. M. Kim, A. K. Jain and X. Liu, "AdaFace: Quality Adaptive Margin for Face Recognition," CVPR 2022.
7. A. Anwar and A. Raychowdhury, "Masked Face Recognition for Secure Authentication" (MaskTheFace, MFR2), arXiv:2008.11104, 2020.
8. M. Ngan, P. Grother and K. Hanaoka, "Ongoing Face Recognition Vendor Test, Part 6A: Face recognition accuracy with masks using pre-COVID-19 algorithms," NISTIR 8311, 2020.
9. J. Deng et al., "Masked Face Recognition Challenge: The InsightFace Track Report," ICCV Workshops 2021.
10. F. Boutros, N. Damer, F. Kirchbuchner and A. Kuijper, "Self-restrained Triplet Loss for Accurate Masked Face Recognition," Pattern Recognition, 2022.
11. M. Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision," arXiv:2304.07193, 2023.
12. A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (CLIP), ICML 2021.
13. Z. Liu, P. Luo, X. Wang and X. Tang, "Deep Learning Face Attributes in the Wild" (CelebA), ICCV 2015.
14. Georgia Tech Face Database, A. V. Nefian, 1999.
