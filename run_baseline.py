"""Run from the repository root: .venv/bin/python run_baseline.py"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

from mufr.data import build_manifest, sha256, write_csv

ROOT = Path(__file__).resolve().parent
_preprocessor = None


def initialize_worker(predictor):
    global _preprocessor
    from mufr.preprocess import Preprocessor
    _preprocessor = Preprocessor(predictor)


def process_row(row):
    result, preview = _preprocessor.process(ROOT / row["path"], row["source_id"],
                                          row["role"] == "probe")
    return row["source_id"], result, preview


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/dlib_baseline")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--target-far", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Process one GT probe without evaluation")
    args = parser.parse_args()
    if not 0 <= args.target_far < 1 or args.workers < 1:
        parser.error("Require 0 <= target-far < 1 and workers >= 1")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows, reserved = build_manifest(ROOT, args.seed)
    write_csv(output / "manifest.csv", rows)
    save_json(output / "reserved_celeba_validation_ids.json", reserved)
    print("Manifest:", dict(Counter((r["dataset"], r["role"], r["employee"]) for r in rows)),
          flush=True)
    if args.manifest_only:
        return

    from PIL import Image
    import face_recognition_models
    from mufr.baseline import match_probes
    from mufr.evaluate import decide, select_threshold, summarize
    from mufr.preprocess import MODES

    predictor = ROOT / "models/shape_predictor_68_face_landmarks.dat"
    config = {
        "seed": args.seed, "target_far": args.target_far,
        "protocol": "gt-30x10-gallery-150-employee-300-outsider; celeba-matched-validation",
        "mask": "68pt jaw 1..15 + nose 29; three solid RGB colours; SHA256 style",
        "matching": "minimum Euclidean distance across successful enrollment templates",
        "alignment": "dlib five-point landmarks re-estimated per input, default 150px face chip",
        "detection": "HOG upsample=1; require exactly one face",
        "versions": {name: importlib.metadata.version(name) for name in
                     ("numpy", "pillow", "opencv-python-headless", "scikit-learn", "scipy", "dlib",
                      "face-recognition", "face-recognition-models", "setuptools")},
        "python": sys.version,
        "model_hashes": {"mask_predictor": sha256(predictor),
                         "embedding": sha256(face_recognition_models.face_recognition_model_location()),
                         "alignment": sha256(face_recognition_models.pose_predictor_five_point_model_location())},
        "code_hashes": {p.name: sha256(p) for p in [Path(__file__)] + sorted((ROOT / "mufr").glob("*.py"))},
        "manifest_sha256": sha256(output / "manifest.csv"),
        "reserved_ids_sha256": sha256(output / "reserved_celeba_validation_ids.json"),
        "requirements_sha256": sha256(ROOT / "requirements-baseline.txt"),
    }
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config["run_signature"] = signature
    if args.smoke:
        initialize_worker(predictor)
        row = next(r for r in rows if r["dataset"] == "gt_test" and r["role"] == "probe")
        source_id, feature, preview = process_row(row)
        save_json(output / "smoke.json", {"source_id": source_id, "features": feature})
        if preview is not None:
            Image.fromarray(preview).save(output / "smoke.png")
        print({mode: value["status"] for mode, value in feature.items()}, flush=True)
        return

    cache = output / "cache" / signature
    cache.mkdir(parents=True, exist_ok=True)
    previews = output / "previews"
    previews.mkdir(exist_ok=True)
    save_json(output / "config.json", config)
    features, pending = {}, []
    for row in rows:
        path = cache / (row["source_id"].replace(":", "_") + ".json")
        if path.exists():
            features[row["source_id"]] = json.loads(path.read_text())
        else:
            pending.append(row)
    print(f"Cached {len(features)}; processing {len(pending)} images with {args.workers} workers",
          flush=True)
    preview_ids = {r["source_id"] for dataset in ("gt_test", "celeba_validation")
                   for r in [r for r in rows if r["dataset"] == dataset and r["role"] == "probe"][::75]}

    def consume(results):
        for index, (source_id, result, preview) in enumerate(results, 1):
            features[source_id] = result
            filename = source_id.replace(":", "_")
            save_json(cache / (filename + ".json"), result)
            if source_id in preview_ids and preview is not None:
                Image.fromarray(preview).save(previews / (filename + ".png"))
            if index % 50 == 0 or index == len(pending):
                print(f"Processed {index}/{len(pending)}", flush=True)

    if pending:
        if args.workers == 1:
            initialize_worker(predictor)
            consume(map(process_row, pending))
        else:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                                     initargs=(predictor,)) as executor:
                consume(executor.map(process_row, pending, chunksize=4))

    calibration, _ = match_probes(
        [r for r in rows if r["dataset"] == "celeba_validation"], features, "masked_redetected")
    threshold = select_threshold(calibration, args.target_far)
    metrics = {"run_signature": signature, "target_validation_far": args.target_far,
               "threshold": threshold, "calibration_mode": "masked_redetected",
               "notes": ["One threshold selected on successful masked-redetected validation outsiders, reused for all conditions.",
                         "All test probes retained; failures reject. Inspect coverage alongside FAR.",
                         "ROC/EER use successful probe-to-gallery membership scores, not pairwise verification.",
                         "Solid synthetic masks only; no real-mask generalization claim.",
                         "CelebA may overlap dlib pretraining; identity annotations do not prove cross-dataset disjointness."],
               "conditions": {}}
    predictions = []
    for mode in MODES:
        validation, val_gallery = match_probes(
            [r for r in rows if r["dataset"] == "celeba_validation"], features, mode)
        test, test_gallery = match_probes([r for r in rows if r["dataset"] == "gt_test"], features, mode)
        validation, test = decide(validation, threshold), decide(test, threshold)
        metrics["conditions"][mode] = {
            "threshold": threshold,
            "validation": {**summarize(validation), "gallery": val_gallery},
            "test": {**summarize(test), "gallery": test_gallery}}
        predictions.extend(validation + test)
        print(mode, "threshold", round(threshold, 4), "GT", {
            k: metrics["conditions"][mode]["test"][k] for k in
            ("employee_accept_rate", "outsider_false_accept_rate", "coverage")}, flush=True)
    write_csv(output / "predictions.csv", predictions)
    feature_rows = [{**r, "mode": mode, "status": features[r["source_id"]][mode]["status"]}
                    for r in rows for mode in MODES if mode in features[r["source_id"]]]
    write_csv(output / "processing.csv", feature_rows)
    save_json(output / "metrics.json", metrics)
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
