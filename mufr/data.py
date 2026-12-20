"""Build explicit enrollment/probe manifests from original images."""

import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(root, seed):
    rows = []

    def add(dataset, identity, paths, employee):
        for i, path in enumerate(paths):
            rows.append({
                "dataset": dataset,
                "identity": f"{dataset}:{identity}",
                "source_id": f"{dataset}:{identity}:{path.stem}",
                "path": path.relative_to(root).as_posix(),
                "role": "gallery" if employee and i < 10 else "probe",
                "employee": employee,
                "sha256": sha256(path),
            })

    gt = root / "data/georgia_tech/Dataset_1"
    subjects = sorted((p for p in gt.iterdir() if p.is_dir() and p.name.startswith("s")),
                      key=lambda p: int(p.name[1:]))
    if [int(p.name[1:]) for p in subjects] != list(range(1, 51)):
        raise ValueError("GT must contain exactly subjects s01 through s50")
    for subject in subjects:
        images = sorted(subject.glob("*.jpg"), key=lambda p: int(p.stem))
        if [int(p.stem) for p in images] != list(range(1, 16)):
            raise ValueError(f"Expected images 01..15 in {subject}")
        add("gt_test", subject.name, images, int(subject.name[1:]) <= 30)

    celeba = root / "data/celeba"
    identities = defaultdict(list)
    for line in (celeba / "identity_CelebA.txt").read_text().splitlines():
        filename, identity = line.split()
        identities[int(identity)].append(filename)
    # Reserve identities BEFORE checking image counts; future training must exclude all 500.
    reserved = sorted(identities)
    rng = random.Random(seed)
    rng.shuffle(reserved)
    reserved = reserved[:500]
    eligible = []
    for identity in reserved:
        paths = [celeba / "img_align_celeba" / name for name in sorted(identities[identity])]
        paths = [p for p in paths if p.is_file()]
        if len(paths) >= 15:
            eligible.append((identity, paths))
    if len(eligible) < 50:
        raise ValueError("Need 50 reserved CelebA validation identities with >=15 local images")
    for index, (identity, paths) in enumerate(eligible[:50]):
        rng.shuffle(paths)
        add("celeba_validation", str(identity), paths[:15], index < 30)
    validate_manifest(rows)
    return rows, reserved


def validate_manifest(rows):
    if len({r["source_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate source IDs")
    gallery_hashes = {r["sha256"] for r in rows if r["role"] == "gallery"}
    probe_hashes = {r["sha256"] for r in rows if r["role"] == "probe"}
    if gallery_hashes & probe_hashes:
        raise ValueError("An enrollment image is also present among probes")
    for dataset in ("gt_test", "celeba_validation"):
        group = [r for r in rows if r["dataset"] == dataset]
        counts = (sum(r["role"] == "gallery" for r in group),
                  sum(r["role"] == "probe" and r["employee"] for r in group),
                  sum(not r["employee"] for r in group))
        if counts != (300, 150, 300):
            raise ValueError(f"Invalid {dataset} split: {counts}")


def write_csv(path, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
