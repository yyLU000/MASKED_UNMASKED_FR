"""Read the existing baseline split and freeze identical synthetic-mask pixels."""
import csv
import hashlib
import json
from pathlib import Path

from .data import sha256, validate_manifest

ROOT = Path(__file__).resolve().parents[1]


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def baseline_manifest():
    directory = ROOT / 'results/dlib_baseline'
    config = json.loads((directory / 'config.json').read_text())
    for filename, key in [('manifest.csv', 'manifest_sha256'),
                          ('reserved_celeba_validation_ids.json', 'reserved_ids_sha256')]:
        if sha256(directory / filename) != config[key]:
            raise ValueError(f'Baseline artifact changed: {filename}')
    with (directory / 'manifest.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row['employee'] not in ('True', 'False'):
            raise ValueError('Invalid employee flag')
        row['employee'] = row['employee'] == 'True'
        if sha256(ROOT / row['path']) != row['sha256']:
            raise ValueError(f'Original image changed: {row["path"]}')
    validate_manifest(rows)
    return rows, config


def load_frozen(directory):
    index = directory / 'index.json'
    metadata = json.loads((directory / 'metadata.json').read_text())
    if sha256(index) != metadata['index_sha256']:
        raise ValueError('Frozen input index was changed')
    rows = json.loads(index.read_text())
    original, config = baseline_manifest()
    if metadata['baseline_signature'] != config['run_signature']:
        raise ValueError('Baseline provenance changed')
    for row, expected in zip(rows, original, strict=True):
        if any(row[key] != value for key, value in expected.items()):
            raise ValueError('Frozen manifest differs from baseline')
        if row['masked_path'] and sha256(ROOT / row['masked_path']) != row['masked_sha256']:
            raise ValueError(f'Frozen mask changed: {row["source_id"]}')
    return rows, metadata


def pixel_digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()
