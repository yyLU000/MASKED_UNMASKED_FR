import csv
from collections import defaultdict, Counter
import json
from pathlib import Path
import random

from mufr.data import sha256
from mufr.frozen_data import ROOT, save_json

PROTOCOL = ROOT / 'docs/generalization_protocol.json'


def select_sources(directory):
    protocol = json.loads(PROTOCOL.read_text())
    prior = ROOT / 'results/dlib_baseline'
    reserved_path = prior / 'reserved_celeba_validation_ids.json'
    reserved = set(json.loads(reserved_path.read_text()))
    assert len(reserved) == 500
    identities = defaultdict(list)
    annotation = ROOT / 'data/celeba/identity_CelebA.txt'
    for line in annotation.read_text().splitlines():
        filename, identity = line.split()
        identities[int(identity)].append(filename)
    rng = random.Random(protocol['seed'])
    candidates = sorted(i for i, names in identities.items() if i not in reserved and len(names) >= 15)
    rng.shuffle(candidates)
    selected, rows = [], []
    for identity in candidates:
        paths = [ROOT / 'data/celeba/img_align_celeba' / name for name in sorted(identities[identity])]
        if not all(p.is_file() for p in paths):
            continue
        selected.append(identity)
        rng.shuffle(paths)
        index = len(selected) - 1
        episode = f'e{index // 50 + 1:02}'
        employee = index % 50 < 30
        for image_index, path in enumerate(paths[:15]):
            rows.append({'dataset': 'celeba_holdout', 'episode': episode,
                         'identity': f'celeba_holdout:{identity}',
                         'source_id': f'celeba_holdout:{identity}:{path.stem}',
                         'path': path.relative_to(ROOT).as_posix(), 'sha256': sha256(path),
                         'role': 'gallery' if employee and image_index < 10 else 'probe',
                         'employee': employee, 'mask_label': 'unmasked'})
        if len(selected) == 250:
            break
    if len(selected) != 250:
        raise ValueError('Need 250 unused complete CelebA identities')
    assert not set(selected) & reserved
    mfr = defaultdict(lambda: {'unmasked': [], 'masked': []})
    label_path = ROOT / 'data/mfr2/mfr2_labels.txt'
    labels = []
    for line in label_path.read_text().splitlines():
        identity, number, label = [x.strip() for x in line.split(',')]
        path = ROOT / 'data/mfr2' / identity / f'{identity}_{int(number):04}.png'
        if not path.is_file():
            raise ValueError('MFR2 annotation missing image: ' + str(path))
        labels.append((identity, number, label, path))
        mfr[identity]['unmasked' if label == 'no-mask' else 'masked'].append((path, label))
    masked_ids = sorted(i for i, v in mfr.items() if v['masked'])
    rng.shuffle(masked_ids)
    staff = [i for i in masked_ids if mfr[i]['unmasked']][:min(30, max(1, len(masked_ids) - 20))]
    outsiders = [i for i in masked_ids if i not in staff][:20]
    for identity in staff + outsiders:
        employee = identity in staff
        chosen = [(sorted(mfr[identity]['unmasked'])[0], 'gallery')] if employee else []
        chosen += [(item, 'probe') for item in sorted(mfr[identity]['masked'])]
        for (path, label), role in chosen:
            rows.append({'dataset': 'mfr2', 'episode': 'real', 'identity': 'mfr2:' + identity,
                         'source_id': 'mfr2:' + path.stem, 'path': path.relative_to(ROOT).as_posix(),
                         'sha256': sha256(path), 'role': role, 'employee': employee, 'mask_label': label})
    gallery_hashes = {r['sha256'] for r in rows if r['role'] == 'gallery'}
    probe_hashes = {r['sha256'] for r in rows if r['role'] == 'probe'}
    if gallery_hashes & probe_hashes:
        raise ValueError('An identical source image appears in gallery and probes')
    if len({r['source_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate source IDs')
    for episode in sorted({r['episode'] for r in rows if r['dataset'] == 'celeba_holdout'}):
        group = [r for r in rows if r['episode'] == episode]
        assert sum(r['role'] == 'gallery' for r in group) == 300
        assert sum(r['role'] == 'probe' and r['employee'] for r in group) == 150
        assert sum(r['role'] == 'probe' and not r['employee'] for r in group) == 300
    audit = {'protocol_sha256': sha256(PROTOCOL), 'seed': protocol['seed'],
             'prior_reserved_ids_sha256': sha256(reserved_path),
             'celeba_identity_annotation_sha256': sha256(annotation),
             'heldout_identities': selected, 'exclude_from_future_training': sorted(reserved | set(selected)),
             'mfr2_annotation_sha256': sha256(label_path),
             'mfr2_all_identities': len(mfr), 'mfr2_all_images': len(labels),
             'mfr2_staff': staff, 'mfr2_outsiders': outsiders,
             'mfr2_unused_identities': sorted(set(mfr) - set(staff) - set(outsiders)),
             'mfr2_label_counts': dict(Counter(label for _, _, label, _ in labels)),
             'cross_dataset_identity_overlap': 'unknown; byte-hash checks do not prove identity disjointness'}
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / 'sources.json', rows)
    save_json(directory / 'selection_audit.json', audit)
    return rows, audit


def read_sources(directory):
    rows = json.loads((directory / 'sources.json').read_text())
    audit = json.loads((directory / 'selection_audit.json').read_text())
    if sha256(PROTOCOL) != audit['protocol_sha256']:
        raise ValueError('Preregistered protocol changed after selection')
    for row in rows:
        if sha256(ROOT / row['path']) != row['sha256']:
            raise ValueError('Source image changed: ' + row['path'])
    return rows, audit
