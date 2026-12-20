"""Extract frozen features without comparing identities."""
from prepare_pose import OUT, read
from run_joint_calibration import infer, provenance
from mufr.data import sha256
from mufr.frozen_data import save_json
from run_detection_adaptation import key
import json


def main():
    prior = provenance()
    jobs = read(OUT / 'index.json')
    for j in jobs:
        if j['input_path']:
            from mufr.frozen_data import ROOT
            assert sha256(ROOT / j['input_path']) == j['input_sha256']
    metadata = dict(index=sha256(OUT / 'index.json'), prior=prior['feature_signature'],
                    sources=sha256(OUT / 'sources.json'))
    cache = OUT / 'cache' / key(json.dumps(metadata, sort_keys=True))
    cache.mkdir(parents=True, exist_ok=True)
    features = infer(jobs, cache, 4)
    assert len(features) == 1950
    save_json(OUT / 'features.json', dict(metadata, cache=cache.name))


if __name__ == '__main__':
    main()
