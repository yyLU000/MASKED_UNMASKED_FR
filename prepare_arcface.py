"""M0: freeze the existing baseline inputs; no resampling and no recognition training."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from mufr.data import sha256
from mufr.frozen_data import ROOT, baseline_manifest, load_frozen, pixel_digest, save_json

_processor = None
_output = None


def initialize(directory):
    global _processor, _output
    from mufr.preprocess import Preprocessor
    _processor = Preprocessor(ROOT / 'models/shape_predictor_68_face_landmarks.dat')
    _output = directory


def freeze_row(row):
    import face_recognition
    from PIL import Image
    image = face_recognition.load_image_file(str(ROOT / row['path']))
    box, status = _processor.detect(image)
    result = {**row, 'original_box': list(box) if box else None,
              'original_detection_status': status, 'mask_status': 'not_applicable',
              'masked_path': None, 'masked_sha256': None, 'masked_pixels_sha256': None,
              'mask_style': None}
    if row['role'] == 'probe':
        if box is None:
            result['mask_status'] = 'mask_generation_failed'
        else:
            masked, style = _processor.mask(image, box, row['source_id'])
            path = _output / 'masks' / (row['source_id'].replace(':', '_') + '.png')
            Image.fromarray(masked).save(path)
            result.update(mask_status='ok', masked_path=path.relative_to(ROOT).as_posix(),
                          masked_sha256=sha256(path), masked_pixels_sha256=pixel_digest(masked),
                          mask_style=style)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/arcface_inputs')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    directory = args.output.resolve()
    if (directory / 'metadata.json').exists():
        rows, metadata = load_frozen(directory)
        print('Verified existing frozen inputs:', len(rows), metadata['index_sha256'], flush=True)
        return
    rows, baseline = baseline_manifest()
    predictor = ROOT / 'models/shape_predictor_68_face_landmarks.dat'
    if sha256(predictor) != baseline['model_hashes']['mask_predictor']:
        raise ValueError('Mask predictor changed since baseline')
    if sha256(ROOT / 'mufr/preprocess.py') != baseline['code_hashes']['preprocess.py']:
        raise ValueError('Mask implementation changed since baseline')
    (directory / 'masks').mkdir(parents=True, exist_ok=True)
    frozen = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(directory,)) as executor:
        for index, row in enumerate(executor.map(freeze_row, rows, chunksize=4), 1):
            frozen.append(row)
            if index % 100 == 0:
                print(f'Frozen {index}/{len(rows)}', flush=True)
    # Verify detection outcomes against the historical feature cache before declaring M0 complete.
    cache = ROOT / 'results/dlib_baseline/cache' / baseline['run_signature']
    for row in frozen:
        old = json.loads((cache / (row['source_id'].replace(':', '_') + '.json')).read_text())
        if old['unmasked']['status'] != row['original_detection_status']:
            raise ValueError(f'Baseline detection changed: {row["source_id"]}')
    save_json(directory / 'index.json', frozen)
    metadata = {'baseline_signature': baseline['run_signature'],
                'baseline_manifest_sha256': baseline['manifest_sha256'],
                'index_sha256': sha256(directory / 'index.json'),
                'mask_predictor_sha256': sha256(predictor),
                'mask_implementation_sha256': sha256(ROOT / 'mufr/preprocess.py'),
                'status_counts': dict(Counter(r['mask_status'] for r in frozen)),
                'generation_code_sha256': sha256(Path(__file__))}
    save_json(directory / 'metadata.json', metadata)
    load_frozen(directory)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == '__main__':
    main()
