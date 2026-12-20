"""Download pinned official InsightFace research assets, without installing its SDK."""
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REVISION = '3e6486942a1be2da0e5b475fac375ea73264bd21'  # official v0.7 tag
MODEL_URL = 'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip'


def download(url, path):
    temporary = path.with_suffix(path.suffix + '.part')
    request = urllib.request.Request(url, headers={'User-Agent': 'MUFR-course-research'})
    with urllib.request.urlopen(request, timeout=60) as response, temporary.open('wb') as stream:
        count = 0
        while block := response.read(1024 * 1024):
            stream.write(block)
            count += len(block)
            if count % (32 * 1024 * 1024) == 0:
                print(f'{path.name}: {count // (1024 * 1024)} MiB', flush=True)
    temporary.replace(path)


def digest(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


def main():
    model_dir = ROOT / 'models/arcface/buffalo_l'
    vendor = ROOT / 'mufr/vendor/insightface'
    model_dir.mkdir(parents=True, exist_ok=True)
    vendor.mkdir(parents=True, exist_ok=True)
    model_files = ['det_10g.onnx', 'w600k_r50.onnx']
    if not all((model_dir / name).exists() for name in model_files):
        archive = model_dir.parent / 'buffalo_l.zip'
        if not archive.exists():
            download(MODEL_URL, archive)
        with zipfile.ZipFile(archive) as bundle:
            for name in model_files:
                with bundle.open(name) as source, (model_dir / name).open('wb') as target:
                    while block := source.read(1024 * 1024):
                        target.write(block)
    sources = {
        'scrfd.py': 'python-package/insightface/model_zoo/scrfd.py',
        'LICENSE': 'LICENSE',
    }
    for name, source in sources.items():
        path = vendor / name
        if not path.exists():
            download(f'https://raw.githubusercontent.com/deepinsight/insightface/{REVISION}/{source}', path)
    (vendor / '__init__.py').write_text('"""Pinned InsightFace SCRFD inference adapter; see NOTICE.json and LICENSE."""\n')
    notice = {
        'repository': 'https://github.com/deepinsight/insightface', 'revision': REVISION,
        'source': sources, 'sha256': {name: digest(vendor / name) for name in sources},
        'code_license': 'MIT; see LICENSE',
        'weight_usage': 'Official pretrained weights: non-commercial research only',
        'weight_license_source': 'https://github.com/deepinsight/insightface/tree/master/python-package#license',
    }
    (vendor / 'NOTICE.json').write_text(json.dumps(notice, indent=2) + '\n')
    metadata = {
        'download_url': MODEL_URL, 'source_revision': REVISION,
        'weight_usage': notice['weight_usage'],
        'sha256': {name: digest(model_dir / name) for name in model_files},
        'integrity_note': 'Locally calculated digests, not publisher-signed checksums; verified TLS download from official release.',
    }
    archive = model_dir.parent / 'buffalo_l.zip'
    if archive.exists():
        metadata['archive_sha256'] = digest(archive)
    (model_dir / 'provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == '__main__':
    main()
