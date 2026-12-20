"""Fetch research mask templates and MFR2 from their official published sources."""
import configparser
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REVISION = 'caf4d6ca2328f6f97c5f1947db4f03b3197fb62a'
RAW = 'https://raw.githubusercontent.com/aqeelanwar/MaskTheFace/' + REVISION + '/'
MFR2_URL = 'https://drive.usercontent.google.com/download?id=1ukk0n_srRqcsotK2MjlFPj7L0sXcR2fH&export=download&confirm=t'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    temporary = path.with_suffix(path.suffix + '.part')
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'MUFR-research'}),
                                timeout=60) as response, temporary.open('wb') as stream:
        while block := response.read(1024 * 1024):
            stream.write(block)
    temporary.replace(path)


def main():
    assets = ROOT / 'data/mask_templates'
    fetch(RAW + 'masks/masks.cfg', assets / 'masks.cfg')
    fetch(RAW + 'LICENSE', assets / 'LICENSE')
    config = configparser.ConfigParser()
    config.read(assets / 'masks.cfg')
    paths = ['masks.cfg', 'LICENSE']
    for style in ('surgical_blue', 'N95', 'cloth'):
        source = config[style]['template']
        name = Path(source).name
        fetch(RAW + source, assets / name)
        paths.append(name)
    archive = ROOT / 'data/mfr2.zip'
    fetch(MFR2_URL, archive)
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            destination = (ROOT / 'data' / name).resolve()
            if not destination.is_relative_to((ROOT / 'data/mfr2').resolve()):
                raise ValueError('Unexpected archive path: ' + name)
            if name.endswith('/'):
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    destination.write_bytes(bundle.read(name))
    provenance = {'repository': 'https://github.com/aqeelanwar/MaskTheFace', 'revision': REVISION,
                  'template_sha256': {p: digest(assets / p) for p in paths},
                  'mfr2_download_url': MFR2_URL, 'mfr2_archive_sha256': digest(archive),
                  'note': 'Official template assets; local six-anchor rendering is an adaptation, not full MaskTheFace execution.'}
    (assets / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == '__main__':
    main()
