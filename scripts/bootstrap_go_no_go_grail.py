"""Restore the exact pinned official GRAIL subset to its registered cache path."""
import argparse
import hashlib
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1]


def main(check_only=False):
    vendor=ROOT/'third_party/grail_vision'
    manifest=json.loads((vendor/'provenance.json').read_text(encoding='utf-8'))
    destination=ROOT/'.cache/third_party/grail/grail-vision'
    for name,expected in manifest['files'].items():
        content=(vendor/name).read_bytes()
        if hashlib.sha256(content).hexdigest()!=expected['sha256']:
            raise RuntimeError('Vendored official source changed: '+name)
        git_blob=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
        if git_blob!=expected['git_blob']:raise RuntimeError('Official Git blob mismatch: '+name)
        target=destination/name
        if target.exists():
            if target.read_bytes()!=content:raise RuntimeError('Existing registered cache differs; refusing overwrite: '+name)
        elif check_only:raise FileNotFoundError(target)
        else:
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content)
    print('Verified five pinned official GRAIL files; commit '+manifest['commit'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true')
    main(parser.parse_args().check)
