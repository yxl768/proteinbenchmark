"""Build and verify a portable ZIP from the byte-level delivery manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

BASE = Path(__file__).resolve().parents[1]
REPO = BASE.parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(REPO):
        parser.error('--output must be outside the repository')
    checksum_path = output.with_suffix(output.suffix + '.sha256')
    if output.exists() or checksum_path.exists():
        parser.error('output or checksum already exists')

    manifest_path = BASE / 'data_manifest/MANIFEST.json'
    manifest = json.loads(manifest_path.read_bytes())
    delivery_path = BASE / 'data_manifest/delivery_20261210.json'
    release_tag = json.loads(delivery_path.read_bytes())['release_tag']
    if not release_tag or release_tag in ('.', '..') or '/' in release_tag or '\\' in release_tag:
        raise ValueError('Invalid delivery release tag')
    prefix = 'proteinbenchmark-' + release_tag
    expected = {}
    for name, entry in manifest['files'].items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or '\\' in name:
            raise ValueError('Invalid manifest path: ' + name)
        source = BASE / name
        data = source.read_bytes()
        if len(data) != entry['bytes'] or digest(data) != entry['sha256']:
            raise ValueError('Manifest mismatch: ' + name)
        expected[source.relative_to(REPO).as_posix()] = entry['sha256']
    actual = {
        p.relative_to(BASE).as_posix()
        for p in BASE.rglob('*')
        if p.is_file() and p != manifest_path and '__pycache__' not in p.parts
        and p.suffix not in ('.pyc', '.pyo')
    }
    if actual != set(manifest['files']):
        raise ValueError('Manifest does not match the package file inventory')
    for source in (manifest_path, REPO / 'README.md', REPO / '.gitattributes', REPO / '.gitignore'):
        expected[source.relative_to(REPO).as_posix()] = digest(source.read_bytes())

    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in sorted(expected):
            data = (REPO / name).read_bytes()
            if digest(data) != expected[name]:
                raise ValueError('File changed during packaging: ' + name)
            info = zipfile.ZipInfo(prefix + '/' + name, date_time=(2026, 12, 10, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compresslevel=6)
    with zipfile.ZipFile(output) as archive:
        if len(archive.infolist()) != len(expected):
            raise ValueError('ZIP inventory mismatch')
        for name, sha256 in expected.items():
            if digest(archive.read(prefix + '/' + name)) != sha256:
                raise ValueError('ZIP content mismatch: ' + name)
    sha256 = digest(output.read_bytes())
    checksum_path.write_text(sha256 + '  ' + output.name + '\n', encoding='ascii', newline='\n')
    print(json.dumps(dict(archive=str(output), files=len(expected), bytes=output.stat().st_size,
                         sha256=sha256, verified=True), ensure_ascii=False))


if __name__ == '__main__':
    main()
