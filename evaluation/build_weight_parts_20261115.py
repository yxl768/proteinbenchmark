"""Split the already verified archive into immutable browser-sized parts."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZE = 512 << 20


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main(output, limit, part_mib=512):
    assert 1 <= part_mib <= 512
    size = part_mib << 20
    receipt = json.loads((ROOT / 'experiments/evolllama_recovery4_20261115/weights_package_receipt.json').read_text())
    archive = ROOT / 'deliverables/evolllama_fixed_weights_20261115.zip'
    assert archive.stat().st_size == receipt['archive_bytes']
    owner = output / '.proteinbenchmark_transfer_owner.json'
    identity = dict(archive_sha256=receipt['archive_sha256'], archive_bytes=receipt['archive_bytes'])
    if part_mib != 512:
        identity['part_size'] = size
    if output.exists():
        assert json.loads(owner.read_text()) == identity
    else:
        output.mkdir(parents=True)
        owner.write_text(json.dumps(identity, indent=2) + '\n')
    rows = []
    whole = hashlib.sha256()
    with archive.open('rb') as stream:
        for index, offset in enumerate(range(0, receipt['archive_bytes'], size), 1):
            if limit and index > limit:
                break
            count = min(size, receipt['archive_bytes'] - offset)
            prefix = 'evolllama_weights_20261115' if part_mib == 512 else f'ew20261115_m{part_mib}'
            name = f'{prefix}.part{index:04d}' if part_mib != 512 else f'{prefix}.part{index:03d}'
            dest = output / name
            temp = dest.with_suffix(dest.suffix + '.unverified')
            existing = dest.exists()
            assert not temp.exists(), str(temp)
            h = hashlib.sha256()
            written = 0
            writer = None if existing else temp.open('xb')
            try:
                while written < count:
                    block = stream.read(min(8 << 20, count - written))
                    assert block
                    if writer is not None:
                        writer.write(block)
                    h.update(block)
                    whole.update(block)
                    written += len(block)
            finally:
                if writer is not None:
                    writer.close()
            if existing:
                assert dest.stat().st_size == count and digest(dest) == h.hexdigest()
            else:
                assert temp.stat().st_size == count
                assert digest(temp) == h.hexdigest(), 'Written chunk failed read-back verification'
                temp.replace(dest)
            rows.append(dict(name=name, offset=offset, bytes=count, sha256=h.hexdigest()))
            print('PART_READY', name, count, h.hexdigest(), flush=True)
    complete = sum(row['bytes'] for row in rows) == receipt['archive_bytes']
    if complete:
        assert whole.hexdigest() == receipt['archive_sha256']
    result = dict(archive_sha256=receipt['archive_sha256'], archive_bytes=receipt['archive_bytes'], complete=complete, part_size=size, parts=rows,
                  scope='Byte-preserving transport chunks; the scientific model manifest and full archive hash remain unchanged.')
    record = ROOT / ('experiments/evolllama_recovery5_20261115/parts_manifest.json' if part_mib == 512 else f'experiments/evolllama_recovery6_20261115/parts_{part_mib}m_manifest.json')
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(result, indent=2) + '\n')
    print('PART_MANIFEST', complete, len(rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--part-mib', type=int, default=512)
    args = parser.parse_args()
    main(args.output, args.limit, args.part_mib)
