"""Pinned official Qwen 27B download; no paid service or remote code execution."""
import hashlib
import shutil
from .io import ROOT, dump, load, stamp
from .stage_prot2chat_local import file_hash, resumable_download
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


def main():
    manifest = load(ROOT/'resources/extension_discovery_20261008/Qwen_Qwen3.5-27B.json')
    root = ROOT/'resources/qwen35_27b_20261027'; root.mkdir(exist_ok=True)
    rows = [r for r in manifest['siblings'] if r['rfilename'] != '.gitattributes']
    remaining = sum(max(0, r['size'] - ((root/r['rfilename']).stat().st_size if (root/r['rfilename']).exists() else 0)) for r in rows)
    if shutil.disk_usage(root).free < remaining + 8*1024**3: raise ValueError('Insufficient free disk space')
    records = {}
    def transfer(row):
        name = row['rfilename']; path = root/name
        url = f"https://huggingface.co/{manifest['id']}/resolve/{manifest['sha']}/{name}"
        if row.get('lfs'):
            resumable_download(url, path, row['size'], row['lfs']['sha256'])
        else:
            if path.exists(): data = path.read_bytes()
            else:
                with urllib.request.urlopen(url, timeout=45) as response: data = response.read()
            git_blob = hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            if len(data) != row['size'] or git_blob != row['blobId']: raise ValueError('Git blob mismatch: '+name)
            if not path.exists(): path.write_bytes(data)
        return name, {'bytes': path.stat().st_size, 'sha256': file_hash(path)}
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures=[executor.submit(transfer,row) for row in rows]
        for future in as_completed(futures):
            name,record=future.result();records[name]=record
            dump(root/'staging_progress.json', {'files': records, 'complete': False, 'checked_at': stamp()})
    dump(root/'checkpoint_expected.json', {'files': records, 'repo_id': manifest['id'], 'revision': manifest['sha'], 'complete': True})
    print('COMPLETE', len(records), flush=True)


if __name__ == '__main__': main()
