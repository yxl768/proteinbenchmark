"""Stage pinned public Prot2Chat files for the user's authorized native experiment."""
import hashlib
import shutil
import urllib.request
from .io import ROOT, load, dump, fetch, stamp


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4*1024**2), b''): h.update(block)
    return h.hexdigest()


def resumable_download(url, path, size, digest):
    """Retain partial bytes, validate HTTP ranges, then verify the entire LFS hash."""
    if path.exists():
        if path.stat().st_size != size or file_hash(path) != digest:
            raise ValueError('Existing checkpoint differs; never overwrite it')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix+'.download.part')
    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > size:
            raise ValueError('Partial exceeds manifest; preserve for investigation')
        if offset == size:
            break
        headers = {'User-Agent': 'ConformationGroundingDevelopment/0.3'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        print('TRANSFER', path.name, 'resume_at', offset, flush=True)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=45) as response:
                if offset:
                    expected = f'bytes {offset}-{size-1}/{size}'
                    if response.status != 206 or response.headers.get('Content-Range') != expected:
                        raise ValueError('Server did not honor exact remaining byte range; not appending')
                count = offset
                with partial.open('ab' if offset else 'xb') as out:
                    while True:
                        block = response.read(4*1024**2)
                        if not block:
                            break
                        if count+len(block) > size:
                            raise ValueError('Response exceeds manifest size')
                        out.write(block); count += len(block)
                        if count//(256*1024**2) != (count-len(block))//(256*1024**2):
                            print(path.name, count, '/', size, flush=True)
        except ValueError:
            raise
        except Exception as error:
            print('INTERRUPTED', type(error).__name__, str(error), flush=True)
            if attempt == 3:
                raise
    if not partial.exists() or partial.stat().st_size != size or file_hash(partial) != digest:
        raise ValueError('Full file length/SHA verification failed; partial preserved')
    partial.rename(path)
    dump(path.with_suffix(path.suffix+'.source.json'), {'url': url, 'retrieved_at_utc': stamp(),
         'sha256': digest, 'bytes': size, 'transfer': 'validated HTTP range resume if interrupted'})


def selected_files(manifest):
    prefix = 'zcw51699/prot2chat/'
    def selected(name):
        rel = name.removeprefix(prefix)
        return name.startswith(prefix) and (
            rel.startswith(('base_model/', 'lora_weight/lora_weights_1_400000.pth/'))
            or rel == 'adapter_model_and_optimizer_1_400000.pth'
            or rel in ('ProteinMPNN/protein_mpnn_utils.py', 'ProteinMPNN/LICENSE')
            or any(rel.startswith('ProteinMPNN/'+part+'/') and rel.endswith('.pt')
                   for part in ('ca_model_weights', 'vanilla_model_weights', 'soluble_model_weights')))
    return [r for r in manifest['siblings'] if selected(r['rfilename'])]


def main():
    root = ROOT/'resources/prot2chat'
    manifest = load(root/'hf_manifest.json')
    files = selected_files(manifest)
    checkpoint = root/'checkpoint'
    checkpoint.mkdir(exist_ok=True)
    if shutil.disk_usage(checkpoint).free < 40*1024**3:
        raise ValueError('Need 40 GiB free before the 17.5 GB stage')
    records = []
    for row in files:
        path = checkpoint/row['rfilename']
        url = f"https://huggingface.co/{manifest['id']}/resolve/{manifest['sha']}/{row['rfilename']}"
        print('STAGE', row['rfilename'], row['size'], flush=True)
        if row.get('lfs'):
            resumable_download(url, path, row['size'], row['lfs']['sha256'])
        else:
            fetch(url, path)
            if path.stat().st_size != row['size']:
                raise ValueError('Unexpected source length')
        records.append({'path':path.relative_to(root).as_posix(),'sha256':file_hash(path),'bytes':path.stat().st_size})
        dump(root/'full_stage_progress.json', {'created_at_utc':stamp(),'verified_files':records,'complete':False})
    dump(root/'full_staging.json', {'created_at_utc':stamp(), 'repo_id':manifest['id'],'revision':manifest['sha'],
        'files':records,'bytes':sum(r['bytes'] for r in records),'complete':True,'inference_executed':False,
        'authorization':'User requested completing Prot2Chat or strong-model baseline, 2026-10-11.',
        'license_note':'Public author distribution; no click-through agreement accepted. Meta-Llama base-model license obligations remain.'})
    print('COMPLETE', len(records), flush=True)


if __name__ == '__main__': main()
