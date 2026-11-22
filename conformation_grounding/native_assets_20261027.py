"""Stream-verify and package already downloaded author assets for offline HPC."""
from zipfile import ZipFile, ZIP_STORED
from .io import ROOT, load, dump, stamp
from .stage_prot2chat_local import file_hash


def main():
    base=ROOT/'resources/prot2chat'; manifest=load(base/'full_staging.json')
    archive=ROOT/'deliverables/prot2chat_assets_20261027.zip'
    if archive.exists(): raise ValueError('Asset archive already exists')
    files=[]
    for record in manifest['files']:
        p=base/record['path']
        if p.stat().st_size!=record['bytes'] or file_hash(p)!=record['sha256']: raise ValueError('Author asset differs: '+record['path'])
        files.append(p)
    files += [base/'full_staging.json',base/'upstream/prot2chat/demo.py',base/'upstream/prot2chat/preprocess.py']
    records={p.relative_to(base).as_posix():{'bytes':p.stat().st_size,'sha256':file_hash(p)} for p in files}
    with ZipFile(archive,'x',ZIP_STORED,allowZip64=True) as z:
        for p in files:z.write(p,p.relative_to(base).as_posix())
    out={'created_at':stamp(),'archive_sha256':file_hash(archive),'bytes':archive.stat().st_size,
         'files':records,'source_revision':manifest['revision'],'GPU_used':False,
         'license_note':'Author-distributed research assets; no new click-through agreement accepted; upstream and base-model obligations preserved.'}
    dump(archive.with_suffix('.manifest.json'),out)
    print('VERIFIED_NATIVE_ARCHIVE',archive.stat().st_size,out['archive_sha256'],flush=True)


if __name__=='__main__':main()
