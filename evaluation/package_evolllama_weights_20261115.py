"""Package exact downloaded weights for the already-authorized offline HPC run."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile

from evaluation.reassemble_pinned_llama_20261115 import MANIFEST_SHA,sha,save

ROOT=Path(__file__).resolve().parents[1]
STAGE=ROOT/'resources/native_multichain_20261115/evolllama/local_stage'


def main(wait):
    while not (STAGE/'range_completion.json').exists():
        if not wait:raise SystemExit('Pinned weight transfer is not complete; no archive or submission created.')
        if (STAGE/'range_failure.json').exists():raise SystemExit('Download failure exists; inspect it before packaging.')
        time.sleep(10)
    manifest_path=ROOT/'experiments/evolllama_native_20261115/model_manifest.json';assert sha(manifest_path)==MANIFEST_SHA
    manifest=json.loads(manifest_path.read_text())
    done=json.loads((STAGE/'range_completion.json').read_text());assert done['status']=='verified' and done['manifest_sha256']==MANIFEST_SHA
    for r in manifest['files']:
        p=STAGE/'models'/r['path'];assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],r['path']
    archive=ROOT/'deliverables/evolllama_fixed_weights_20261115.zip'
    assert not archive.exists()
    assert shutil.disk_usage(archive.parent).free>sum(r['bytes'] for r in manifest['files'])+(2<<30)
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_STORED,allowZip64=True) as z:
        for r in manifest['files']:z.write(STAGE/'models'/r['path'],'models/'+r['path'])
    digest=sha(archive)
    template=ROOT/'cluster/evolllama_offline_weights_20261115.py';code=template.read_text().replace('__ARCHIVE_SHA__',digest)
    compile(code,'ew.py','exec');installer=ROOT/'deliverables/ew.py';installer.write_text(code)
    record=dict(archive_sha256=digest,archive_bytes=archive.stat().st_size,installer_sha256=sha(installer),installer_bytes=installer.stat().st_size,
                model_manifest_sha256=MANIFEST_SHA,created_epoch=time.time(),scope='Local bundle prepared; no upload or HPC job claimed.')
    save(ROOT/'experiments/evolllama_recovery4_20261115/weights_package_receipt.json',record)
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');args=p.parse_args();main(args.wait)
