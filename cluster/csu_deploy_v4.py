"""Upgrade only our follow-up source/input files, preserving every run result."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

root=Path('/public/home/hpc8205250602/conformation_grounding_followup_20261008')
archive=Path(sys.argv[2]).resolve()
if archive.parent!=root.parent or archive.name not in ('pilot_cluster_bundle_v4.zip','pilot_cluster_bundle_v4b.zip','pilot_cluster_bundle_v4c.zip'):
    raise SystemExit('Unexpected archive target')
expected=sys.argv[1]
if hashlib.sha256(archive.read_bytes()).hexdigest()!=expected: raise SystemExit('Archive checksum mismatch')
if not (root/'experiments/diagnostic_v2/request_set.lock.json').is_file(): raise SystemExit('Prepared task directory missing')
allowed=('conformation_grounding/','cluster/','tests/','experiments/','model_inputs/')
copied=[]
with zipfile.ZipFile(archive) as z:
    for info in z.infolist():
        name=info.filename.replace('\\','/')
        if not name.startswith(allowed) or info.is_dir(): continue
        target=(root/name).resolve()
        if not target.is_relative_to(root.resolve()): raise SystemExit('Unsafe archive path')
        payload=z.read(info)
        # New experiment files or unchanged frozen inputs only; never replace changed frozen data.
        if name.startswith(('experiments/','model_inputs/')) and target.exists() and target.read_bytes()!=payload:
            raise SystemExit('Refusing to overwrite changed frozen experiment input: '+name)
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(payload)
        copied.append(name)
marker={'archive_sha256':expected,'files':copied,'results_preserved':True,'status':'source/input deployment complete; no model run implied'}
(root/'deployment_v4.json').write_text(json.dumps(marker,indent=2)+'\n')
print(json.dumps(marker),flush=True)
