"""Install our bounded agent-interface repair, preserving prior source and runs."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

root=Path('/public/home/hpc8205250602/conformation_grounding_followup_20261008')
archive=Path('/public/home/hpc8205250602/agent_protocol_v5.zip')
if hashlib.sha256(archive.read_bytes()).hexdigest()!=sys.argv[1]: raise SystemExit('Archive checksum mismatch')
lock=json.loads((root/'experiments/diagnostic_v2/request_set.lock.json').read_text())
if hashlib.sha256((root/lock['requests_path']).read_bytes()).hexdigest()!=lock['sha256']: raise SystemExit('Frozen inputs changed')
backup=root/'source_snapshots/pre_agent_v5';copied=[];prior={}
with zipfile.ZipFile(archive) as z:
    for info in z.infolist():
        name=info.filename.replace('\\','/')
        if not (name.startswith('conformation_grounding/') and name.endswith('.py')): raise SystemExit('Unexpected package member')
        target=(root/name).resolve()
        if not target.is_relative_to(root.resolve()): raise SystemExit('Unsafe package path')
        if target.exists():
            saved=backup/name
            if not saved.exists():
                saved.parent.mkdir(parents=True,exist_ok=True);saved.write_bytes(target.read_bytes())
            prior[name]=hashlib.sha256(saved.read_bytes()).hexdigest()
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(info));copied.append(name)
marker={'archive_sha256':sys.argv[1],'files':copied,'previous_source_sha256':prior,'results_preserved':True,'inputs_preserved':True,
        'protocol':'strict_json_v2; post-hoc interface repair, not replacement of original failed run'}
(root/'deployment_agent_v5.json').write_text(json.dumps(marker,indent=2)+'\n')
print(json.dumps({'deployment':'agent_v5','files':len(copied),'archive_sha256':sys.argv[1],'results_preserved':True}),flush=True)
