#!/usr/bin/env bash
#SBATCH --partition=freecpuQ
#SBATCH --qos=normal
#SBATCH --account=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=none
#SBATCH --time=00:15:00
set -euo pipefail
/public/home/hpc8205250602/proteinvlm_smoke/.venv/bin/python - <<'PY'
import hashlib,json,pathlib,subprocess,sys,zipfile
base=pathlib.Path('/public/home/hpc8205250602')
archive=base/'gating_native_offline_v1.zip'
expected='1b7b7939f825890b04048b43ba54f26c050d9712555c9358d8516df88f97d768'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected,'Package mismatch'
root=base/'conformation_gating_native_20261011'
assert not root.exists(),'Refuse to overwrite existing native work'
with zipfile.ZipFile(archive) as z:
    for item in z.infolist():
        assert (root/item.filename).resolve().is_relative_to(root.resolve())
        assert (item.external_attr>>16)&0o170000!=0o120000
    root.mkdir();z.extractall(root)
subprocess.run([sys.executable,str(root/'cluster/gating_native_env_setup.py')],check=True)
model=base/'proteinvlm_smoke/models/qwen35_9b'
inventory=[]
for path in sorted(model.iterdir()):
    if path.is_file() and path.suffix in ('.json','.safetensors'):
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(4*1024**2),b''):h.update(chunk)
        inventory.append({'name':path.name,'bytes':path.stat().st_size,'sha256':h.hexdigest()})
record={'checkpoint':str(model),'files':inventory,'hashing_is_read_only':True}
target=base/'conformation_gating_20261011'/'checkpoint_hashes_20261011.json'
assert not target.exists()
target.write_text(json.dumps(record,indent=2)+'\n')
print('QWEN_CHECKPOINT_HASHES',len(inventory),flush=True)
PY
