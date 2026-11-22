#!/usr/bin/env bash
#SBATCH --job-name=pb_native_stage_20261027
#SBATCH --account=free
#SBATCH --partition=freecpuQ
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --chdir=/public/home/hpc8205250602
#SBATCH --output=/public/home/hpc8205250602/pb_native_stage.%j.out
#SBATCH --error=/public/home/hpc8205250602/pb_native_stage.%j.err
set -euo pipefail
/public/home/hpc8205250602/proteinvlm_smoke/.venv/bin/python - <<'PY'
from pathlib import Path
import hashlib,json,zipfile
base=Path('/public/home/hpc8205250602')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
for name,expected in [('prot2chat_assets_20261027','c06bb71fa3a22f525c8dc643feaf105a7d914d7416c738afd9538d8e7ba224b0'),('native_evaluation_20261027','5b3dcc644f86c087a0a83ce030c9bb8644f0f5fe0f87f32521213ee5988b452d')]:
    archive=base/(name+'.zip');root=base/name
    assert digest(archive)==expected,'Archive mismatch: '+name
    assert not root.exists(),'Fresh deployment only'
    root.mkdir()
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        for info in z.infolist():
            assert (root/info.filename).resolve().is_relative_to(root.resolve()),'Unsafe ZIP member'
            assert (info.external_attr>>16)&0o170000!=0o120000,'No symlinks'
        z.extractall(root)
expected=json.loads((base/'native_evaluation_20261027/native_assets_expected.json').read_text())
for rel,record in expected['files'].items():
    path=base/'prot2chat_assets_20261027'/rel
    assert path.stat().st_size==record['bytes'] and digest(path)==record['sha256'],'Asset mismatch '+rel
(base/'native_evaluation_20261027/staging_receipt.json').write_text(json.dumps({'complete':True,'assets_manifest_sha256':digest(base/'native_evaluation_20261027/native_assets_expected.json'),'files_verified':len(expected['files']),'GPU_used':False},indent=2)+'\n')
print('NATIVE_OFFLINE_STAGE_VERIFIED',flush=True)
PY
