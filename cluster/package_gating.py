"""Create a small standalone, immutable gate inference bundle without holdout data."""
from pathlib import Path
import json
import zipfile
from conformation_grounding.io import ROOT, dump, sha256

archive = ROOT/'deliverables/gating_cluster_v1.zip'
if archive.exists(): raise SystemExit('Bundle exists; use a new version')
paths = list((ROOT/'conformation_grounding').glob('*.py'))
paths += list((ROOT/'experiments/gating_distance_dev_v1').glob('*.json*'))
paths += [ROOT/'configs/gating_sites_v1.json', ROOT/'cluster/gate_cluster_job.sh']
with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as z:
    for path in paths:
        z.write(path, path.relative_to(ROOT).as_posix())
dump(archive.with_suffix('.manifest.json'), {'archive_sha256': sha256(archive), 'bytes':archive.stat().st_size,
     'files':{p.relative_to(ROOT).as_posix():sha256(p) for p in paths}, 'holdout_data_included':False})
print(json.dumps({'archive':str(archive),'sha256':sha256(archive),'bytes':archive.stat().st_size}))
