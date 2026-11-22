#!/bin/bash
#SBATCH --account=free
#SBATCH --partition=freecpuQ
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --job-name=pb_position19
set -euo pipefail
cd /public/home/hpc8205250602
python3 - <<'PY'
from pathlib import Path
import hashlib,json,os,zipfile
p=Path.home()/"native_position_ablation_20261119.zip"
assert p.stat().st_size==93279
assert hashlib.sha256(p.read_bytes()).hexdigest()=="9f869a760ffdc0109cff1a1e0ad48f667d35fe8ff97d6e6aa07618543b4b0bc4"
z=zipfile.ZipFile(str(p));assert z.testzip() is None
assert all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in z.namelist())
d=Path.home()/"native_position_ablation_20261119"
assert not d.exists(),"Do not overwrite any earlier run"
d.mkdir();z.extractall(str(d))
for name,h in json.loads((d/"packet.lock.json").read_text())["files"].items():
    assert hashlib.sha256((d/name).read_bytes()).hexdigest()==h,name
print("PACKET_AND_CONTENT_HASHES_VERIFIED",p.stat().st_size,flush=True)
exe=str(Path.home()/"native_evolllama_20261115/env/bin/python")
os.execv(exe,[exe,"-B",str(d/"runner.py"),"run"])
PY
