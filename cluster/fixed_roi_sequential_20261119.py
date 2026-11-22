"""Run the unchanged six logical shards in one allocation after QOS array rejection."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert os.environ['SLURM_JOB_NAME']=='pb_roi_blind19' and os.environ['SLURM_JOB_PARTITION']=='freecpuQ'
    lock=json.loads((ROOT/'packet.lock.json').read_text())
    for name,h in lock['files'].items():assert sha(ROOT/name)==h,name
    amendment=json.loads((ROOT/'sequential_operational_amendment.json').read_text())
    assert sha(__file__)==amendment['wrapper_sha256']
    out=ROOT/'results/0';out.mkdir(parents=True,exist_ok=True)
    (out/'sequential_operational_amendment.json').write_text(json.dumps(amendment,indent=2)+'\n')
    (out/'sequential_wrapper_source.json').write_text(json.dumps(dict(source=Path(__file__).read_text(),sha256=sha(__file__)),indent=2)+'\n')
    for shard in range(6):
        assert not (ROOT/'results'/str(shard)/'runtime.json').exists(),'Do not silently overwrite a scored attempt'
        env=dict(os.environ,SLURM_ARRAY_TASK_ID=str(shard))
        print('START_LOGICAL_SHARD',shard,flush=True)
        subprocess.run([sys.executable,'-B',str(ROOT/'runner.py'),'run'],env=env,check=True,timeout=21600)
        print('END_LOGICAL_SHARD',shard,flush=True)


if __name__=='__main__':main()
