"""Run one shard of the official end-to-end native generator on common observed segments."""
import os
from pathlib import Path
import sys
import engine


if __name__=='__main__':
    action, shard=sys.argv[1:]
    assert action=='run' and shard in ('0','1','2') and os.environ['SLURM_JOB_NAME']=='pb_idhcore21_'+shard
    os.environ['SLURM_ARRAY_TASK_ID']=shard
    folder=Path(__file__).resolve().parent/'results'/shard
    if (folder/'runtime.json').is_file():
        old=engine.load(folder/'runtime.json')
        engine.save(folder/('runtime-'+old['job']+'.json'),old)
    engine.run()
