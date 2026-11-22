"""Execute the original free-response model on the new stable control family."""
import os
import sys
from pathlib import Path
import engine

if __name__=='__main__':
    assert sys.argv[1:]==['run','0'] and os.environ['SLURM_JOB_NAME']=='pb_stable20_yeast'
    assert not (Path(__file__).resolve().parent/'results/0/runtime.json').exists()
    os.environ['SLURM_ARRAY_TASK_ID']='0'
    engine.run()
