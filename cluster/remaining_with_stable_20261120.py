"""Extend collection to the newly qualified yeast control and submit it once."""
import os
import subprocess
import sys
import time
import remaining_frozen_units_20261120 as batch

STABLE='native_stable_qa_20261120'

if __name__=='__main__':
    if sys.argv[1]=='collect':
        batch.STUDIES.append(STABLE)
        batch.collect()
    elif sys.argv[1]=='submit_stable':
        path=batch.HOME_DIR/STABLE
        while not batch.receipt(STABLE):
            active=batch.capture(['squeue','-h','-r','-u',os.environ['USER'],'-o','%i']).splitlines()
            if len(active)<5:
                subprocess.check_call([sys.executable,str(path/'dispatch.py'),'submit','--limit','1'])
            if not batch.receipt(STABLE):time.sleep(180)
        print(batch.receipt(STABLE),flush=True)
    else:raise ValueError('Choose collect or submit_stable')
