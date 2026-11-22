"""Schedule the distinct diffraction control once and collect both native controls."""
import os
import subprocess
import sys
import time
import remaining_frozen_units_20261120 as batch

PRIMARY='native_distinct_stable_qa_20261120'

if __name__=='__main__':
    if sys.argv[1]=='collect':
        batch.STUDIES.extend(['native_stable_qa_20261120',PRIMARY])
        batch.collect()
    elif sys.argv[1]=='submit':
        while not batch.receipt(PRIMARY):
            active=batch.capture(['squeue','-h','-r','-u',os.environ['USER'],'-o','%i']).splitlines()
            if len(active)<5:
                subprocess.check_call([sys.executable,str(batch.HOME_DIR/PRIMARY/'dispatch.py'),'submit','--limit','1'])
            if not batch.receipt(PRIMARY):time.sleep(180)
        print(batch.receipt(PRIMARY),flush=True)
    else:raise ValueError('Choose collect or submit')
