"""CPU-only finalization over this task's explicitly listed jobs and checkpoints."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

parser=argparse.ArgumentParser();parser.add_argument("project",type=Path);args=parser.parse_args()
project=args.project.resolve()
if project.name!="conformation_grounding_followup_20261008": raise SystemExit("Unexpected project target")
sys.path.insert(0,str(project))
from conformation_grounding.io import dump,stamp
from conformation_grounding.compact_export import export

source=project.parent/"conformation_grounding_pilot_20261008/runs/pilot_v1/qwen35_csu_core327"
export(source)
command=["sacct","-j","20355919,20356371","--parsable2","--noheader","--format=JobIDRaw,State,ElapsedRaw,AllocTRES,Start,End,ExitCode"]
output=subprocess.check_output(command,text=True)
records=[];gpu_seconds=0
for line in output.splitlines():
    fields=line.split("|")
    if len(fields)<7 or fields[0] not in ("20355919","20356371"): continue
    tres=dict(x.split("=",1) for x in fields[3].split(",") if "=" in x)
    gpus=int(tres.get("gres/gpu",tres.get("gres/gpu:tesla","0")))
    gpu_seconds+=int(fields[2])*gpus
    records.append(dict(zip(("job_id","state","elapsed_seconds","allocated_tres","start","end","exit_code"),fields[:7])) | {"gpus":gpus})
if len(records)!=2: raise RuntimeError("Did not receive both actual job accounting records")
dump(project/"runs/pilot_v1/actual_gpu_ledger.json",{"created_at_utc":stamp(),"sacct_command":command,"jobs":records,
    "allocated_gpu_seconds":gpu_seconds,"allocated_gpu_hours":gpu_seconds/3600,"user_cap_gpu_hours":8,
    "remaining_gpu_hours":8-gpu_seconds/3600,"raw_sacct_output":output})
print(output)
print("Actual allocated GPU hours:",gpu_seconds/3600,flush=True)
subprocess.run([sys.executable,str(project/"cluster/hash_checkpoint.py"),str(project.parent/"proteinvlm_smoke/models/qwen35_9b"),
                "--output",str(project/"runs/pilot_v1/qwen35_checkpoint_sha256.json")],check=True)
