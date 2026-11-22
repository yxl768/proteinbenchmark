"""CPU-only accounting and reproducibility audit for this experiment's jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
from datetime import datetime,timezone

parser=argparse.ArgumentParser();parser.add_argument('--extra-job',type=int);args=parser.parse_args()
root=Path('/public/home/hpc8205250602/conformation_grounding_followup_20261008')
requested={'20355919':2,'20356371':1,'20356979':1,'20357098':1}
if args.extra_job:requested[str(args.extra_job)]=1
raw=subprocess.check_output(['sacct','-X','-j',','.join(requested),'-n','-P','--format=JobIDRaw,State,ElapsedRaw,AllocTRES,Start,End,ExitCode'],text=True)
rows=[]
for line in raw.splitlines():
    fields=line.split('|')
    if len(fields)<7 or fields[0] not in requested:continue
    job,state,seconds,tres,start,end,exit_code=fields[:7]
    gpu=re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)',tres)
    count=int(gpu.group(1)) if gpu else sum(int(x) for x in re.findall(r'(?:^|,)gres/gpu:[^=,]+=(\d+)',tres))
    if count>requested[job]:raise RuntimeError('Unexpected GPU allocation')
    rows.append({'job_id':job,'state':state,'elapsed_allocated_seconds':int(seconds),'allocated_gpus':count,
        'gpu_seconds':int(seconds)*count,'start_cluster_local':start,'end_cluster_local':end,'exit_code':exit_code})
seconds=sum(r['gpu_seconds'] for r in rows)
ledger={'recorded_at_utc':datetime.now(timezone.utc).isoformat(),'source':'sacct -X main allocation records; steps excluded',
    'jobs':rows,'gpu_hours':seconds/3600,'user_cap_gpu_hours':8,'remaining_gpu_hours':8-seconds/3600,
    'is_final_for_listed_jobs':all(r['state'] not in ('RUNNING','PENDING','COMPLETING') for r in rows) and len(rows)==len(requested)}
if ledger['gpu_hours']>8:raise RuntimeError('Observed GPU budget exceeded')
check_path=root/'runs/pilot_v1/qwen35_checkpoint_sha256.json'
summary={'gpu_ledger':ledger,'checkpoint_manifest_sha256':hashlib.sha256(check_path.read_bytes()).hexdigest(),
    'checkpoint_manifest':json.loads(check_path.read_text()),'dns':{},
    'proxy_variables_present':{k:bool(os.environ.get(k)) for k in ('HTTPS_PROXY','HTTP_PROXY','ALL_PROXY','NO_PROXY')},
    'experiment_metrics':{}}
for host in ('huggingface.co','github.com'):
    try:socket.getaddrinfo(host,443);summary['dns'][host]='resolved'
    except OSError as error:summary['dns'][host]=str(error)
for name in ('qwen35_csu_fixed_tools_16','qwen35_csu_agent_16','qwen35_csu_agent_strict_v2_16'):
    path=root/'runs/pilot_v1'/name
    if (path/'metrics.json').exists():
        metrics=json.loads((path/'metrics.json').read_text())
        extended=json.loads((path/'metrics_extended.json').read_text())
        records=[json.loads(line) for line in (path/'responses.jsonl').read_text().splitlines() if line]
        summary['experiment_metrics'][name]={'received':metrics['received_responses'],'selected':metrics['selected_requests'],
            'raw_response_sha256':metrics['responses_sha256'],'coordinate_metrics':metrics['metrics']['coordinates'],
            'elapsed_call_seconds':metrics['elapsed_seconds'],'model_calls':sum(r.get('usage',{}).get('model_calls',0) for r in records),
            'tool_calls':sum(r.get('usage',{}).get('tool_calls',0) for r in records),
            'tokens':extended['variants']['coordinates']['token_totals'],
            'request_ids':json.loads((path/'run_config.json').read_text())['selected_request_ids']}
destination=root/'runs/pilot_v1/followup_audit_summary.json'
destination.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'saved':str(destination),'sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
    'gpu_hours':ledger['gpu_hours'],'ledger_final':ledger['is_final_for_listed_jobs']}),flush=True)
