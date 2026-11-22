#!/usr/bin/env bash
#SBATCH --job-name=proteinbenchmark_week3_recovery_v2
#SBATCH --partition=freecpuQ
#SBATCH --qos=normal
#SBATCH --account=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=none
#SBATCH --time=00:10:00
#SBATCH --chdir=/public/home/hpc8205250602/week3_development_20261026
#SBATCH --output=/public/home/hpc8205250602/proteinbenchmark_week3_recovery_v2.%j.out
#SBATCH --error=/public/home/hpc8205250602/proteinbenchmark_week3_recovery_v2.%j.err
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
/public/home/hpc8205250602/proteinvlm_smoke/.venv/bin/python - <<'PY'
import base64,hashlib,json,re,subprocess,zipfile
from pathlib import Path
import torch
assert not torch.cuda.is_available(), 'CPU-only recovery expected'
cpu_capability_workaround=False
try:
    torch.accelerator.current_accelerator()
except RuntimeError as exc:
    if 'Cannot access accelerator device when none is available' not in str(exc):raise
    # Torch 2.6 raises instead of returning None on this CPU partition.
    # Transformers already treats None as CPU. No tokenization/model code is changed.
    torch.accelerator.current_accelerator=lambda:None
    cpu_capability_workaround=True
import transformers
from conformation_grounding.week3 import verify_packet,digest
from conformation_grounding.io import dump,sha256,stamp
root=Path('/public/home/hpc8205250602/week3_development_20261026')
spec,requests=verify_packet(root)
jobs=spec['resource_policy']['historical_GPU_job_ids']+['20433962']
raw=subprocess.check_output(['sacct','-X','-S','2026-10-01','-j',','.join(jobs),'-n','-P','--format=JobIDRaw,State,ElapsedRaw,AllocTRES%150,Start,End,ExitCode'],text=True)
records=[]
for line in raw.splitlines():
    f=line.split('|')
    if len(f)<7 or f[0] not in jobs:continue
    m=re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)',f[3])
    count=int(m.group(1)) if m else sum(map(int,re.findall(r'(?:^|,)gres/gpu:[^=,]+=(\d+)',f[3])))
    assert f[1] not in ('RUNNING','PENDING','COMPLETING'),f
    records.append(dict(job_id=f[0],state=f[1],elapsed_seconds=int(f[2]),allocated_gpus=count,gpu_seconds=int(f[2])*count,exit_code=f[6]))
assert len(records)==len(jobs) and {r['job_id'] for r in records}==set(jobs)
seconds=sum(r['gpu_seconds'] for r in records)
assert seconds<=8*3600
dump(root/'accounting_after.json',dict(source='sacct -X main allocations; steps excluded',jobs=records,GPU_hours=seconds/3600,remaining_GPU_hours=8-seconds/3600,GPU_cap_hours=8,API_spend_USD=0,final_for_listed_jobs=True))
model='/public/home/hpc8205250602/proteinvlm_smoke/models/qwen35_9b'
processor=transformers.AutoProcessor.from_pretrained(model,local_files_only=True,trust_remote_code=False)
token_rows=[]; by_unit={}
for r in requests:
    encoded=processor.apply_chat_template([{'role':'user','content':[{'type':'text','text':r['prompt']}]}],add_generation_prompt=True,tokenize=True,return_dict=True,enable_thinking=False)
    ids=encoded['input_ids']
    if ids and isinstance(ids[0],list):ids=ids[0]
    h=digest(json.dumps(ids,separators=(',',':')))
    token_rows.append(dict(request_id=r['request_id'],prompt_sha256=r['prompt_sha256'],input_id_sha256=h,input_tokens=len(ids)))
    by_unit.setdefault(r['question_id'],{})[(r['condition'],r['state'])]=h
checks=[]
for q,unit in by_unit.items():
    check=dict(question_id=q,coordinate_AB_token_ids_differ=unit['coordinates','A']!=unit['coordinates','B'],replacement_A_equals_original_B=unit['structure_replaced','A']==unit['coordinates','B'],replacement_B_equals_original_A=unit['structure_replaced','B']==unit['coordinates','A'],sequence_AB_identical=unit['sequence_only','A']==unit['sequence_only','B'],SE3_changes_token_ids=unit['se3','A']!=unit['coordinates','A'],anonymization_changes_token_ids=unit['anonymized','A']!=unit['coordinates','A'])
    assert all(v for k,v in check.items() if k!='question_id'),check
    checks.append(check)
preflight=json.loads((root/'preflight.json').read_text())
assert {r['request_id']:r['input_tokens'] for r in token_rows}=={r['request_id']:r['input_tokens'] for r in preflight['token_lengths']}
dump(root/'token_tensor_audit.json',dict(created_at_utc=stamp(),all_checks_passed=True,input_track='text_local_CA',native_encoder_features_evaluated=False,cpu_capability_workaround=cpu_capability_workaround,questions=len(checks),pairs=len({r['pair_id'] for r in requests}),token_rows=token_rows,checks=checks))
files=[p for p in (root/'runs').rglob('*') if p.is_file()]
files += [root/n for n in ['preflight.json','accounting_before.json','accounting_after.json','job_environment.json','token_tensor_audit.json']]
archive=root/'final_results.zip'
assert not archive.exists(),'Preserve prior final export'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(files):z.write(p,p.relative_to(root).as_posix())
manifest=dict(archive_sha256=sha256(archive),bytes=archive.stat().st_size,packet_lock_sha256=sha256(root/'packet.lock.json'),files={p.relative_to(root).as_posix():sha256(p) for p in files})
dump(root/'final_results.manifest.json',manifest)
dump(root/'portal_export.json',dict(manifest=manifest,zip_base64=base64.b64encode(archive.read_bytes()).decode()))
print('FINAL_EXPORT',manifest['archive_sha256'],manifest['bytes'],flush=True)
print('PORTAL_EXPORT_SHA256',sha256(root/'portal_export.json'),flush=True)
print('GPU_HOURS',seconds/3600,flush=True)
PY
