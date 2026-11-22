"""Stage public author weights in a new task directory, no GPU inference.

No credentials read; no shared environment changed. Never silently substitutes
the existing Qwen checkpoint for the native Prot2Chat weights.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

root=Path('/public/home/hpc8205250602/conformation_grounding_followup_20261008')
if not (root/'experiments/diagnostic_v2/request_set.lock.json').is_file(): raise SystemExit('Prepared project missing')
work=root/'resources/prot2chat_native'
work.mkdir(parents=True,exist_ok=True)
os.environ['HF_HOME']=str(work/'hf_cache')
os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='120'
os.environ['HF_HUB_ETAG_TIMEOUT']='30'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
os.environ['GIT_TERMINAL_PROMPT']='0'
from huggingface_hub import snapshot_download

revision='4fc1786068e775cb1bf176521932ab42c55724f2'
prefix='zcw51699/prot2chat/'
patterns=[prefix+'base_model/*',prefix+'lora_weight/*',prefix+'adapter_model_and_optimizer_1_400000.pth',
    prefix+'ProteinMPNN/protein_mpnn_utils.py',prefix+'ProteinMPNN/vanilla_model_weights/*.pt',
    prefix+'ProteinMPNN/soluble_model_weights/*.pt',prefix+'ProteinMPNN/ca_model_weights/*.pt']
if shutil.disk_usage(work).free<25*1024**3: raise SystemExit('Need >=25 GiB free for staging; no download attempted')
print('Staging fixed author revision',revision,flush=True)
path=snapshot_download('zcw51699/prot2chat',revision=revision,allow_patterns=patterns,local_dir=str(work/'checkpoint'),token=False,max_workers=2)
checkpoint=Path(path)/'zcw51699/prot2chat'
required=[checkpoint/'base_model/config.json',checkpoint/'adapter_model_and_optimizer_1_400000.pth',
    checkpoint/'lora_weight/lora_weights_1_400000.pth/adapter_config.json',checkpoint/'ProteinMPNN/protein_mpnn_utils.py']
if not all(p.is_file() for p in required): raise RuntimeError('Author snapshot missing required files')
repo=work/'upstream'
if not repo.exists(): subprocess.run(['git','clone','https://github.com/wangzc1233/Prot2Chat.git',str(repo)],check=True)
subprocess.run(['git','-C',str(repo),'checkout','--detach','c6817c855cdae60074577425e4733f3219c634c2'],check=True)
env=work/'venv'
if not env.exists(): subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(env)],check=True)
subprocess.run([str(env/'bin/python'),'-m','pip','install','transformers==4.50.3','peft==0.11.1','accelerate==0.31.0','biotite==0.41.2','numpy==1.26.4'],check=True)
subprocess.run([str(env/'bin/python'),'-c','import torch,transformers,peft,biotite,numpy; print(torch.__version__,transformers.__version__,peft.__version__,biotite.__version__,numpy.__version__)'],check=True)
from datetime import datetime,timezone
manifest={'staged_at_utc':datetime.now(timezone.utc).isoformat(),'hf_revision':revision,
    'git_commit':'c6817c855cdae60074577425e4733f3219c634c2','checkpoint':str(checkpoint),
    'gpu_inference_status':'not_run','environment_status':'isolated_venv_created; shares existing torch read-only',
    'scope_warning':'Native preprocessing truncates >512 and expects N/CA/C/O; strict full-backbone pilot eligibility 1/30',
    'license_warning':'Author HF card lists Apache-2.0 but base config identifies Meta-Llama-3-8B-Instruct; base-model license must also be respected'}
(work/'staging.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2),flush=True)
