#!/usr/bin/env bash
#SBATCH --partition=freecpuQ
#SBATCH --qos=normal
#SBATCH --account=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=none
#SBATCH --time=00:10:00
#SBATCH --dependency=afterany:20366838
set -euo pipefail
cd /public/home/hpc8205250602/conformation_gating_20261011
/public/home/hpc8205250602/proteinvlm_smoke/.venv/bin/python - <<'PY'
import json, subprocess, hashlib
from pathlib import Path
from conformation_grounding.gating_evaluate import evaluate
from conformation_grounding.gating_export import main as export
root=Path('runs/gating_v1')
summary={'runs':{},'accounting':subprocess.check_output(['sacct','-n','-P','-j','20366838','--format=JobIDRaw,JobName%60,State,ElapsedRaw,AllocTRES%140,ExitCode'],text=True)}
keys=['requests','families','numeric_accuracy_macro_family','evidence_accuracy_macro_family','protocol_accuracy_macro_family','numeric_pair_accuracy_macro_family','evidence_pair_accuracy_macro_family','conditional_numeric_MAE_macro_family','numeric_coverage','technical_failures','abstentions']
for name in ('qwen35_gate_all_v1','qwen35_gate_fixed_v1','qwen35_gate_agent_v1'):
    directory=root/name
    if not (directory/'responses.jsonl').exists():
        summary['runs'][name]={'status':'not_started_or_no_response_file'}
        continue
    value=evaluate(directory)
    summary['runs'][name]={'status':'complete' if value['received_responses']==value['selected_requests'] else 'partial',
      'selected':value['selected_requests'],'received':value['received_responses'],
      'responses_sha256':value['responses_sha256'],'model_calls':value['model_calls'],'tool_calls':value['tool_calls'],
      'metrics_05A':{v:{k:m[k] for k in keys} for v,m in value['tolerance_sensitivity']['0.5'].items()},
      'literature_gate_05A':{v:{k:m[k] for k in keys} for v,m in value['primary_by_tier'].items() if v.endswith(' / literature_gate')}}
export()
out=root/'recovery_summary.json'
out.write_text(json.dumps(summary,separators=(',',':'))+'\n')
print('RECOVERY_SUMMARY_SHA256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
print(json.dumps(summary),flush=True)
PY
