#!/usr/bin/env bash
set -euo pipefail
task_root=/public/home/hpc8205250602
task_python="$task_root/proteinvlm_smoke/.venv/bin/python"
task_project="$task_root/conformation_grounding_followup_20261008"
task_model="$task_root/proteinvlm_smoke/models/qwen35_9b"
task_archive="$task_root/pilot_cluster_bundle_v3.zip"
task_expected_sha="$1"
"$task_python" -c 'import hashlib,sys; assert hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest()==sys.argv[2], "Archive checksum mismatch"' "$task_archive" "$task_expected_sha"
if [[ ! -e "$task_project" ]]; then
  mkdir "$task_project"
  "$task_python" -m zipfile -e "$task_archive" "$task_project"
elif [[ ! -f "$task_project/experiments/diagnostic_v2/request_set.lock.json" ]]; then
  printf 'Refusing an unrelated existing directory.\n' >&2; exit 2
fi
cd "$task_project"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
"$task_python" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.cuda.get_device_name(0), flush=True)'
"$task_python" -m conformation_grounding.run --backend hf --model "$task_model" \
  --name qwen35_csu_diagnostic_v2 --request-set experiments/diagnostic_v2/request_set.lock.json \
  --max-input-tokens 4096 --max-new-tokens 512
"$task_python" -m conformation_grounding.evaluate --run qwen35_csu_diagnostic_v2
"$task_python" -m conformation_grounding.extended_metrics --run qwen35_csu_diagnostic_v2
