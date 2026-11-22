#!/usr/bin/env bash
set -euo pipefail
printf 'Host: '
hostname
printf 'Python: '
python --version
for task_command in sbatch sinfo qstat bsub nvidia-smi; do
  if command -v "$task_command" >/dev/null 2>&1; then
    command -v "$task_command"
  fi
done
if command -v sinfo >/dev/null 2>&1; then
  sinfo -o '%P %a %l %G' | head -n 20
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total --format=csv || true
fi
python - <<'PY'
import importlib.metadata
for name in ['torch', 'transformers', 'accelerate', 'numpy', 'biopython', 'gemmi']:
    try:
        print(name, importlib.metadata.version(name))
    except importlib.metadata.PackageNotFoundError:
        print(name, 'not installed')
PY
