#!/usr/bin/env bash
# Read-only environment probe; allocate one CPU in a confirmed free partition.
set -u
hostname
pwd
id -un
for task_command in python python3 sbatch sinfo scontrol module; do
  command -v "$task_command" || true
done
sinfo -o '%P %G %l' | head -n 15
scontrol show partition freecpuQ gpu2Q gpu4Q gpu8Q 2>/dev/null || true
for task_python in python3 python \
  "$PWD/proteinvlm_smoke/.venv/bin/python" \
  "$PWD/proteinvlm_smoke/venv/bin/python"; do
  if command -v "$task_python" >/dev/null 2>&1 || [[ -x "$task_python" ]]; then
    "$task_python" - <<'PY'
import sys
print('EXECUTABLE', sys.executable)
print('VERSION', sys.version)
try:
    import importlib.metadata as metadata
except ImportError:
    metadata = None
if metadata:
    for package in ['numpy', 'biopython', 'gemmi', 'torch', 'transformers', 'accelerate']:
        try:
            print(package, metadata.version(package))
        except metadata.PackageNotFoundError:
            print(package, 'not installed')
PY
  fi
done
if [[ -d "$PWD/proteinvlm_smoke" ]]; then
  find "$PWD/proteinvlm_smoke" -maxdepth 3 -type f \
    \( -name config.json -o -name pyvenv.cfg -o -name '*.safetensors' \) | head -n 25
fi
