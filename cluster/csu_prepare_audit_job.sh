#!/usr/bin/env bash
set -euo pipefail
task_root=/public/home/hpc8205250602
task_python="$task_root/proteinvlm_smoke/.venv/bin/python"
task_archive="$task_root/pilot_cluster_bundle_v3.zip"
task_project="$task_root/conformation_grounding_followup_20261008"
task_expected_sha="$1"
"$task_python" - "$task_archive" "$task_project" "$task_expected_sha" <<'PY'
import hashlib, pathlib, sys, zipfile
archive, project, expected = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
assert hashlib.sha256(pathlib.Path(archive).read_bytes()).hexdigest() == expected, 'Archive checksum mismatch'
if not project.exists():
    project.mkdir()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            assert (project / info.filename).resolve().is_relative_to(project.resolve()), 'Unsafe archive member'
        z.extractall(project)
else:
    assert (project / 'experiments/diagnostic_v2/request_set.lock.json').is_file(), 'Unrelated directory'
PY
"$task_python" "$task_project/cluster/csu_result_audit.py" "$task_project"
