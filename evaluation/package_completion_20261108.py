"""Build the local reviewer ZIP and actually run it from an isolated empty directory."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from conformation_grounding.io import ROOT, dump, load, sha256

EXP = "experiments/local_completion_20261108"
REV = "review/local_completion_20261108"
DOC = "docs/local_completion_20261108"
DEST = ROOT/"deliverables/local_completion_20261108.zip"

RUNNER = '''"""Rebuild and compare the numerical outputs using only files in this archive."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys

base = Path(__file__).resolve().parent
for name, expected in json.loads((base/"files.sha256.json").read_bytes())["files"].items():
    if hashlib.sha256((base/name).read_bytes()).hexdigest() != expected:
        raise ValueError("Checksum mismatch: "+name)
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
sys.path.insert(0,str(base))
import numpy as np
from evaluation.local_completion_replay import replay

def same(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and set(a)==set(b) and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return isinstance(b,(int,float)) and math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
    return a==b

output=base/"replayed"
original=base/"review/local_completion_20261108"
stats=replay(base/"experiments/local_completion_20261108",output)
if not same(stats,json.loads((original/"summary.json").read_bytes())):
    raise ValueError("Summary differs")
for name in ("native_predictions_private.jsonl","boundary_results_private.jsonl","pair_and_block_means.jsonl"):
    def records(path):
        return [json.loads(s) for s in path.read_bytes().splitlines()]
    if not same(records(original/name),records(output/name)):
        raise ValueError("Row-level comparison differs: "+name)
with np.load(output/"native_heads.npz") as a, np.load(original/"native_heads.npz") as b:
    if set(a)!=set(b) or not all(np.allclose(a[k],b[k],rtol=1e-8,atol=1e-10) for k in a):
        raise ValueError("Refitted readout parameters differ")
print("Verified summary, individual results, pair and group means, and all fitted readouts.")
'''


def formatted(obj):
    return (json.dumps(obj,ensure_ascii=False,indent=2)+"\n").encode()


def build():
    inputs = ["protocol.json","boundary_protocol.json","native_probe/encoding.json","native_probe/eligibility.jsonl",
              "native_probe/features.npz","native_probe/samples.jsonl","native_probe/sources.json","response_sources.json",
              "original_decoded_private.jsonl","qa_and_probes_private.jsonl","geometry_observations.jsonl",
              "boundary/questions_private.jsonl","boundary/decoded_private.jsonl","boundary/inventory.jsonl",
              "boundary/pair_sources.jsonl","boundary/source.json","boundary/selection.lock.json",
              "boundary/routing_evaluator_only.jsonl"]
    reports = ["summary.json","native_heads.npz","native_predictions_private.jsonl","boundary_results_private.jsonl",
               "pair_and_block_means.jsonl","boundary_coordinate_audit.json","probe_and_score_audit.json",
               "human_review_blind.md","human_review_key_private.json","geometry/metrics.json","regression.json"]
    modules = ["conformation_grounding/__init__.py","conformation_grounding/io.py","conformation_grounding/probe_controls.py",
               "evaluation/__init__.py","evaluation/offline_representation.py","evaluation/local_completion_replay.py"]
    # Include extraction and plotting sources as provenance. They run in the full workspace.
    modules += ["evaluation/"+n+".py" for n in ("local_native_probe","local_candidate_followup","local_boundary_verify",
                "local_completion_inputs","local_completion_audit","plot_local_completion","package_completion_20261108")]
    names = [EXP+"/"+n for n in inputs] + [REV+"/"+n for n in reports] + modules
    names += [DOC+"/"+n for n in ("REPORT.md","DATA_CARD.md","REPRODUCE.md","contact_diagnostics.png","contact_diagnostics.svg")]
    objects={n:(ROOT/n).read_bytes() for n in names}
    objects[EXP+"/replay_inputs.lock.json"]=formatted({"files":{n:sha256(ROOT/EXP/n) for n in inputs}})
    objects["replay.py"]=RUNNER.encode()
    objects["README.txt"]=(
        "内部实验复算包。解压后使用 Python 3.12 与 NumPy 1.26.4 运行 python -I -B replay.py。\n"
        "数表重建和校验无需网络、权重或完整结构库。报告入口为 docs/local_completion_20261108/REPORT.md。\n"
        "包中含评测真值和揭盲表。模型可见输入另存于同批交付的 boundary_inputs_20261108.zip。\n"
        "历史实验与原始数据链接在完整项目内可用。\n").encode()
    objects["files.sha256.json"]=formatted({"files":{n:hashlib.sha256(body).hexdigest() for n,body in sorted(objects.items())}})
    tmp=DEST.with_suffix(".tmp.zip")
    with ZipFile(tmp,"w") as z:
        for name,body in sorted(objects.items()):
            info=ZipInfo(name,date_time=(2026,11,8,0,0,0))
            info.compress_type=ZIP_DEFLATED
            z.writestr(info,body)
    with TemporaryDirectory(prefix="pb_clean_replay_") as staging:
        extracted=Path(staging)
        with ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise ValueError("Damaged review archive")
            z.extractall(extracted)
        result=subprocess.run([sys.executable,"-I","-B",str(extracted/"replay.py")],cwd=extracted,
                              capture_output=True,text=True,check=True,env={**os.environ,"PYTHONPATH":""})
        verified=result.stdout.strip()
    tmp.replace(DEST)
    input_zip=ROOT/"deliverables/boundary_inputs_20261108.zip"
    checked=load(ROOT/REV/"boundary_coordinate_audit.json")
    if sha256(input_zip)!=checked["model_input_archive_sha256"]:
        raise ValueError("Model-visible archive changed")
    receipt={"review_zip":DEST.name,"bytes":DEST.stat().st_size,"sha256":sha256(DEST),
             "input_only_zip":input_zip.name,"input_only_bytes":input_zip.stat().st_size,"input_only_sha256":sha256(input_zip),
             "isolated_replay":verified,"new_GPU_hours":0,"paid_API_calls":0,"uploaded_bytes":0,
             "summary_sha256":sha256(ROOT/REV/"summary.json"),"human_cases_completed":0}
    dump(ROOT/REV/"package_receipt.json",receipt)
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    build()
