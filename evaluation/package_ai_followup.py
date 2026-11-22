"""Build the compact evaluator package and run its NumPy-only replay in an empty directory."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256
from evaluation.replay_ai_followup import CPU, EXP, FULL, NATIVE, OLD, QWEN, REV


DOCS = Path("docs/ai_followup_20261109")
ZIP = ROOT/"deliverables/ai_followup_20261109.zip"


def selected_files():
    paths = {CPU,OLD/"human_review_blind.md",OLD/"human_review_key_private.json",OLD/"native_heads.npz",*QWEN.values()}
    for folder,pattern in ((EXP,"*.json"),(REV,"*.json*"),(REV/"choice_threads4","*.json*"),(DOCS,"*.md"),
                           (EXP/"fragments","*.json*"),(EXP/"fragments/pairs","*")):
        paths.update(p.relative_to(ROOT) for p in (ROOT/folder).glob(pattern) if p.is_file() and p.name!="package_receipt.json")
    scripts = ("ai_review_qwen","ai_probe_transfer","ai_esm3_fragments","ai_score_fragments","ai_prot2chat_choice",
               "ai_score_choice","ai_choice_precision_check","replay_ai_followup","package_ai_followup")
    paths.update(Path("evaluation")/(s+".py") for s in scripts)
    for r in load(ROOT/REV/"probe_sources.json")["transport"]:
        paths.update((Path(r["pdb_path"]), NATIVE/"cache"/(r["pdb_sha256"]+".npz")))
    for r in read_jsonl(ROOT/EXP/"fragments/selection.jsonl"):
        if r["cohort"]=="anchor":
            paths.add(FULL/(hashlib.sha256(r["pair_id"].encode()).hexdigest()[:20]+".npz"))
    return sorted(p.as_posix() for p in paths)


def build():
    files=selected_files()
    index={name:sha256(ROOT/name) for name in files}
    extra={"files.sha256.json":(json.dumps(index,indent=2)+"\n").encode()}
    def put(z,name,data):
        info=ZipInfo(name,date_time=(2026,11,9,0,0,0))
        info.compress_type=ZIP_DEFLATED
        z.writestr(info,data)
    temp=ZIP.with_suffix(".working.zip")
    with ZipFile(temp,"w") as z:
        for name in files:
            put(z,name,(ROOT/name).read_bytes())
        for name,data in extra.items():
            put(z,name,data)
    with TemporaryDirectory(prefix="pb_ai_review_") as td:
        with ZipFile(temp) as z:
            if z.testzip() is not None or set(z.namelist())!=set(files)|set(extra):
                raise ValueError("Corrupted evaluator archive")
            z.extractall(td)
        env=dict(os.environ, PYTHONNOUSERSITE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        result=subprocess.run([sys.executable,"-I","-B","evaluation/replay_ai_followup.py"],cwd=td,
                       env=env,capture_output=True,text=True,check=False)
        if result.returncode:
            raise RuntimeError("Isolated replay failed: "+result.stderr[-3000:])
        replay=json.loads(result.stdout)
    temp.replace(ZIP)
    receipt=dict(artifact=ZIP.relative_to(ROOT).as_posix(),bytes=ZIP.stat().st_size,sha256=sha256(ZIP),members=len(files)+1,
                 isolated_replay=replay, python=sys.version.split()[0], new_gpu_hours=0, experiment_paid_api_calls=0,
                 uploaded_bytes=0, reviewer="AI (Codex)", review_complete=6, human_signatures=0)
    dump(ROOT/REV/"package_receipt.json",receipt)
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=="__main__":
    build()
