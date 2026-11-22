"""Versioned local eight-week research capsule; excludes all language-model weights."""
import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256
from evaluation.contact_paper_package import archive_paths as previous_paths, verify

NAME="eight_week_completion_20261110"
ARCHIVE=ROOT/"deliverables"/(NAME+".zip")


def archive_paths():
    files=set(previous_paths())
    def add(name):
        p=(ROOT/name).resolve()
        assert p.is_relative_to(ROOT) and p.is_file(),str(p)
        assert p.stat().st_size<200_000_000,"Unexpected large member: "+str(p)
        files.add(p)
    def tree(name, suffixes):
        for p in (ROOT/name).rglob("*"):
            if p.is_file() and p.suffix in suffixes and "__pycache__" not in p.parts:
                add(p)
    for folder in ("experiments/original_tasks_20261110","experiments/week8_completion_20261110",
                   "review/original_tasks_20261110","review/week8_completion_20261110"):
        tree(folder,{".json",".jsonl",".txt",".zip",".jpg"})
    for folder in ("docs/"+NAME,"docs/heldout_representations_20261106","docs/offline_experiments_20261105"):
        tree(folder,{".md",".txt",".png",".pdf"})
    tree("experiments/heldout_representations_20261106",{".json",".jsonl",".npz",".csv"})
    tree("review/heldout_completion_20261106/audit",{".json",".jsonl"})
    tree("resources/original_tasks_20261110",{".json",".cif"})
    for n in ("offline_experiments_20261105","local_followup_20261107","local_completion_20261108","ai_followup_20261109"):
        add("deliverables/"+n+".zip")
    for n in ("evaluation/score_week8_completion_20261110.py","evaluation/week8_completion_20261110.py",
              "evaluation/replay_week8_completion_20261110.py","evaluation/eight_week_package_20261110.py",
              "evaluation/audit_week8_completion_20261110.py",
              "evaluation/review_pocket_evidence_20261110.py","evaluation/pocket_bounds_20261110.py",
              "evaluation/score_original_tasks_20261110.py","evaluation/replay_original_task_coordinates_20261110.py",
              "evaluation/score_heldout_representations_20261106.py","evaluation/audit_heldout_representations_20261106.py",
              "cluster/week8_cpu_20261110.py","cluster/original_tasks_20261110.py",
              "docs/原方案补充实验_20261110.md","deliverables/contact_paper_20261109.manifest.json",
              "review/week1_20261023/summary.json","review/week1_ai_review_20261023/summary.json",
              "deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json"):
        add(n)
    core=ROOT/"experiments/paper_core_v2_20261026"
    lock=load(core/"experiment.lock.json")
    for n in lock["files"]:add(core/n)
    for key in ("code_sha256","inputs_sha256"):
        for n in lock[key]:add(n)
    release=ROOT/"review/release_completion_20261025/public_exports/filtered_final/payload"
    selected=[]
    for n in ("gate/candidates.jsonl","interface/cases.jsonl"):
        selected.extend(read_jsonl(ROOT/"review/original_tasks_20261110"/n))
    for r in selected:
        for s in r["source"].values():add(release/s["path"])
    unsupported={r["pair_id"] for r in read_jsonl(ROOT/"review/heldout_completion_20261106/audit/unsupported_questions.jsonl")}
    for r in read_jsonl(ROOT/"experiments/heldout_representations_20261106/structure_pairs.jsonl"):
        if r["pair_id"] in unsupported:
            for s in r["raw_states"].values():add(release/s["path"])
    # Include project-local import closure, without inspecting model packages or private home files.
    checked=set();todo=[p for p in files if p.suffix==".py"]
    while todo:
        p=todo.pop()
        if p in checked:continue
        checked.add(p)
        for node in ast.walk(ast.parse(p.read_text(encoding="utf8"))):
            mods=[]
            if isinstance(node,ast.ImportFrom):
                base=list(p.relative_to(ROOT).parts[:-node.level]) if node.level else []
                base+=node.module.split(".") if node.module else []
                mods=[base,*[base+a.name.split(".") for a in node.names]]
            elif isinstance(node,ast.Import):mods=[a.name.split(".") for a in node.names]
            for m in mods:
                if m and m[0] in ("evaluation","conformation_grounding","cluster"):
                    dep=ROOT.joinpath(*m).with_suffix(".py")
                    if dep.is_file() and dep not in checked:add(dep);todo.append(dep)
    return sorted(files)


def build(path):
    tmp=path.with_suffix(".tmp.zip");manifest={}
    with ZipFile(tmp,"w") as z:
        for p in archive_paths():
            name=p.relative_to(ROOT).as_posix();body=p.read_bytes()
            manifest[name]=hashlib.sha256(body).hexdigest()
            z.writestr(ZipInfo(name,(2026,11,10,0,0,0)),body,compress_type=ZIP_DEFLATED)
        z.writestr(ZipInfo("MANIFEST.sha256.json",(2026,11,10,0,0,0)),json.dumps(manifest,indent=2),compress_type=ZIP_DEFLATED)
    verify(tmp);tmp.replace(path)
    print(json.dumps(dict(files=len(manifest),bytes=path.stat().st_size,sha256=sha256(path))),flush=True)


def isolated(archive,report):
    members=verify(archive)
    with TemporaryDirectory(prefix="protein_week8_") as directory:
        work=Path(directory)
        with ZipFile(archive) as z:z.extractall(work)
        env={k:v for k,v in os.environ.items() if k.upper()!="PYTHONPATH"}
        env.update(PYTHONNOUSERSITE="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                   OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        commands=[
          ("evaluation.replay_contact_paper",["--report","previous_replay.json"]),
          ("evaluation.replay_week8_completion_20261110",["--full-pocket","--report","nov10_replay.json"]),
          ("evaluation.score_heldout_representations_20261106",["--input","experiments/heldout_representations_20261106","--output","new_probe_scores","--kind","all"]),
          ("evaluation.audit_heldout_representations_20261106",["--input","experiments/heldout_representations_20261106","--scored","new_probe_scores","--output","new_probe_audit"])]
        for module,args in commands:
            print("ISOLATED",module,flush=True)
            code="import os,runpy,sys;sys.path.insert(0,os.getcwd());runpy.run_module("+repr(module)+",run_name='__main__')"
            subprocess.run([sys.executable,"-I","-B","-c",code,*args],cwd=work,env=env,check=True)
        probe_audit=load(work/"new_probe_audit/summary.json")
        result=dict(archive=archive.name,bytes=archive.stat().st_size,sha256=sha256(archive),verified_files=members,
                    previous_replay=load(work/"previous_replay.json"),nov10_replay=load(work/"nov10_replay.json"),
                    saved_probe_audit=probe_audit,language_model_inference_rerun=False,new_training_performed=False)
        dump(report,result)
    print("Isolated replay passed",result["sha256"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["build","verify","isolated"])
    p.add_argument("--archive",type=Path,default=ARCHIVE)
    p.add_argument("--report",type=Path,default=ROOT/"deliverables"/(NAME+".manifest.json"))
    a=p.parse_args()
    if a.action=="build":build(a.archive)
    elif a.action=="isolated":isolated(a.archive,a.report)
    else:print("Verified members",verify(a.archive))
