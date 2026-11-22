"""Create or verify the local research capsule, including source CIFs but no model weights."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from conformation_grounding.io import ROOT, load, read_jsonl, sha256


DAY='contact_paper_20261109'
DATA=ROOT/'review'/DAY
DOC=ROOT/'docs'/DAY
TASKS=ROOT/'review/release_completion_20261025/public_exports/filtered_final/payload/tasks'
ARCHIVE=ROOT/'deliverables'/(DAY+'.zip')


def archive_paths():
    files=set()
    def include(name):
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError('Missing capsule member '+str(name))
        files.add(path)
    for f in DOC.iterdir():
        if f.is_file():
            include(f)
    for e in (ROOT/'experiments'/DAY).glob('*.json'):
        include(e)
    for f in DATA.rglob('*'):
        if f.is_file() and (f.suffix in {'.json','.jsonl','.npz','.zip'} or f.name=='accounting.txt'):
            include(f)
    modules = ['conformation_grounding/__init__.py','conformation_grounding/io.py','conformation_grounding/week2_pocket.py',
               'conformation_grounding/release_task_recompute.py','conformation_grounding/evaluate.py','conformation_grounding/run.py',
               'conformation_grounding/baselines.py','conformation_grounding/prompts.py','conformation_grounding/week3.py',
               'conformation_grounding/week3_strong_20261029.py','conformation_grounding/extension_runner_20261027.py',
               'conformation_grounding/device_audit_20261029.py','conformation_grounding/tool_backend.py',
               'evaluation/pocket_access_20261109.py','evaluation/pocket_assembly_20261109.py','evaluation/interface_maps_20261109.py',
               'evaluation/auxiliary_reconstruction_20261109.py','evaluation/contact_paper_figure.py',
               'evaluation/pocket_target_assemblies.py','evaluation/contact_tool_review.py','evaluation/interface_development_20261109.py',
               'evaluation/score_contact_tools_20261109.py','evaluation/contact_paper_package.py','evaluation/replay_contact_paper.py',
               'cluster/heldout_tools_20261109.py','cluster/heldout_cpu_20261109.py','cluster/heldout_cpu_compat_20261109.py',
               'cluster/continue_strong_20261107.py','data_manifest/upstream/cryptobench.json','data_manifest/pilot_manifest.jsonl',
               'review/week2_20261025/pocket/candidate_decisions.jsonl','experiments/paper_core_v2_20261026/auxiliary_cases_evaluator_only.jsonl',
               'experiments/local_followup_20261107/matched_qa/matched_questions_private.jsonl',
               'experiments/local_followup_20261107/matched_qa/results.lock.json',
               'deliverables/heldout_cpu_20261109.pyz','deliverables/heldout_tools_20261109.pyz',
               'resources/esm3_encoder/staging.json','resources/esm3_decoder/staging.json',
               'resources/qwen35_27b_20261027/tokenizer.json','resources/qwen35_27b_20261027/chat_template.jinja',
               'resources/qwen35_27b_20261027/LICENSE','resources/qwen35_27b_20261027/README.md']
    for f in modules:
        include(f)
    include(TASKS/'pairs.jsonl')
    for f in (TASKS/'licenses').glob('*'):
        if f.is_file():
            include(f)
    direct=ROOT/'review/missing_runs_20261107/strong_heldout/runs/qwen35_27b_heldout_diagnostic'
    for f in ('responses.jsonl','run_config.json','completion.json','preflight.json','runtime.json'):
        include(direct/f)
    for rel in ('formal_coordinates_20261029_v3','native_evaluation_20261027'):
        for f in ('requests.jsonl','packet.lock.json'):
            include(ROOT/'deliverables'/rel/f)
    formal=ROOT/'review/formal_heldout_scored_20261029'
    name='qwen35_9b_heldout_coordinates_20261027'
    include(formal/'scored'/name/'metrics.json')
    for run in [formal/'runs'/name,*(ROOT/'review/missing_runs_20261107/native_heldout/runs').glob('prot2chat_heldout_*')]:
        for f in ('responses.jsonl','run_config.json','completion.json','preflight.json','runtime.json'):
            include(run/f)
    for name in ('strong_evaluation_20261027','week3_strong_20261029'):
        path=ROOT/'deliverables'/name
        for rel in ['packet.lock.json',*load(path/'packet.lock.json')['files']]:
            include(path/rel)
    for r in read_jsonl(DATA/'pocket/pairs.jsonl'):
        for s in r['sources'].values():
            include(s['path'])
    for r in load(DATA/'representation/inputs.json').values():
        include(TASKS/r['raw_path'])
    include(TASKS.parent/'contact/manifest.jsonl')
    include(ROOT/'experiments/paper_core_v2_20261026/admission_index.jsonl')
    for r in read_jsonl(DATA/'interface_development/candidate_review.jsonl'):
        if r.get('reason') not in ('overlap_with_preexisting_interface_pool','same_deposit'):
            for s in r['states'].values():
                include(TASKS.parent/s['path'])
    for rel in ['docs/ai_followup_20261109/REPORT.md','docs/local_completion_20261108/REPORT.md',
                'docs/local_followup_20261107/REPORT.md','docs/heldout_representations_20261106/REPORT.md',
                'docs/paper_progress_20261031/REPORT.md','docs/publication_candidate/source_rights.md',
                'docs/publication_candidate/DATA_CARD.md','docs/week1/literature_register.json','docs/offline_experiments_20261105/REPORT.md',
                'review/cpu_paper_progress_20261031/summary.json',
                'experiments/paper_core_v2_20261026/protocol.json','experiments/paper_core_v2_20261026/experiment.lock.json',
                '同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md',
                'deliverables/protein_conformation_geometry_public_20261026.manifest.json','review/local_completion_20261108/geometry/metrics.json',
                'review/missing_runs_20261107/status.json',
                'review/missing_runs_20261107/heldout_summary.json','review/missing_runs_20261107/strong_development_review.json',
                'review/ai_followup_20261109/ai_review.json','review/ai_followup_20261109/qwen_summary.json',
                'review/prot2chat_diagnostics_20261108/REPORT.md','review/week2_20261025/pocket/report.md',
                'review/release_completion_20261025/acceptance_final_20261026/acceptance_report.md']:
        include(rel)
    # Resolve project-local imports used by the official model loaders and the scoring adapters.
    checked=set()
    todo=[f for f in files if f.suffix=='.py' and f.relative_to(ROOT).parts[0] in ('evaluation','conformation_grounding','cluster')]
    while todo:
        f=todo.pop()
        if f in checked:
            continue
        checked.add(f)
        for node in ast.walk(ast.parse(f.read_text(encoding='utf8'))):
            mods=[]
            if isinstance(node,ast.ImportFrom):
                base=(list(f.relative_to(ROOT).parts[:-node.level]) if node.level else [])
                base+=node.module.split('.') if node.module else []
                mods=[base,*[base+a.name.split('.') for a in node.names]]
            elif isinstance(node,ast.Import):
                mods=[a.name.split('.') for a in node.names]
            for m in mods:
                if m and m[0] in ('evaluation','conformation_grounding','cluster'):
                    dep=ROOT.joinpath(*m).with_suffix('.py')
                    if dep.is_file() and dep not in checked:
                        include(dep)
                        todo.append(dep)
    return sorted(files)


def verify(path):
    with ZipFile(path) as z:
        names=z.namelist()
        if any(PurePosixPath(n).is_absolute() or '..' in PurePosixPath(n).parts or '\\' in n or ':' in n for n in names):
            raise ValueError('Unsafe archive member')
        sources=json.loads(z.read('MANIFEST.sha256.json'))
        if len(names)!=len(set(names)) or set(names)!=set(sources)|{'MANIFEST.sha256.json'}:
            raise ValueError('Incorrect capsule file list')
        for name,expected in sources.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=expected:
                raise ValueError('Capsule member differs: '+name)
    return len(sources)


def build(path):
    sources={}
    tmp=path.with_suffix('.tmp.zip')
    with ZipFile(tmp,'w') as z:
        for f in archive_paths():
            name=f.relative_to(ROOT).as_posix()
            body=f.read_bytes()
            sources[name]=hashlib.sha256(body).hexdigest()
            z.writestr(ZipInfo(name,(2026,11,9,0,0,0)),body,compress_type=ZIP_DEFLATED)
        z.writestr(ZipInfo('MANIFEST.sha256.json',(2026,11,9,0,0,0)),json.dumps(sources,indent=2),compress_type=ZIP_DEFLATED)
    verify(tmp)
    tmp.replace(path)
    print('Verified',len(sources),'members;',path.stat().st_size,'bytes;',sha256(path))


def isolated(archive,report):
    members=verify(archive)
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        with ZipFile(archive) as z:
            z.extractall(work)
        result=work/'replay-report.json'
        # A new interpreter, with only the extracted project as its import root.
        code="import os,runpy,sys;sys.path.insert(0,os.getcwd());runpy.run_module('evaluation.replay_contact_paper',run_name='__main__')"
        env={k:v for k,v in os.environ.items() if k.upper()!='PYTHONPATH'}
        env.update(PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        subprocess.run([sys.executable,'-I','-B','-c',code,'--report',str(result)],cwd=work,env=env,check=True)
        checked=dict(archive=archive.name,bytes=archive.stat().st_size,sha256=sha256(archive),
                     verified_files=members,isolated_replay=load(result))
    if report:
        report.parent.mkdir(parents=True,exist_ok=True)
        report.write_text(json.dumps(checked,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('Verified isolated replay',checked['sha256'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['build','verify','isolated'])
    p.add_argument('--archive',type=Path,default=ARCHIVE)
    p.add_argument('--report',type=Path)
    a=p.parse_args()
    if a.action=='build':
        build(a.archive)
    elif a.action=='isolated':
        isolated(a.archive,a.report)
    else:
        print('Verified members:',verify(a.archive))
