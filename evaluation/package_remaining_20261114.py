"""Build a provenance-checked supplement; model weights and negative PDB mirrors excluded."""
import argparse,hashlib,json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from conformation_grounding.io import ROOT,load,dump,sha256

def main(snapshot,source_archive,out):
    snapshot=snapshot.resolve();source_archive=source_archive.resolve();out=out.resolve()
    receipt=load(snapshot/'transfer_receipt.json');assert sha256(source_archive)==receipt['sha256']
    e6=load(snapshot/'extended/e6_scored/summary.json');pocket=load(snapshot/'prefill_v2/scored/summary.json')
    strict=load(ROOT/'review/remaining_tasks_20261114/strict_pockets/summary.json');assert strict['passed']
    status=dict(strict_pocket_pairs=strict['strict_relative_pairs'],strict_pocket_families=strict['family_count'],original_sampling_keys=355,
        pocket_qa=dict(complete=pocket['complete'],answers=pocket['actual_responses'],expected=18),
        e6=dict(complete=e6['complete'],updates=e6['actual_optimizer_updates'],answers=e6['actual_generations'],expected_answers=2912),
        supplementary_qa=dict(complete=load(snapshot/'extended/remaining_scored/summary.json')['complete'],answers=664),
        atcase_qa=dict(complete=load(snapshot/'extended/atcase_scored/summary.json')['complete'],answers=80),
        native_multichain_llm=dict(complete=False,qualified_generations=0,reason='No verified complete-assembly encoder-to-LLM path and matching released checkpoint among audited candidates.'),
        source_snapshot=str(snapshot.relative_to(ROOT)),source_archive_sha256=receipt['sha256'])
    remainder=ROOT/'review/remaining_tasks_20261114/pocket_remainder/summary.json'
    if remainder.exists():status['exact_sequence_remainder']=load(remainder)
    else:
        cases=ROOT/'review/remaining_tasks_20261114/pocket_remainder/cases.jsonl'
        status['exact_sequence_remainder']=dict(complete=False,expected=10909,screened=sum(1 for line in cases.read_text().splitlines() if line.strip()) if cases.exists() else 0)
    files=set()
    def add_tree(p,exclude_zip=False):
        if p.is_file():files.add(p);return
        assert p.is_dir(),p
        for f in p.rglob('*'):
            if f.is_file() and '__pycache__' not in f.parts and f.suffix not in ('.pyc','.pt','.pth','.safetensors','.whl'):
                if not exclude_zip or f.suffix!='.zip':files.add(f)
    add_tree(ROOT/'docs/remaining_experiments_20261113')
    for folder in ('remaining_tasks_20261110','remaining_tasks_20261113','remaining_tasks_20261114','remaining_qa_20261111','atcase_qa_20261113','e6_adapter_20261111','pocket_qa_20261114','pocket_qa_chunked_20261114','pocket_qa_chunked_v2_20261114'):
        add_tree(ROOT/'experiments'/folder)
    for folder in ('remaining_tasks_20261113','remaining_tasks_20261114'):
        add_tree(ROOT/'review'/folder)
    add_tree(snapshot,exclude_zip=True);files.add(source_archive)
    files.add(ROOT/'review/cluster_execution_20261113/final_cluster_completion_20261114.png')
    # Keep the historical scores explicitly linked by the current report.
    for name in ('snapshot_0022','snapshot_extended_0104'):
        add_tree(ROOT/'review/cluster_execution_20261113'/name,exclude_zip=True)
    for folder in ('resources/remaining_tasks_20261113/native_llm_sources','resources/remaining_tasks_20261114/native_llm_sources','resources/remaining_tasks_20261113/ccd','resources/remaining_tasks_20261113/pocket_family_metadata'):
        add_tree(ROOT/folder)
    for name in ('2B03','3FVJ','7JJG','7JTC','7K1P'):
        for suffix in ('.cif','.cif.source.json'):files.add(ROOT/'resources/remaining_tasks_20261110/pockets'/(name+suffix))
    for folder,pattern in [('evaluation','*.py'),('cluster','*.py'),('tests','*2026111[34].py')]:
        for p in (ROOT/folder).glob(pattern):
            if '20261113' in p.name or '20261114' in p.name or p.name in ('e6_train_20261111.py','remaining_qa_20261111.py'):files.add(p)
    # Collect local Python import dependencies without executing them.
    import ast
    pending=list(files);scanned=set()
    while pending:
        p=pending.pop()
        if p.suffix!='.py' or p in scanned:continue
        scanned.add(p)
        try:tree=ast.parse(p.read_text(encoding='utf-8-sig'))
        except (UnicodeError,SyntaxError):continue
        modules=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.module:modules.append(node.module)
            if isinstance(node,ast.Import):modules.extend(a.name for a in node.names)
        for mod in modules:
            if mod.split('.')[0] not in ('evaluation','cluster','conformation_grounding'):continue
            stem=ROOT.joinpath(*mod.split('.'));dep=stem.with_suffix('.py')
            if not dep.exists():dep=stem/'__init__.py'
            if dep.exists() and dep not in files:files.add(dep);pending.append(dep)
            for parent in dep.parents:
                if parent==ROOT:break
                init=parent/'__init__.py'
                if init.exists():files.add(init)
    for name in ('pocket_qa_20261114.zip','pocket_qa_chunked_20261114.zip','pocket_qa_chunked_v2_20261114.zip','e6_four_arms_20261111.zip','remaining_qa_20261111.zip','atcase_qa_20261113.zip'):
        files.add(ROOT/'deliverables'/name)
    files.add(ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json')
    files.add(ROOT/'同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md')
    assert sha256(ROOT/'同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md')=='e337320e36460e75cf049ba05ec9ab85dd10e293063874336241b364787f3e2d'
    records=[]
    for p in sorted(files):
        assert p.is_file() and p.is_relative_to(ROOT),p
        records.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha256(p)))
    manifest=dict(status=status,files=records,scope='Supplement to the existing workspace and 20261110 deliverable; not a standalone complete historical mirror. Contains new code, frozen requests and local evaluator targets, audits, five positive mmCIF sources, current received raw-result archive and scores. Excludes model weights, bulk negative-structure downloads and most older artifacts; references to them require the prior workspace or source downloads.',
        prior_package=dict(path='deliverables/eight_week_completion_20261110.zip',sha256=sha256(ROOT/'deliverables/eight_week_completion_20261110.zip')),
        builder_sha256=sha256(__file__))
    out.parent.mkdir(parents=True,exist_ok=True)
    readme='''# 2026-11-14 实验补充包\n\n从 `docs/remaining_experiments_20261113/REPORT_20261114.md` 阅读分项结果及仍缺项目。`STATUS.json` 来自真实评分输出；原生多链 LLM 仍未完成。\n\n这是原工作区／11 月 10 日交付包的补充，不是完整历史镜像。目录保留工作区相对路径。模型权重、大批被排除的 PDB 和部分旧附件不在包内，按 `REPRODUCE.md`、冻结哈希与来源元数据获取。评测真值只用于本地评分，不能作为模型输入。\n\n`MANIFEST.json` 给出每个文件的 SHA-256 和大小。原始运行归档内还包含逐层回执，失败尝试单列，不剥离代码围栏或挑选最好种子。CPU 账单审计不把分配核时说成 GPU 时或实际进程 CPU 利用率。\n'''
    with ZipFile(out,'w',ZIP_DEFLATED) as z:
        for p in sorted(files):z.write(p,p.relative_to(ROOT).as_posix())
        z.writestr('SUPPLEMENT_README.md',readme)
        z.writestr('STATUS.json',json.dumps(status,ensure_ascii=False,indent=2))
        z.writestr('MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    with ZipFile(out) as z:
        assert len(z.namelist())==len(set(z.namelist()))==len(records)+3
        assert z.testzip() is None
        for r in records:
            b=z.read(r['path']);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']
    dump(out.with_suffix('.manifest.json'),manifest)
    dump(out.with_suffix('.receipt.json'),dict(bytes=out.stat().st_size,sha256=sha256(out),members=len(records)+3,all_member_hashes_verified=True,status=status))
    print(dict(archive=str(out),bytes=out.stat().st_size,members=len(records)+3,sha256=sha256(out)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('snapshot',type=Path);p.add_argument('source_archive',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();main(a.snapshot,a.source_archive,a.output)
