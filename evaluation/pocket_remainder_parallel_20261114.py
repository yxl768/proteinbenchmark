"""Four CPU processes execute the exact AST of the frozen per-pair analysis.

Only scheduling and atomic checkpoint writing change. Existing results remain
ordered, each pair uses identical Monte Carlo points, and CCD cache writes lock.
"""
import ast,copy,hashlib,json,multiprocessing,os,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from evaluation import pocket_sequence_remainder_20261114 as original
from evaluation import cryptobench_alternates_20261113 as alt

OUT=original.OUT
EXP=original.EXP
KERNEL=None
MC=None
PROTOCOL=None

def kernel():
    tree=ast.parse((ROOT/'evaluation/pocket_sequence_remainder_20261114.py').read_text())
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    loop=next(n for n in main.body if isinstance(n,ast.For))
    assert len(loop.body)==6 and isinstance(loop.body[1],ast.Try)
    assert ast.unparse(loop.body[3])=='rows.append(row)'
    body=copy.deepcopy(loop.body[:3])
    digest=hashlib.sha256(ast.dump(ast.Module(body=body,type_ignores=[])).encode()).hexdigest()
    template=ast.parse('def evaluate_one(spec, mc, protocol):\n    ms = []\n    return row, ms\n').body[0]
    template.body=template.body[:1]+body+template.body[-1:]
    module=ast.fix_missing_locations(ast.Module(body=[template],type_ignores=[]))
    namespace=dict(vars(original));exec(compile(module,'<unchanged_frozen_per_pair_ast>','exec'),namespace)
    return namespace['evaluate_one'],digest

def initialize(lock):
    global KERNEL,MC,PROTOCOL
    PROTOCOL=load(EXP/'protocol.json')
    assert sha256(ROOT/'evaluation/pocket_sequence_remainder_20261114.py')==PROTOCOL['analysis_code_sha256']
    KERNEL,_=kernel()
    rng=np.random.default_rng(20261110);v=rng.uniform(-6,6,(70000,3));MC=v[(v*v).sum(1)<=36][:32768]
    fetch=alt.fetch
    def serialized_fetch(*args,**kwargs):
        with lock:return fetch(*args,**kwargs)
    alt.fetch=serialized_fetch

def run_one(spec):return KERNEL(spec,MC,PROTOCOL)

def atomic_jsonl(path,rows):
    tmp=path.with_suffix('.parallel.tmp');write_jsonl(tmp,rows);tmp.replace(path)

def main():
    started=time.monotonic();protocol,candidates=original.freeze()
    assert sha256(EXP/'protocol.json')=='29d51239d4f99bb7dcf398bad97cf5db6aa9f47fb42b65e699ba615e41a055ba'
    assert sha256(EXP/'candidates.json')=='2934a8e9ecd7f0989f428eb6699b91452145a9ae80ab5781d8202f9dfbe02149'
    receipt=EXP/'parallel_execution.json';assert not receipt.exists(),'A parallel attempt already exists'
    rows=read_jsonl(OUT/'cases.jsonl');measurements=read_jsonl(OUT/'sensitivity.jsonl')
    assert [r['sampling_sha256'] for r in rows]==[r['sampling_sha256'] for r in candidates[:len(rows)]]
    prior=len(rows);_,ast_sha=kernel();assert prior>=20
    backup=OUT/'sequential_prefix_before_parallel.zip';assert not backup.exists()
    with ZipFile(backup,'w',ZIP_DEFLATED) as z:
        for name in ('cases.jsonl','sensitivity.jsonl','selection_audit.json'):z.write(OUT/name,name)
    record=dict(time_utc=datetime.now(timezone.utc).isoformat(),entrypoint_sha256=sha256(__file__),
        original_entrypoint_sha256=protocol['analysis_code_sha256'],protocol_sha256=sha256(EXP/'protocol.json'),
        candidates_sha256=sha256(EXP/'candidates.json'),exact_original_per_pair_ast_sha256=ast_sha,
        preflight_source_sha256=sha256(ROOT/'evaluation/cryptobench_alternates_20261113.py'),
        geometry_source_sha256=sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py'),
        prior_prefix_candidates=prior,prior_prefix_archive_sha256=sha256(backup),workers=4,
        additional_candidates=len(candidates)-prior,verification_recomputations=20,mc_seed=20261110,
        scope='Operational scheduling only. Exact frozen per-pair AST extracted unchanged, candidate order and thresholds unchanged. No early stopping. Four CPU processes; CCD fetch serialized to avoid shared-cache write races.')
    dump(receipt,record)
    ctx=multiprocessing.get_context('spawn');lock=ctx.Lock()
    with ProcessPoolExecutor(max_workers=4,mp_context=ctx,initializer=initialize,initargs=(lock,)) as pool:
        verification=list(pool.map(run_one,candidates[:20],chunksize=1))
        for spec,(r,mm),expected in zip(candidates[:20],verification,rows[:20]):
            assert r==expected,'Parallel per-pair output differs from preserved sequential output'
            assert mm==[m for m in measurements if m['sampling_sha256']==spec['sampling_sha256']]
        dump(OUT/'parallel_equivalence_audit.json',dict(passed=True,exact_matches=20,execution_protocol_sha256=sha256(receipt)))
        for r,mm in pool.map(run_one,candidates[prior:],chunksize=1):
            assert r['sampling_sha256']==candidates[len(rows)]['sampling_sha256']
            rows.append(r);measurements.extend(mm)
            if len(rows)%40==0 or len(rows)==len(candidates):
                atomic_jsonl(OUT/'cases.jsonl',rows);atomic_jsonl(OUT/'sensitivity.jsonl',measurements)
                dump(OUT/'parallel_progress.json',dict(screened=len(rows),expected=len(candidates),elapsed_seconds=time.monotonic()-started,
                    positives=sum(r['classification']!='evidence_insufficient' for r in rows)))
                print('PARALLEL_REMAINDER',len(rows),'/',len(candidates),flush=True)
    summary=dict(candidates=len(candidates),screened=len(rows),complete=len(rows)==len(candidates),sampling_keys=13,
        strict_relative_labels=sum(r['classification']!='evidence_insufficient' for r in rows),conditions=len(measurements),
        reasons=dict(Counter(r.get('reason','measured') for r in rows)),protocol_sha256=sha256(EXP/'protocol.json'),
        candidates_sha256=sha256(EXP/'candidates.json'),parallel_execution_protocol_sha256=sha256(receipt),
        operational_parallel_wall_seconds=time.monotonic()-started,verification_recomputations=20,unique_candidate_count_includes_recomputations=False)
    dump(OUT/'summary.json',summary);print(summary,flush=True)

if __name__=='__main__':main()
