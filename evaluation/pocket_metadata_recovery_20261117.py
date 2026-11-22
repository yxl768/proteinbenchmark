"""Requery the15 missing RCSB metadata entries behind57 unresolved source pairs."""
from conformation_grounding.io import ROOT,load,dump,sha256
from evaluation import md_reaudit_pockets_20261114 as parent
from evaluation.pocket_family_blind_20261115 import freeze
EXP=ROOT/'experiments/pocket_metadata_recovery_20261117'
OUT=ROOT/'review/pocket_metadata_recovery_20261117'
def main():
    entries={};files={}
    for p in (parent.RES/'metadata').glob('*.json'):
        if p.name.endswith('.source.json'):continue
        entries.update({e['rcsb_id']:e for e in load(p)['data']['entries'] if e});files[p.relative_to(ROOT).as_posix()]=sha256(p)
    sample=ROOT/'experiments/md_reaudit_20261114/apobind_expansion/source_pair_sample.json'
    missing=[r for r in load(sample) if r['apo'] not in entries or r['holo'] not in entries]
    ids=sorted({r[k] for r in missing for k in ['apo','holo'] if r[k] not in entries})
    assert len(missing)==57 and len(ids)==15
    freeze(EXP/'protocol.json',dict(date='2026-11-17',scope='Retry all missing original RCSB metadata in the archived full APObind expansion; no new species, structure replacement, label or threshold change.',source_sample_sha256=sha256(sample),source_metadata_sha256=files,missing_entries=ids,source_pairs=57,script_sha256=sha256(__file__)))
    freeze(EXP/'pairs.json',missing)
    parent.RES=ROOT/'resources/pocket_metadata_recovery_20261117'
    try:
        got=parent.metadata_batch(ids);recovered={e['rcsb_id']:e for e in got if e};error=None
    except Exception as exc:recovered={};error=type(exc).__name__+':'+str(exc)
    report=dict(attempt_complete=True,missing_entries=ids,recovered_entries=sorted(recovered),still_unavailable=[p for p in ids if p not in recovered],network_error=error,
        source_pairs=57,new_usable_pairs=sum(all(r[k] in entries or r[k] in recovered for k in ['apo','holo']) for r in missing),model_generations=0)
    dump(OUT/'summary.json',report);print(report,flush=True)
if __name__=='__main__':main()
