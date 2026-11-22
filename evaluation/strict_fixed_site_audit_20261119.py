"""Quality-only self references and unchanged-grid equivalence for fixed-site work."""
import argparse
from collections import Counter
import json
import numpy as np
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from evaluation.strict_fixed_site_20261119 import EXP,OUT,variants,nominate,attempt,original
from evaluation.pocket_family_blind_20261115 import freeze


def prepare():
    previous=ROOT/'review/strict_resolution_remaining_20261118/geometry_cases.jsonl'
    control,=[r['candidate'] for r in read_jsonl(previous) if set([r['candidate']['apo'],r['candidate']['holo']])=={'207L','1LZ4'}]
    instances=nominate(control);assert len(instances)==1
    control=dict(control,ligand_instance=instances[0])
    freeze(EXP/'quality_audit_protocol.json',dict(
        candidates_sha256=sha256(EXP/'candidates.json'),control_source_sha256=sha256(previous),
        implementation_sha256=sha256(__file__),
        self_references='Every unique reference chain and explicit instance from the already frozen82sites. A self-pair is quality-only, never a new protein pair, family, stable control or model question. The unchanged preflight aperture margin must fail for a self-pair; retain only locally atom-complete references for separately frozen future discovery.',
        control='207L/1LZ4 is a previously geometric-positive but chemically disqualified source. Run original and derived examine independently with the same frozen MonteCarlo points; require exact equality of all rows and parameter measurements. No model test or eligible positive is created.'))
    freeze(EXP/'grid_equivalence_control.json',control)


def references():
    pf,_,_=variants();limits=load(EXP/'protocol.json')['resource_limits']
    unique={}
    for r in load(EXP/'candidates.json'):
        site=r['ligand_instance'];key=(r['holo'],r['holo_chain'],site['auth_chain'],site['label_asym_id'],site['auth_seq_id'],site['insertion_code'],site['CCD'])
        unique.setdefault(key,r)
    records=[];passed=[]
    for r in sorted(unique.values(),key=lambda r:r['site_sampling_sha256']):
        value=attempt(pf,dict(r,apo=r['holo'],apo_chain=r['holo_chain']),limits)
        result=value.get('result',{})
        ok=result.get('reason')=='aperture_below_frozen_margin'
        assembly_sizes={}
        if ok:
            state=original.state(r['holo'],r['holo_chain'])
            assembly_sizes={name:len(xyz) for name,(xyz,_) in original.core.obstructions(state).items()}
            ok=all(n<=limits['max_assembly_heavy_atoms'] for n in assembly_sizes.values())
            if ok:passed.append(r)
        reason='complete_reference' if ok else ('assembly_resource_limit' if assembly_sizes else result.get('reason',value.get('reason')))
        records.append(dict(candidate=r,passed=ok,reason=reason,preflight=value,assembly_heavy_atoms=assembly_sizes))
    write_jsonl(OUT/'self_reference_quality.jsonl',records)
    freeze(EXP/'complete_references.json',passed)
    result=dict(quality_only_references=len(records),complete_references=len(passed),
        accession_counts=dict(Counter(r['uniprot_id'] for r in passed)),reasons=dict(Counter(r['reason'] for r in records)),
        new_physical_pairs=0,new_families=0,new_questions=0)
    dump(OUT/'self_reference_summary.json',result);print(json.dumps(result),flush=True)


def grid_control():
    r=load(EXP/'grid_equivalence_control.json');_,derived,_=variants()
    rng=np.random.default_rng(20261110);v=rng.uniform(-6,6,(70000,3));mc=v[(v*v).sum(1)<=36][:32768]
    a,am=original.examine(r,mc);b,bm=derived(r,mc)
    assert a==b and am==bm
    assert a['classification']!='evidence_insufficient' and am
    dump(OUT/'grid_equivalence_original.json',dict(row=a,measurements=am))
    dump(OUT/'grid_equivalence_derived.json',dict(row=b,measurements=bm))
    result=dict(passed=True,exact_rows=True,exact_measurements=True,conditions=len(am),
        original_file_sha256=sha256(OUT/'grid_equivalence_original.json'),
        derived_file_sha256=sha256(OUT/'grid_equivalence_derived.json'),
        control_classification=a['classification'],eligible_science=False,reason='Previously disqualified covalent chemistry; code-equivalence control only')
    dump(OUT/'grid_equivalence_summary.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['prepare','references','grid_control']);a=p.parse_args()
    assert sha256(ROOT/'evaluation/strict_fixed_site_20261119.py')==load(EXP/'protocol.json')['script_sha256']
    if a.step!='prepare':assert sha256(__file__)==load(EXP/'quality_audit_protocol.json')['implementation_sha256']
    {'prepare':prepare,'references':references,'grid_control':grid_control}[a.step]()
