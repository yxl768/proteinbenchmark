"""Independently measure all observed interface changes for the digestive-protein census."""
from collections import Counter
from functools import lru_cache
from unittest.mock import patch

from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT, dump, read_jsonl, sha256, write_jsonl
from evaluation import native_digestive_partners_20261122 as source
from evaluation import native_partial_geometry_20261121 as observed
from evaluation.pocket_family_blind_20261115 import freeze


NAME='native_digestive_observed_20261122'
EXP,OUT=(ROOT/d/NAME for d in ('experiments','review'))


def run():
    sf,pf=(source.OUT/f for f in ('states.jsonl','pair_audit.jsonl'))
    freeze(EXP/'protocol.json',dict(implementation=sha256(__file__),states_sha256=sha256(sf),pairs_sha256=sha256(pf),
        inherited_protocol=sha256(observed.EXP/'protocol.json'),geometry=sha256(observed.geometry.__file__),
        scope='All exact-construct digestive census pairs. Use every common observed C-alpha and assembly operation, two independent distance implementations, the same 7/9 A gain/loss and 80% shared-position rules. Explicitly verify missing N/CA/C/O; retain full native admissibility as its own condition.'))
    states={};witnesses=[]
    for row in read_jsonl(sf):
        p=row['pdb'];path=ROOT/row['path'];assert sha256(path)==row['sha256']
        entry=dict(pdb=p,path=row['path'],sha256=row['sha256'],qualified_native_state=row['passed']);witnesses.append(entry)
        try:
            st=observed.geometry.state(path,max_chains=12)
            assert len({c['sequence'] for c in st['chains']})==2,'missing_partner'
        except (ValueError,AssertionError,KeyError,RuntimeError) as e:entry['reason']=str(e);continue
        entry['atom_table_check']=observed.atom_witnesses(path,st);states[p]=st
    write_jsonl(OUT/'observed_atoms.jsonl',witnesses)
    rows=[];qs=[]
    with patch.object(geo,'read_cif',lru_cache(maxsize=4)(geo.read_cif)):
        for r in read_jsonl(pf):
            a,b=r['A'],r['B'];v=dict(A=a,B=b,system=r['system'],qualified_native_pair=r['changed'],changed=False);rows.append(v)
            if a not in states or b not in states:v['reason']='state_geometry_or_stoichiometry';continue
            try:case=observed.geometry.make_pair(dict(reference=a,name=r['system']),b,states[a],states[b])
            except (ValueError,AssertionError,KeyError,RuntimeError) as err:v['reason']=str(err);continue
            v.update(changed=True,counts=dict(Counter(q['change'] for q in case['questions'])))
            qs.extend(case['questions'])
    write_jsonl(OUT/'pair_geometry.jsonl',rows);write_jsonl(OUT/'observed_contact_questions.jsonl',qs)
    result=dict(pairs=len(rows),structures=len(witnesses),observed_changed=sum(r['changed'] for r in rows),
        full_native_changed=sum(r['qualified_native_pair'] for r in rows),questions=len(qs),
        reasons=dict(Counter(r.get('reason','changed') for r in rows)),results_sha256={f:sha256(OUT/f) for f in ('observed_atoms.jsonl','pair_geometry.jsonl','observed_contact_questions.jsonl')})
    dump(OUT/'summary.json',result);print('DIGESTIVE_OBSERVED',result,flush=True)


if __name__=='__main__':run()
