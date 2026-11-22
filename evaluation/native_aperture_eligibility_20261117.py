"""Test all eight existing aperture questions against the real native input contract."""
from collections import Counter
import json
import gemmi
from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT,load,dump,sha256
from evaluation.pocket_family_blind_20261115 import freeze

EXP=ROOT/'experiments/native_aperture_eligibility_20261117'
OUT=ROOT/'review/native_aperture_eligibility_20261117'
BACKBONE=('N','CA','C','O')

def main():
    p=ROOT/'experiments/aperture512_20261116/questions_private.json'
    qs=load(p)
    freeze(EXP/'protocol.json',dict(source_sha256=sha256(p),questions=[q['question_id'] for q in qs],script_sha256=sha256(__file__),
        input='Full experimental target chain, exact chemical sequence and author-to-label identity, single deposited model, 1..2046 residues; one unambiguous occupancy-one N/CA/C/O at every residue in both states. No shortening, imputation or substituting another chain. Necessary condition even if partners were to be included.',
        consequence='If either source chain fails do not generate native QA for that question. Audit all eight, including failures. The target-chain check alone is not an audit of full multichain assembly.'))
    assert len(qs)==len(set(q['question_id'] for q in qs))==8
    cache={};rows=[]
    for q in qs:
        sides={}
        for k,st in q['source_states'].items():
            path=ROOT/st['path'];label=st['label_chain'];key=(st['sha256'],label)
            assert sha256(path)==st['sha256']
            if key not in cache:
                a=gemmi.read_structure(str(path));s=geo.read_cif(path)
                sequence=''.join(gemmi.find_tabulated_residue(res).one_letter_code for res in s['sequences'][label])
                assert sequence==q['sequence'] and len(sequence)+2<=2048 and len(a)==1
                issues=[]
                for i in range(1,len(sequence)+1):
                    for n in BACKBONE:
                        try:
                            r=geo.atom(s,label,i,n);assert r['auth_chain']==st['author_chain']
                        except ValueError as e:
                            aa=s['chains'].get(label,{}).get(i,{}).get(n,[])
                            reason=('missing' if not aa else 'multiple_records' if len(aa)>1 else str(e))
                            issues.append(dict(position=i,atom=n,reason=reason))
                cache[key]=dict(pdb=st['pdb_id'],label=label,author=st['author_chain'],sha256=st['sha256'],residues=len(sequence),atoms_required=4*len(sequence),atom_defects=len(issues),affected_residues=len({v['position'] for v in issues}),reasons=dict(Counter(i['reason'] for i in issues)),defects=issues,passed=not issues,sequence=sequence)
            assert cache[key]['sequence']==q['sequence']
            sides[k]={x:y for x,y in cache[key].items() if x not in ['defects','sequence']}
        rows.append(dict(question_id=q['question_id'],group=q['group'],states=sides,eligible=all(r['passed'] for r in sides.values())))
    summary=dict(questions=len(rows),passing_pairs=sum(r['eligible'] for r in rows),unique_chains=len(cache),passing_chains=sum(c['passed'] for c in cache.values()),rows=rows,model_calls=0,thresholds_unchanged=True)
    dump(OUT/'all_atom_defects.json',[{k:v for k,v in r.items() if k!='sequence'} for r in cache.values()])
    dump(OUT/'summary.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='rows'}))

if __name__=='__main__':main()
