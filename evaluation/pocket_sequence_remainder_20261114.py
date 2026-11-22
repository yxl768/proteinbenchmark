"""Pre-frozen entire remaining exact-sequence pair list; unchanged strict geometry."""
from collections import defaultdict,Counter
from itertools import combinations
from urllib.error import URLError
import gemmi,numpy as np
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from evaluation.pocket_sequence_matched_20261113 import digest
from evaluation.cryptobench_alternates_20261113 import preflight
from evaluation.crossfamily_pockets_20261110 import RAW,examine
EXP=ROOT/'experiments/remaining_tasks_20261114/pocket_remainder'
OUT=ROOT/'review/remaining_tasks_20261114/pocket_remainder'
OLD=ROOT/'experiments/remaining_tasks_20261113'

def freeze():
    source=[OLD/('cryptobench_'+x+'.json') for x in ('pocket_candidates','remaining_candidates','alternates_candidates')]
    protocol=dict(date='2026-11-14',analysis_code_sha256=sha256(__file__),source_sha256=[sha256(p) for p in source],previous_candidates_sha256=sha256(OLD/'pocket_sequence_matched_candidates.json'),
        selection='Reconstruct the identical exact-full-chemical-sequence candidate list, orientation and SHA ordering from the preceding first16/key cohort. Select all ranks65 onward per key, excluding the earlier first64 pairs/key. Freeze all candidates before geometry and evaluate all selected; no stop at a successful family.',
        strict_geometry_protocol_sha256=sha256(ROOT/'experiments/remaining_tasks_20261110/crossfamily_pocket_protocol.json'),
        resource_limits=dict(max_target_residues=800,max_assembly_heavy_atoms=16000),
        scope='Adaptive curation extension based on earlier failure patterns, not a new blind model evaluation. Additional candidates from existing sampling keys, not new independent proteins. No changed geometry thresholds, sequence trimming, atom completion, or source-identity opening labels.')
    pp=EXP/'protocol.json';cp=EXP/'candidates.json'
    if pp.exists():assert load(pp)==protocol
    else:dump(pp,protocol)
    if cp.exists():return protocol,load(cp)
    specs=[r for p in source for r in load(p)];references={};seen={tuple(sorted([r['apo'],r['holo']])) for r in specs}
    for r in specs:
        key=(r['uniprot_id'],r['holo'],r['holo_chain'],r['ligand'])
        references.setdefault(key,dict(pdb=r['holo'],chain=r['holo_chain'],ligand=r['ligand'],uniprot_id=r['uniprot_id'],title=r['title']))
    parsed={};groups=defaultdict(list);excluded=[]
    for r in references.values():
        key=r['pdb'],r['chain']
        if key not in parsed:
            try:
                st=gemmi.read_structure(str(RAW/(r['pdb']+'.cif')));assert len(st)==1,'multiple_models'
                rr=[x for x in st[0][r['chain']] if x.entity_type==gemmi.EntityType.Polymer and x.label_seq is not None]
                label,={x.subchain for x in rr};seq,=[tuple(e.full_sequence) for e in st.entities if label in e.subchains]
                assert len(seq)<=800,'target_length_resource_limit'
                parsed[key]=dict(seq=seq,source_sha256=sha256(RAW/(r['pdb']+'.cif')))
            except (ValueError,RuntimeError,KeyError,AssertionError) as exc:parsed[key]=dict(error=str(exc))
        value=parsed[key]
        if 'error' in value:excluded.append(r|dict(reason=value['error']));continue
        groups[r['uniprot_id'],value['seq']].append(r|dict(source_sha256=value['source_sha256']))
    candidates=defaultdict(dict)
    for (uid,seq),refs in groups.items():
        for x,y in combinations(refs,2):
            pair=tuple(sorted([x['pdb'],y['pdb']]))
            if x['pdb']==y['pdb'] or pair in seen:continue
            for ref,target in ((x,y),(y,x)):
                h=digest('|'.join([ref['pdb'],ref['chain'],ref['ligand'],target['pdb'],target['chain']]))
                r=dict(apo=target['pdb'],holo=ref['pdb'],apo_chain=target['chain'],holo_chain=ref['chain'],ligand=ref['ligand'],
                    uniprot_id=uid,title=ref['title'],sampling_sha256=h,complete_chemical_sequence_sha256=digest('|'.join(seq)),
                    sequence_length=len(seq),source_sha256={'R':ref['source_sha256'],'T':target['source_sha256']})
                old=candidates[uid].get(pair)
                if old is None or h<old['sampling_sha256']:candidates[uid][pair]=r
    ordered={k:sorted(v.values(),key=lambda r:r['sampling_sha256']) for k,v in candidates.items()}
    first=sorted([r for vv in ordered.values() for r in vv[:16]],key=lambda r:r['sampling_sha256'])
    assert first==load(OLD/'pocket_sequence_matched_candidates.json'),'Candidate enumeration changed'
    previous48=sorted([r for vv in ordered.values() for r in vv[16:64]],key=lambda r:r['sampling_sha256'])
    assert previous48==load(ROOT/'experiments/remaining_tasks_20261114/pocket_next48/candidates.json')
    selected=sorted([r for vv in ordered.values() for r in vv[64:]],key=lambda r:r['sampling_sha256'])
    assert len(selected)==10909 and len({r['uniprot_id'] for r in selected})==13
    assert not {r['sampling_sha256'] for r in first}&{r['sampling_sha256'] for r in selected}
    dump(cp,selected);dump(OUT/'selection_audit.json',dict(previous_first16_exactly_reproduced=True,candidates=len(selected),sampling_keys=13,
        total_eligible_unordered_pairs=sum(map(len,ordered.values())),previously_screened=len(first)+len(previous48),earlier_metadata_exclusions=excluded,
        candidates_sha256=sha256(cp),protocol_sha256=sha256(pp)))
    return protocol,selected

def main():
    protocol,selected=freeze();print('FROZEN_REMAINDER',len(selected),'pairs',flush=True)
    rng=np.random.default_rng(20261110);v=rng.uniform(-6,6,(70000,3));mc=v[(v*v).sum(1)<=36][:32768]
    rows=read_jsonl(OUT/'cases.jsonl') if (OUT/'cases.jsonl').exists() else [];ms=read_jsonl(OUT/'sensitivity.jsonl') if (OUT/'sensitivity.jsonl').exists() else []
    assert [r['sampling_sha256'] for r in rows]==[r['sampling_sha256'] for r in selected[:len(rows)]]
    for spec in selected[len(rows):]:
        row=dict(id=spec['apo'],pdb=[spec['holo'],spec['apo']],classification='evidence_insufficient')
        try:
            for side,key in [('R','holo'),('T','apo')]:assert sha256(RAW/(spec[key]+'.cif'))==spec['source_sha256'][side]
            pf=preflight(spec,protocol['resource_limits'])
            if pf['eligible']:
                row,mm=examine(spec,mc)
                for m in mm:m['sampling_sha256']=spec['sampling_sha256']
                ms+=mm
                if 'aperture' in row:assert row['aperture']==pf['aperture'] and row['local_defects']==pf['local_defects']
            else:row['reason']=pf['reason']
            row['preflight']=pf
        except (ValueError,KeyError,RuntimeError) as exc:row['reason']=str(exc)
        except (URLError,OSError) as exc:row.update(reason='source_download_failure_during_preflight',source_error=str(exc))
        row.update(sampling_sha256=spec['sampling_sha256'],uniprot_id=spec['uniprot_id'],source='Frozen finite remainder after first64/key exact-sequence extension')
        rows.append(row)
        if len(rows)%20==0 or len(rows)==len(selected):
            write_jsonl(OUT/'cases.jsonl',rows);write_jsonl(OUT/'sensitivity.jsonl',ms)
        if len(rows)%20==0 or 'checks' in row:print('REMAINDER',len(rows),'/',len(selected),row['pdb'],row['classification'],row.get('reason'),row.get('checks'),flush=True)
    summary=dict(candidates=len(selected),screened=len(rows),complete=len(rows)==len(selected),sampling_keys=13,
        strict_relative_labels=sum(r['classification']!='evidence_insufficient' for r in rows),conditions=len(ms),
        reasons=dict(Counter(r.get('reason','measured') for r in rows)),protocol_sha256=sha256(EXP/'protocol.json'),candidates_sha256=sha256(EXP/'candidates.json'))
    dump(OUT/'summary.json',summary);print(summary,flush=True)

if __name__=='__main__':main()
