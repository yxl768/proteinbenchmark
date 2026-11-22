"""Separate duplicated diffraction measurements from distinct yeast control structures."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gemmi
import numpy as np
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from evaluation import native_stable_interface_controls_20261120 as stable
from evaluation.native_family_expansion_20261115 import complete_state,digest
from evaluation.native_model_system_siblings_20261120 import SETS
from evaluation.md_reaudit_pockets_20261114 import fetch
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation import native_heterocomplexes_20261110 as geom
import inspect

NAME='native_stable_diffraction_20261120'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))


def factors(pdb):
    path=RES/'diffraction'/(pdb+'-sf.cif')
    fetch('https://files.rcsb.org/download/'+pdb+'-sf.cif',path)
    for block in gemmi.cif.read_file(str(path)):
        for tag in ('F_meas_au','F_meas','intensity_meas'):
            data=block.find('_refln.',['index_h','index_k','index_l',tag])
            if not data:continue
            values={}
            for h,k,l,v in data:
                if v in ('.','?'):continue
                val=float(v)
                if not np.isfinite(val) or val<=0:continue
                key=int(h),int(k),int(l)
                assert key not in values
                values[key]=val**.5 if tag=='intensity_meas' else val
            if len(values)>3000:return pdb,(values,tag,sha256(path))
    raise ValueError('No eligible deposited observations in '+pdb)


def run():
    source=stable.OUT
    records=[r for r in read_jsonl(source/'family_audit.jsonl') if r['checks'] and set(r['reasons'])<={'same_interaction_system'}]
    old=load(source/'summary.json')
    freeze(EXP/'protocol.json',dict(selection='Audit every family-eligible stable pair including within-family alternatives before scoring any primary independent pair. Retain original fixed six questions, all backbone and family requirements. Compare all deposited measured reflection amplitudes at common Miller indices and unit cell measurements. An eligible distinct-data pair requires >=3000 common observations, common fraction >=0.50 of the smaller set, >=1% difference in at least one unit-cell length or >=0.5 degree difference in an angle, and Pearson amplitude correlation <0.9995. A unit-cell match with >=99% shared observations and r>=0.9995 marks duplicate diffraction. Leave other outcomes unresolved. SHA-first separately deposited, distinct-data pair per family. Independent of earlier benchmark native families; controlled structural samples, no new gain or loss.',
        rationale='After observing identical unit cell, resolution and R-work in the previously chosen 4P4Q/5CIF pair, before downloading or comparing deposited reflection intensities. No model performance used.',parent_sha256=sha256(source/'family_audit.jsonl'),
        original_selected_pairs=old['qualified_pairs'],code_sha256=sha256(__file__)))
    ids=sorted({p for r in records for p in r['pair_id'].split('/')[1].split('_')})
    with ThreadPoolExecutor(max_workers=3) as pool:sf=dict(pool.map(factors,ids))
    sp=ROOT/'review/native_model_system_siblings_0_20261120'
    paths={r['pdb']:ROOT/r['path'] for r in read_jsonl(sp/'state_audit.jsonl')}
    audit=[];passing=defaultdict(list)
    for r in records:
        group,ab=r['pair_id'].split('/');a,b=ab.split('_')
        ca,cb=[gemmi.read_structure(str(paths[x])).cell for x in (a,b)]
        cells=[[c.a,c.b,c.c,c.alpha,c.beta,c.gamma] for c in (ca,cb)]
        max_length=max(abs(x-y)/min(x,y) for x,y in zip(cells[0][:3],cells[1][:3]))
        max_angle=max(abs(x-y) for x,y in zip(cells[0][3:],cells[1][3:]))
        left,right=sf[a][0],sf[b][0];idx=sorted(left.keys()&right.keys());frac=len(idx)/min(len(left),len(right))
        rho=float(np.corrcoef([left[k] for k in idx],[right[k] for k in idx])[0,1])
        same=max_length<.0001 and max_angle<.01 and frac>=.99 and rho>=.9995
        distinct=len(idx)>=3000 and frac>=.50 and (max_length>=.01 or max_angle>=.5) and rho<.9995
        reason='duplicate_diffraction' if same else 'distinct_diffraction' if distinct else 'unresolved'
        item=dict(pair_id=r['pair_id'],decision=reason,cells=cells,amplitude_fields=[sf[x][1] for x in (a,b)],
            data_sha256=[sf[x][2] for x in (a,b)],n_observations=[len(left),len(right)],common_hkl=len(idx),fraction_of_smaller=frac,
            pearson_measured_amplitudes=rho,max_relative_cell_length_change=max_length,max_cell_angle_change_deg=max_angle)
        audit.append(item)
        if distinct:passing[group].append(r)
    write_jsonl(OUT/'diffraction_audit.jsonl',audit)
    body=inspect.getsource(geom.make_pair)
    predicate="geo.require(any(q['change'] in ('gained','lost') for q in qs),'no_contact_change_at_frozen_margin')"
    body=body.replace(predicate,"geo.require({q['change'] for q in qs}=={'retained','absent'} and len(qs)==6,'not_six_margin_stable_queries')")
    import hashlib
    assert hashlib.sha256(body.encode()).hexdigest()==load(stable.EXP/'protocol.json')['stable_function_sha256']
    ns=dict(geom.__dict__);exec(compile(body,'<checked stable control geometry>','exec'),ns)
    chosen=[];family=[]
    for group,options in sorted(passing.items()):
        best=min(options,key=lambda r:digest(r['pair_id']));a,b=best['pair_id'].split('/')[1].split('_')
        c=ns['make_pair'](dict(reference=a,name=group),b,complete_state(paths[a]),complete_state(paths[b]))
        chosen.append(c)
        family.append(dict(best,accepted=True,reasons=[],original_pool_decision=best['reasons']))
    write_jsonl(OUT/'qualified_stable_cases.jsonl',chosen);write_jsonl(OUT/'family_audit.jsonl',family)
    outcome=dict(assessed=len(audit),confirmed_duplicate_diffraction=[x['pair_id'] for x in audit if x['decision']=='duplicate_diffraction'],
        distinct_data_pairs=sum(x['decision']=='distinct_diffraction' for x in audit),eligible_selected=[x['pair_id'] for x in chosen],
        independently_verified_partner_families=len(chosen),stable_questions=sum(len(x['questions']) for x in chosen),new_change_questions=0,
        original_pair_excluded_from_natural_controls=all(c['pair_id'] not in old['qualified_pairs'] for c in chosen))
    dump(OUT/'summary.json',outcome);print(outcome,flush=True)


if __name__=='__main__':run()
