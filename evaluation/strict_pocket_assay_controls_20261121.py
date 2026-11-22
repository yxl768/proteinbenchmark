"""Replay historical positive and identical-coordinate controls with today's fixed-site assay."""
from unittest.mock import patch

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import audit_ligand_copy_grids_20261121 as independent
from evaluation import strict_fixed_site_20261119 as fixed
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_pocket_assay_controls_20261121'
EXP,OUT=(ROOT/d/NAME for d in ('experiments','review'))


def run():
    old=ROOT/'review/remaining_tasks_20261114/strict_pockets/cases.jsonl'
    fab=ROOT/'review/md_reaudit_20261114/fab_pocket_audit/summary.json'
    panel=ROOT/'review/md_reaudit_20261114/apobind_expansion/cases.jsonl'
    gates=ROOT/'experiments/strict_fixed_site_20261119/protocol.json'
    known=read_jsonl(old);fr=load(fab);fs,=[r for r in read_jsonl(panel) if r['classification']!='evidence_insufficient']
    source=[(r['spec'],r['pfam_group'],r['classification'],r['independent_aperture_A']) for r in known]
    source.append((fs['candidate'],fr['conservative_family'],fr['classification'],fr['independent_aperture_A']))
    assert len(source)==4 and len({g for _,g,*_ in source})==3
    raw={};frozen=[]
    for spec,group,label,previous_distance in source:
        name=spec['holo']+'_'+spec['apo']
        for state in ('holo','apo'):
            rawfile=fixed.original.RAW/(spec[state]+'.cif')
            raw[rawfile.relative_to(ROOT).as_posix()]=sha256(rawfile)
        component=fixed.pre.CCD/(spec['ligand']+'.cif')
        raw[component.relative_to(ROOT).as_posix()]=sha256(component)
        candidates=fixed.nominate(spec);assert len(candidates)==1,(name,len(candidates))
        r={k:spec[k] for k in ('apo','holo','apo_chain','holo_chain','ligand','title')}
        frozen.append(dict(r,ligand_instance=candidates[0],site_sampling_sha256=fixed.digest('established/'+name),
            control='known_positive',historical_family=group,expected_label=label,expected_aperture=previous_distance))
        frozen.append(dict(r,apo=spec['holo'],apo_chain=spec['holo_chain'],ligand_instance=candidates[0],
            site_sampling_sha256=fixed.digest('identical_reference/'+name),control='same_coordinates',historical_family=group,
            expected_label='evidence_insufficient',expected_aperture={k:previous_distance['R'] for k in ('R','T')}))
    freeze(EXP/'protocol.json',dict(source_files={p.relative_to(ROOT).as_posix():sha256(p) for p in (old,fab,panel,gates)},
        resource_limits=load(gates)['resource_limits'],assay_sha256=sha256(fixed.__file__),
        independent_scorer_sha256=sha256(independent.__file__),raw_files=raw,code=sha256(__file__),
        purpose='All four previously accepted physical pairs from three historical families. Require the same complete deposited single ligand instance. Run current exact-site admission geometry on each original pair, plus an identical-coordinate control using the same reference for both inputs. Repeat the connected primary grid with the independent KD-tree implementation. Keep every record including any disagreement. This assay check contributes no novel family, test item or independent model response.'))
    freeze(EXP/'source_sample.json',frozen)
    rows=[];measurements=[];scores=[]
    with patch.multiple(fixed,EXP=EXP,OUT=OUT):
        for s in frozen:
            outcome=fixed.compute(s);r=outcome['row'];status=r['classification']
            a=r.get('aperture') or r.get('preflight',{}).get('aperture')
            equal_a=bool(a) and all(abs(a[k]-s['expected_aperture'][k])<1e-8 for k in ('R','T'))
            ok=status==s['expected_label'] and equal_a
            if s['control']=='same_coordinates':ok=ok and r.get('reason')=='aperture_below_frozen_margin'
            scores.append(dict(query=s['site_sampling_sha256'],control=s['control'],family=s['historical_family'],
                expected=s['expected_label'],observed=status,reason=r.get('reason'),apertures_agree=equal_a,
                correct=bool(ok),all_sensitivity_thresholds=all(r.get('thresholds',{}).values()) if r.get('thresholds') else None))
            rows.append(r);measurements.extend(dict(m,site_id=s['site_sampling_sha256']) for m in outcome['measurements'])
    write_jsonl(OUT/'geometry_cases.jsonl',rows)
    write_jsonl(OUT/'measurements.jsonl',measurements)
    write_jsonl(OUT/'scored_controls.jsonl',scores)
    with patch.multiple(independent,NAME=NAME,OUT=OUT):independent.run()
    check=load(OUT/'independent_grid_summary.json')
    summary=dict(complete=True,known_physical_pairs=len(source),historical_families=3,
        recovered_positives=sum(r['correct'] for r in scores if r['control']=='known_positive'),
        equal_state_controls=sum(r['correct'] for r in scores if r['control']=='same_coordinates'),
        parameter_settings=check['parameter_comparisons'],independent_primary_comparisons=check['primary_grid_state_comparisons'],
        positive_in_all_sensitivity_thresholds=sum(r['all_sensitivity_thresholds'] is True for r in scores),
        new_strict_families=0,protocol_sha256=sha256(EXP/'protocol.json'),scores_sha256=sha256(OUT/'scored_controls.jsonl'))
    dump(OUT/'summary.json',summary);print('ASSAY_RECOVERY',summary,flush=True)


if __name__=='__main__':run()
