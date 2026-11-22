"""Family-isolated continuous pocket metrics, not strict opening-positive labels."""
import argparse
from collections import Counter
import json
import math
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from conformation_grounding.publication_contact import deposited_chemistry
from evaluation.strict_fixed_site_20261119 import variants,original
from evaluation.pocket_family_blind_20261115 import freeze

NAME='fixed_roi_blind_20261119'
EXP,OUT=[ROOT/d/NAME for d in ['experiments','review']]
PARENTS=['strict_unselected_states_20261119','strict_unselected_remaining_20261119','strict_unselected_final_20261119/ecod_prefilter']
SOLVENT_CODES={'MRD','MPD','PEG','PE4','ETE','GOL','EDO','DMS','TLA','IMD'}


def select():
    files=[ROOT/'review'/name/'geometry_cases.jsonl' for name in PARENTS]
    pool=[dict(r['candidate'],parent_cohort=name) for name,path in zip(PARENTS,files) for r in read_jsonl(path)
        if r.get('reason')=='aperture_below_frozen_margin']
    groups={}
    for r in sorted(pool,key=lambda r:r['site_sampling_sha256']):groups.setdefault(r['conservative_family'],r)
    selected=sorted(groups.values(),key=lambda r:r['site_sampling_sha256'])
    freeze(EXP/'protocol.json',dict(
        original_MD_sha256=sha256(ROOT/'同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md'),
        source_files_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in files},implementation_sha256=sha256(__file__),
        motivation='Original MD prioritizes continuous fixed-ROI quantities and requires stable controls as well as changing cases. Strict Boolean opening positives remain zero. This separate cohort evaluates numeric geometry without lowering the original opening threshold or redefining its classifier.',
        acquisition='All nine already screened explicit sites in the three newly frozen source cohorts that pass local complete-atom/CCD checks but have aperture change<=0.5A. Select the minimum site SHA per conservative CATH family, at most one physical pair/site per family. Adaptive to observed geometric stability, no model outcomes. Seven families expected before chemistry/assembly/solvent review; do not claim seven admitted families.',
        qualification='Inherit each parent exact construct, sequence/Pfam/CATH/MMseqs, classified-domain coverage, long-partner and official ECOD exclusion. Recheck raw whole chemical sequence, CCD/full occupancy, local defects in both frames, all target-containing assemblies<=16000heavyatoms and deposited covalent/disulfide parity. Pure crystallization-solvent sites are method controls and excluded from the biological-site QA cohort.',
        solvent_CCD_exclusions=sorted(SOLVENT_CODES),
        geometry='Unchanged explicit-instance examine: original6A ROI, two alignments, chain/all assemblies, spacings0.5/0.75, probes1.2/1.4/1.6, exterior connection/independent endpoints and frozen MonteCarlo. Preserve every original classification/check/neighbor threshold. No atom completion, cropping or apo/holo labels.',
        task='Ask for continuous primary chain-only/local-anchor metrics and explicit numeric differences under the specified algorithm. These are family-isolated model-blind questions only after request freezing and actual generation/scoring. They cannot count as strict opening-positive blind transfer or functional opening evidence.',
        validation='Independently parse raw deposited CA with BioMMCIF2Dict and recompute patch-centroid distances without the generating geometry functions; all local/global/assembly sensitivities retained separately. No requirement for stable tiny parameter-dependent differences to have a common sign.',
        model_outputs_used_for_selection=False,new_strict_opening_positive_families=0))
    freeze(EXP/'candidates.json',selected)
    result=dict(parent_sites=len(pool),selected_sites=len(selected),selected_families=len(groups),source_crypticity_used_as_truth=False)
    dump(OUT/'selection.json',result);print(json.dumps(result),flush=True)


def independent_aperture(spec,row):
    values={};files={}
    for side,p,ch in [('R',spec['holo'],spec['holo_chain']),('T',spec['apo'],spec['apo_chain'])]:
        path=original.RAW/(p+'.cif');doc=MMCIF2Dict(str(path));coords={}
        for chain,pos,atom,element,group,alt,occ,x,y,z in zip(*[doc[k] for k in [
            '_atom_site.auth_asym_id','_atom_site.label_seq_id','_atom_site.label_atom_id','_atom_site.type_symbol',
            '_atom_site.group_PDB','_atom_site.label_alt_id','_atom_site.occupancy','_atom_site.Cartn_x','_atom_site.Cartn_y','_atom_site.Cartn_z']]):
            if chain!=ch or not pos.isdigit() or atom!='CA':continue
            assert group=='ATOM' and element=='C' and alt in ('.','?') and abs(float(occ)-1)<1e-6
            i=int(pos);assert i not in coords;coords[i]=(float(x),float(y),float(z))
        centers=[tuple(sum(coords[i][j] for i in patch)/len(patch) for j in range(3)) for patch in row['aperture_patches']]
        values[side]=math.sqrt(sum((a-b)**2 for a,b in zip(*centers)))
        assert abs(values[side]-row['aperture'][side])<1e-9
        files[side]=dict(path=path.relative_to(ROOT).as_posix(),sha256=sha256(path))
    return dict(passed=True,values=values,files=files,max_abs_error_A=max(abs(values[s]-row['aperture'][s]) for s in values))


def measure():
    assert sha256(__file__)==load(EXP/'protocol.json')['implementation_sha256']
    specs=load(EXP/'candidates.json');pf,ex,_=variants()
    limits=dict(max_target_residues=800,max_assembly_heavy_atoms=16000)
    freeze(EXP/'raw_inputs.lock.json',dict(files={(original.RAW/(c[p]+'.cif')).relative_to(ROOT).as_posix():sha256(original.RAW/(c[p]+'.cif')) for c in specs for p in ['apo','holo']}))
    rng=np.random.default_rng(20261110);v=rng.uniform(-6,6,(70000,3));mc=v[(v*v).sum(1)<=36][:32768]
    rows=[];measurements=[];qualified=[]
    for c in specs:
        cache=OUT/'individual'/(c['site_sampling_sha256']+'.json')
        if cache.exists():result=load(cache)
        else:
            result=dict(candidate=c,admitted=False,reason=None)
            value=pf(c,limits);assert value['reason']=='aperture_below_frozen_margin'
            assert not any(v for ss in value['local_defects'].values() for v in ss.values())
            states={side:original.state(c[p],c[ch]) for side,p,ch in [('R','holo','holo_chain'),('T','apo','apo_chain')]}
            chemistry={s:deposited_chemistry(MMCIF2Dict(str(st['file'])),c['holo_chain'] if s=='R' else c['apo_chain'],st['label']) for s,st in states.items()}
            reasons=[s+':'+reason for s,val in chemistry.items() for reason in val['quarantine_reasons']]
            if chemistry['R']['disulfide_topology']!=chemistry['T']['disulfide_topology']:reasons.append('disulfide_topology_mismatch')
            sizes={s:{e:len(xyz) for e,(xyz,_) in original.core.obstructions(st).items()} for s,st in states.items()}
            result.update(chemistry=chemistry,chemical_reasons=reasons,assembly_heavy_atoms=sizes)
            if c['ligand'] in SOLVENT_CODES:result['reason']='solvent_defined_reference_only'
            elif reasons:result['reason']='chemical_state_exclusion'
            elif any(n>16000 for ss in sizes.values() for n in ss.values()):result['reason']='assembly_resource_limit'
            else:
                row,mm=ex(c,mc)
                result.update(geometry=row,measurements=mm)
                if row.get('reason') or not row.get('checks'):result['reason']='geometry_not_completed:'+str(row.get('reason'))
                else:
                    assert row['aperture']==value['aperture'] and row['local_defects']==value['local_defects']
                    assert row['classification']=='evidence_insufficient' and not row['checks']['aperture']
                    result.update(admitted=True,independent_aperture=independent_aperture(c,row),reason='qualified_continuous_geometry')
            dump(cache,result)
        rows.append(result)
        measurements.extend(dict(m,site_id=c['site_sampling_sha256']) for m in result.get('measurements',[]))
        if result['admitted']:qualified.append(result)
        print('CONTINUOUS_SITE',len(rows),'/',len(specs),result['reason'],flush=True)
    write_jsonl(OUT/'cases.jsonl',rows);write_jsonl(OUT/'measurements.jsonl',measurements)
    freeze(EXP/'qualified_cases.json',qualified)
    summary=dict(complete=True,selected_sites=len(rows),qualified_sites=len(qualified),
        qualified_physical_pairs=len({tuple(sorted([r['candidate']['apo'],r['candidate']['holo']])) for r in qualified}),
        qualified_families=len({r['candidate']['conservative_family'] for r in qualified}),
        sensitivity_conditions=len(measurements),reasons=dict(Counter(r['reason'] for r in rows)),
        strict_opening_positives=0,new_model_outputs=0,aperture_rule_changed=False)
    dump(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['select','measure']);a=p.parse_args()
    {'select':select,'measure':measure}[a.step]()
