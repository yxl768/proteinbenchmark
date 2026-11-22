"""Continuous fixed-ROI measurements, separately from strict opening positives."""
from collections import Counter
import json
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from conformation_grounding.publication_contact import deposited_chemistry
from evaluation.strict_fixed_site_20261119 import variants,EXP as PARENT,original
from evaluation.pocket_family_blind_20261115 import freeze

NAME='fixed_roi_control_20261119'
EXP,OUT=[ROOT/d/NAME for d in ['experiments','review']]


def main():
    refs=load(PARENT/'complete_references.json');sites={r['site_sampling_sha256'] for r in refs}
    rows=read_jsonl(ROOT/'review/strict_fixed_site_20261119/geometry_cases.jsonl')
    selected=[r['candidate'] for r in rows if r['candidate']['site_sampling_sha256'] in sites
              and r.get('reason')=='aperture_below_frozen_margin']
    assert selected
    freeze(EXP/'protocol.json',dict(
        original_MD_sha256=sha256(ROOT/'同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md'),
        candidate_source_sha256=sha256(ROOT/'review/strict_fixed_site_20261119/geometry_cases.jsonl'),
        reference_quality_sha256=sha256(PARENT/'complete_references.json'),implementation_sha256=sha256(__file__),
        task='Continuous fixed-site geometry and an explicitly insufficient strict-opening control, as specified in original MD. This cohort cannot add a strict opening-positive family.',
        acquisition='All previously frozen explicit sites with a complete self-reference and a locally complete original pair failing only the >0.5A aperture margin. Discovery is adaptive to known geometry; family-isolated model questions will be frozen separately before any model output. This is not a label-blind acquisition claim.',
        measurement='Run unchanged examine with only the already audited fixed-instance predicate. Keep original raw atoms, local/global fits, chain/all assemblies, both spacings, three probes, independent MonteCarlo and endpoint readouts. Preserve the original strict classifier and every failed guard. Do not change thresholds to create an opening label.',
        chemistry='Both target chains must have no deposited chemistry quarantine and identical disulfide topology. No modeled atoms, protein trimming or source apo/holo opening labels.',
        interpretation='An atomically valid continuous-metric question can have more_open=insufficient_evidence. Any new QA reports numeric fields as well as this label, with known stable/uncertain selection and one-family precision limits. Do not pool with strict opening positives.',
        new_strict_opening_positive_families=0,model_outputs=0))
    freeze(EXP/'candidates.json',selected)
    pf,ex,_=variants();limits=load(PARENT/'protocol.json')['resource_limits']
    rng=np.random.default_rng(20261110);v=rng.uniform(-6,6,(70000,3));mc=v[(v*v).sum(1)<=36][:32768]
    results=[];measurements=[]
    for c in selected:
        before=pf(c,limits)
        assert before['reason']=='aperture_below_frozen_margin'
        assert not any(v for bystate in before['local_defects'].values() for v in bystate.values())
        states={s:original.state(c[p],c[ch]) for s,p,ch in [('R','holo','holo_chain'),('T','apo','apo_chain')]}
        chemistry={s:deposited_chemistry(MMCIF2Dict(str(st['file'])),c['holo_chain'] if s=='R' else c['apo_chain'],st['label']) for s,st in states.items()}
        reasons=[s+':'+reason for s,value in chemistry.items() for reason in value['quarantine_reasons']]
        if chemistry['R']['disulfide_topology']!=chemistry['T']['disulfide_topology']:reasons.append('disulfide_topology_mismatch')
        assert all(len(xyz)<=limits['max_assembly_heavy_atoms'] for st in states.values() for xyz,_ in original.core.obstructions(st).values())
        row,mm=ex(c,mc)
        assert row['aperture']==before['aperture'] and row['local_defects']==before['local_defects']
        assert row.get('checks') and mm and row['classification']=='evidence_insufficient'
        out=dict(candidate=c,geometry=row,chemistry=chemistry,chemical_reasons=reasons,
            continuous_input_qualified=not reasons,strict_opening_positive=False)
        results.append(out);measurements.extend(dict(m,site_id=c['site_sampling_sha256']) for m in mm)
    write_jsonl(OUT/'cases.jsonl',results);write_jsonl(OUT/'measurements.jsonl',measurements)
    summary=dict(complete=True,physical_specs=len(results),conditions=len(measurements),
        continuous_qualified=sum(r['continuous_input_qualified'] for r in results),
        strict_opening_positives=0,model_generations=0,
        chemical_exclusion_reasons=dict(Counter(reason for r in results for reason in r['chemical_reasons'])))
    dump(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
