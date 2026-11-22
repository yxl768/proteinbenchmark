"""Development-only parameter sensitivity; spherical ROI is not a validated cavity."""
from collections import Counter
import numpy as np
from .io import ROOT,load,read_jsonl,dump,write_jsonl,sha256,stamp
from .extension_geometry import atom_inventory,fit_transform,roi_grid,roi_mc

def main():
    output=ROOT/'experiments/ROI_parameter_sensitivity_dev_v1'
    if output.exists(): raise SystemExit('Sensitivity run already exists')
    original=ROOT/'experiments/geometry_extension_dev_v1'
    for name,digest in load(original/'results.lock.json')['files'].items():
        if sha256(original/name)!=digest: raise ValueError('Original diagnostic changed')
    accepted=[r for r in read_jsonl(original/'site_results.jsonl') if 'ROI_measurements' in r]
    manifest={r['pair_id']:r for r in read_jsonl(ROOT/'data_manifest/pilot_manifest.jsonl')}; results=[]
    for source in accepted:
        entry=manifest[source['pair_id']]; normpath=ROOT/'structures/normalized'/f"{source['pair_id']}.json"
        if sha256(normpath)!=entry['normalized_sha256']: raise ValueError('Normalized source changed')
        norm=load(normpath); pos=norm['positions']; center=np.array(source['ROI_definition']['center_angstrom']); site=source['site_positions']
        ca={s:{p:np.array(norm['coordinates_'+s][str(p)]) for p in pos} for s in ('A','B')}
        atoms={}; complete={}
        for s in ('A','B'):
            path=ROOT/entry['raw_'+s]
            if sha256(path)!=entry['raw_sha256_'+s]: raise ValueError('Raw source changed')
            atoms[s],complete[s]=atom_inventory(path,entry['metadata_'+s]['label_chain'])
        anchor_sets={'global_non_site':[p for p in pos if p not in site],
            'local_non_site_reference_A_8_to14A':[p for p in pos if p not in site and 8<=np.linalg.norm(ca['A'][p]-center)<=14]}
        for alignment,anchors in anchor_sets.items():
            if len(anchors)<3:
                results.append({'pair_id':entry['pair_id'],'alignment':alignment,'status':'excluded_insufficient_fixed_anchors'}); continue
            rot,translation=fit_transform(np.stack([ca['A'][p] for p in anchors]),np.stack([ca['B'][p] for p in anchors]))
            aligned={'A':atoms['A'],'B':{k:(x@rot+translation,e) for k,(x,e) in atoms['B'].items()}}
            for radius in (4.,6.,8.):
                for probe in (.5,1.4,2.):
                    # Variable protocol but identical region/atom-completeness rule across its A/B states.
                    reach=radius+probe+1.8; local=set(site)
                    for a in aligned.values(): local.update(p for (p,name),(xyz,e) in a.items() if np.linalg.norm(xyz-center)<=reach)
                    missing=sorted(local-(complete['A']&complete['B']))
                    row={'pair_id':entry['pair_id'],'alignment':alignment,'anchor_positions':anchors,'ROI_center_reference_A':center.tolist(),
                         'radius_angstrom':radius,'probe_radius_angstrom':probe,'missing_local_residues':missing}
                    if missing: row['status']='excluded_incomplete_local_heavy_atoms'
                    else:
                        measurements={}
                        for s,a in aligned.items():
                            obstacle=[v for v in a.values() if np.linalg.norm(v[0]-center)<=reach]
                            measurements[s]={'grid':roi_grid(obstacle,center,radius=radius,spacing=1.,probe=probe),
                                'Monte_Carlo':roi_mc(obstacle,center,radius=radius,probe=probe,n=20000)}
                        deltas={method:measurements['B'][method]['free_volume_angstrom3']-measurements['A'][method]['free_volume_angstrom3'] for method in ('grid','Monte_Carlo')}
                        row.update(status='computed',measurements=measurements,deltas_B_minus_A=deltas,
                                   two_method_direction_agreement=bool(np.sign(deltas['grid'])==np.sign(deltas['Monte_Carlo'])))
                    results.append(row)
        print(entry['pair_id'],'sensitivity complete',flush=True)
    write_jsonl(output/'measurements.jsonl',results)
    computed=[r for r in results if r['status']=='computed']
    dump(output/'summary.json',{'created_at_utc':stamp(),'pairs':len(accepted),'parameter_protocols_per_pair':18,
        'status_counts':dict(Counter(r['status'] for r in results)),
        'two_method_direction_agreement_protocols':sum(r['two_method_direction_agreement'] for r in computed),
        'computed_protocols':len(computed),'original_geometry_lock_sha256':sha256(original/'results.lock.json'),
        'GPU_hours':0,'formal_test_used':0,
        'limits':'Post hoc development protocol-sensitivity audit, no main labels changed. Alternative radius/probe/local-reference-A anchors predeclared in source; no model outputs used. Whole target monomer obstacles, not fpocket cavities or biological accessibility/affinity. Zero/near-zero trends and Monte Carlo noise need cautious interpretation.'})
    dump(output/'results.lock.json',{'files':{p.name:sha256(p) for p in output.iterdir() if p.is_file()}})

if __name__=='__main__': main()
