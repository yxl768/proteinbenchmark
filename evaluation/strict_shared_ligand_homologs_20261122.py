"""Paired states with a shared deposited ligand in the same verified homolog search universe."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations,product
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT,load,read_jsonl,sha256,write_jsonl
from evaluation import strict_all_reference_states_20261121 as earlier
from evaluation import strict_public_pairs_20261122 as public
from evaluation.native_family_packet_20261115 import freeze
from evaluation.md_reaudit_pockets_20261114 import fetch


NAME='strict_shared_ligand_homologs_20261122'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
PARENTS=['strict_homolog_apertures_20261122','strict_metabolic_aperture_homologs_20261122']


def run():
    idx=public.census.idx;fixed=earlier.source.fixed
    inherited=[*public.evidence.COHORTS,*public.evidence.FORMAL_RECOVERIES,'strict_food_lipases_20261122','strict_gate_carriers_20261122',
        'strict_cazyme_pairs_20261122','strict_d3pm_archive_20261122','strict_sugar_siblings_20261122','strict_unexposed_complex_sites_20261122',
        'strict_compatible_solutes_20261122',*PARENTS,'strict_homolog_reference_states_20261122']
    origin='Same nonbuffer CCD in two experimental states of other accessions in the two released-CATH homolog cohorts'
    files=[ROOT/'experiments'/n/'source_sample.json' for n in inherited]
    rules=[load(ROOT/'experiments'/n/'homolog_rule.json') for n in PARENTS]
    public.census.register(EXP,origin,dict(code=sha256(EXP/'selection_implementation.py'),parents={n:sha256(ROOT/'experiments'/n/'homolog_rule.json') for n in PARENTS},
        previous={p.relative_to(ROOT).as_posix():sha256(p) for p in files},
        design='Take every eligible new-accession chain in the two CATH/Pfam homolog cohorts, including proteins without a bound-specific CCD. Compare different complete deposits of the same source protein with a shared nonbuffer single CCD. Both directions and all reference chain copies are eligible. The same ligand may stabilize a resolved site in both states. Evaluate every reference instance against its own coordinates and limit model-facing labels to pairs passing all previously frozen exact-construct, isolation, atom, entrance, volume, exposure and sensitivity checks. A reference compared with itself is a quality control only.'))
    hist=load(ROOT/'review/remaining_units_20261120/latest_verified.json')
    used={earlier.unit(r) for p in files for r in load(p)}
    for f,h in hist['strict_pockets']['inputs_sha256'].items():
        if f.endswith('.jsonl') and not f.endswith('/measurements.jsonl'):
            assert sha256(ROOT/f)==h
            used.update(earlier.unit(r['candidate']) for r in read_jsonl(ROOT/f) if 'candidate' in r)
    occupied=set(load(EXP/'exclusion_registry.json')['PDB'])
    registry=load(EXP/'exclusion_registry.json');oldpf=set(registry['Pfam'])
    source=public.siblings.recovered.release.RES/'cath-domain-list.txt'
    assert all(sha256(source)==r['released_CATH'] for r in rules)
    domains=defaultdict(set)
    for line in source.open(encoding='ascii'):
        c=line.split()
        if len(c)>5 and c[1] in ('1','2','3','4','6'):domains[c[0][:4].upper(),c[0][4]].add('.'.join(c[1:5]))
    scope_accessions=set();taxa=set.intersection(*(set(r['taxa']) for r in rules))
    allrows={};groups=defaultdict(dict)
    for j,n in enumerate(PARENTS):
        admitted=set(load(ROOT/'review'/n/'homolog_census.json')['new_accessions']);scope_accessions.update(admitted)
        ct=rules[j]['target_domain_to_pfam'];seen=0;buf=idx.source.BUFFERS|idx.parent.motion.continuous.SOLVENT_CODES
        cache=ROOT/'resources'/n/'cath_metadata'
        for path in sorted(cache.glob('*.json')):
            if '.source.' in path.name:continue
            for e in load(path)['data']['entries']:
                if not e:continue
                p=e['rcsb_id']
                if p in occupied:continue
                proteins=[t for t in e['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein']
                if len(proteins)!=1:continue
                t,=proteins;uid=t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []
                if len(uid)!=1 or uid[0] not in admitted:continue
                src={v['ncbi_taxonomy_id'] for v in t['rcsb_entity_source_organism'] or []}
                if not src or not src<=taxa:continue
                rez=e['rcsb_entry_info']['resolution_combined'] or []
                if not rez or not 0<min(rez)<=2.5 or not any(m['method']=='X-RAY DIFFRACTION' for m in e['exptl']):continue
                seq=idx.parent.base.bank.sequence(t);chem=''.join(t['entity_poly']['pdbx_seq_one_letter_code'].split())
                pf={v['rcsb_pfam_accession'] for v in t.get('pfams') or []}
                if not 30<=len(seq)<=800 or pf&oldpf:continue
                accepted=False
                lig=sorted({v['pdbx_entity_nonpoly']['comp_id'] for v in e['nonpolymer_entities'] or []}-buf)
                for ch in t['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']:
                    ds=domains[p,ch];keys=ds if j==0 else {','.join(sorted(ds))}
                    ok=[d for d in keys if d in ct and (pf&set(ct[d]) or (not ct[d] and pf))]
                    if not ok:continue
                    allrows[p]=e;accepted=True
                    groups[uid[0],seq,chem,tuple(sorted(ok))][p,ch]=lig
                seen+=int(accepted)
        assert seen==load(ROOT/'review'/n/'homolog_census.json')['eligible_entries']
    raw=defaultdict(set);physical=set()
    for (u,seq,chem,d),members in groups.items():
        for (a,ac),(h,hc) in permutations(members,2):
            if a==h:continue
            for ligand in set(members[a,ac])&set(members[h,hc]):
                if not re.fullmatch('[A-Z0-9]{1,3}',ligand) or (a,h,ac,hc,ligand) in used:continue
                raw[h,hc,ligand,u].add((a,ac));physical.add(tuple(sorted((a,h))))
    freeze(EXP/'reference_candidates.json',[dict(holo=h,holo_chain=hc,ligand=ligand,uniprot_id=u,targets=[list(v) for v in sorted(vals)]) for (h,hc,ligand,u),vals in sorted(raw.items())])
    pdbs={p for (h,hc,L,u),states in raw.items() for p in (h,*[a for a,ac in states])}
    ligands={L for h,hc,L,u in raw}
    resources=[('https://files.rcsb.org/download/'+p+'.cif',fixed.original.RAW/(p+'.cif')) for p in sorted(pdbs)]
    resources.extend(('https://files.rcsb.org/ligands/download/'+L+'.cif',fixed.pre.CCD/(L+'.cif')) for L in sorted(ligands))
    def prep(v):
        url,p=v;fetch(url,p);assert p.read_bytes().lstrip().startswith(b'data_')
        return p.relative_to(ROOT).as_posix(),dict(url=url,sha256=sha256(p))
    with ThreadPoolExecutor(max_workers=4) as pool:inputs=dict(pool.map(prep,resources))
    freeze(EXP/'input_materialization.json',dict(selection=sha256(EXP/'selection_protocol.json'),candidate_list=sha256(EXP/'reference_candidates.json'),
        code=sha256(__file__),files=inputs,reason='Download the nominated experimental coordinates and chemical dictionaries into the original assay cache before its self-reference preflight. The frozen candidate list is byte-identical.'))
    limits=load(ROOT/'experiments'/PARENTS[0]/'protocol.json')['resource_limits']
    verify=fixed.variants()[0];audit=[];samples={};clean_refs=0
    for (h,hc,ligand,u),values in sorted(raw.items()):
        proto=dict(holo=h,holo_chain=hc,apo=h,apo_chain=hc,ligand=ligand,uniprot_id=u)
        try:sites=fixed.nominate(proto)
        except ValueError as error:
            audit.append(dict(pdb=h,chain=hc,ligand=ligand,reason=str(error)));continue
        if not sites:audit.append(dict(pdb=h,chain=hc,ligand=ligand,reason='no_associated_instance'))
        for site in sites:
            r=dict(proto,ligand_instance=site)
            trial=fixed.attempt(verify,r,limits);reason=trial.get('result',{}).get('reason',trial.get('reason'))
            if reason=='aperture_below_frozen_margin':
                try:env=fixed.original.core.obstructions(fixed.original.state(h,hc))
                except KeyError as error:
                    if error.args[0] in fixed.original.core.RADII or not str(error.args[0]).isupper():raise
                    reason='unsupported_obstruction_element_'+str(error.args[0])
                else:reason='complete_reference' if env and all(len(x)<=limits['max_assembly_heavy_atoms'] for x,_ in env.values()) else 'assembly_resource_limit'
            ident=earlier.source.instance(site)
            audit.append(dict(pdb=h,chain=hc,ligand=ligand,instance=list(ident),reason=reason))
            if reason!='complete_reference':continue
            clean_refs+=1
            for a,ac in sorted(values):
                key=(a,h,ac,hc,ligand);tag=idx.source.digest('|'.join(key))
                v=samples.setdefault(tag,dict(zip(('apo','holo','apo_chain','holo_chain','ligand'),key),uniprot_id=u,cohort=NAME,physical_sampling_sha256=tag,source_instances=[]))
                v['source_instances'].append(list(ident))
    selected=[samples[k] for k in sorted(samples)]
    freeze(EXP/'source_sample.json',selected);write_jsonl(OUT/'reference_quality.jsonl',audit)
    stats=dict(eligible_entries=len(allrows),candidate_physical_pairs=len(physical),directed_specs=sum(len(v) for v in raw.values()),
        unique_reference_chain_CCD=len(raw),reference_instances=sum('instance' in r for r in audit),clean_references=clean_refs,selected_specs=len(selected),
        selected_physical_pairs=len({tuple(sorted([r['apo'],r['holo']])) for r in selected}),reference_reasons=dict(Counter(r['reason'] for r in audit)))
    freeze(OUT/'selection.json',stats);print('SHARED_REFERENCE',stats,flush=True)
    def allowed(t):
        tax={v['ncbi_taxonomy_id'] for v in t['rcsb_entity_source_organism'] or []}
        u=t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []
        return bool(tax and tax<=taxa and len(u)==1 and u[0] in scope_accessions)
    with patch.object(idx.parent.motion,'in_scope',allowed):
        public.census.family_and_geometry(EXP,OUT,RES,allrows,origin,lambda r,s:list(earlier.source.instance(s)) in r['source_instances'])
    print('SHARED_SITES',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
