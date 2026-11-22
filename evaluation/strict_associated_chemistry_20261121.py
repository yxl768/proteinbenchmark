"""Screen all atom-complete reference ligands on exact deposited, family-qualified pairs."""
from collections import Counter, defaultdict
from functools import lru_cache
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import strict_all_reference_states_20261121 as prior
from evaluation import strict_catalog_families_20261121 as catalog
from evaluation.pocket_family_blind_20261115 import freeze

NAME = 'strict_associated_chemistry_20261121'
EXP, OUT, RES = (ROOT / folder / NAME for folder in ('experiments','review','resources'))
PARENTS = (*prior.PARENTS,prior.NAME,'strict_source_recovery_20261121',catalog.NAME)


def run():
    census, idx, fixed = prior.source.census, prior.source.idx, prior.source.fixed
    origin = 'All reference ligands and target-chain copies from previously family-qualified experimental pairs'
    names = ('ecod_qualified_candidates.json','original_entries.json','source_sample.json','raw_inputs.lock.json','protocol.json')
    sources = [ROOT/'experiments'/n/f for n in PARENTS for f in names]
    hist = ROOT/'review/remaining_units_20261120/latest_verified.json'
    census.register(EXP,origin,dict(source_sha256=sha256(__file__),inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in [hist,*sources]},
        selection='Use the complete set of target entities and physical pairs qualified in the named cohorts, in both directions. Try each observed nonbuffer CCD and matching author target chain in the pair. Keep only new directed chain/CCD specifications and references with a physically associated ligand instance passing the original single-state all-atom QC and all assembly resource checks. Include CCDs shared across both structures. Register all such specifications and instances before measuring any comparison. Re-run all original family, partner and construct checks for the actual chain copy. Multiple copies remain grouped; do not treat reference-with-itself checks as conformation pairs.'))
    seen=set(); parents=set(); entries={}; raw={}; limits=None
    for p,expected in load(hist)['strict_pockets']['inputs_sha256'].items():
        if not p.endswith('.jsonl') or p.endswith('/measurements.jsonl'):continue
        assert sha256(ROOT/p)==expected
        seen.update(prior.unit(r['candidate']) for r in read_jsonl(ROOT/p) if 'candidate' in r)
    for n in PARENTS:
        folder=ROOT/'experiments'/n
        entries.update(load(folder/'original_entries.json'))
        seen.update(prior.unit(r) for r in load(folder/'source_sample.json'))
        cfg=load(folder/'protocol.json')['resource_limits']
        assert limits is None or limits==cfg
        limits=cfg
        for r in load(folder/'ecod_qualified_candidates.json'):
            a,h,ac,hc,_=prior.unit(r)
            parents.add((a,h,ac,hc,r['uniprot_id']))
            parents.add((h,a,hc,ac,r['uniprot_id']))
    ids={v[0] for v in parents}
    for pdb in sorted(ids):
        p=fixed.original.RAW/(pdb+'.cif')
        raw[p.relative_to(ROOT).as_posix()]=sha256(p)
    freeze(EXP/'source_coordinates_sha256.json',raw)
    solvents=idx.source.BUFFERS|idx.parent.motion.continuous.SOLVENT_CODES
    eligible=defaultdict(set)

    def copies(pdb,chain,uid):
        target,=[t for t in entries[pdb]['polymer_entities'] if chain in t['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
        ident=target['rcsb_polymer_entity_container_identifiers']
        assert uid in (ident['uniprot_ids'] or [])
        return sorted(ident['auth_asym_ids'])

    for a,h,ac,hc,uid in sorted(parents):
        ligands={r['pdbx_entity_nonpoly']['comp_id'] for r in entries[h]['nonpolymer_entities'] or []}-solvents
        for hchain in copies(h,hc,uid):
            for achain in copies(a,ac,uid):
                for ccd in sorted(ligands):
                    if re.fullmatch(r'[A-Z0-9]{1,3}',ccd) and (a,h,achain,hchain,ccd) not in seen:
                        eligible[h,hchain,ccd].add((a,achain,uid))
    check,_,_=fixed.variants(); rows={};audit=[];reasons=Counter()
    @lru_cache
    def assembly_reason(pdb,chain):
        try:
            obs=fixed.original.core.obstructions(fixed.original.state(pdb,chain))
        except KeyError as exc:
            if exc.args[0] in fixed.original.core.RADII or not str(exc.args[0]).isupper():raise
            return 'unsupported_obstruction_element_'+str(exc.args[0])
        return 'qualified_reference' if obs and all(len(x)<=limits['max_assembly_heavy_atoms'] for x,_ in obs.values()) else 'assembly_resource_limit'

    for i,((h,hc,ccd),comparisons) in enumerate(sorted(eligible.items()),1):
        proto=dict(apo=h,holo=h,apo_chain=hc,holo_chain=hc,ligand=ccd)
        try:
            sites=fixed.nominate(proto)
        except (ValueError,KeyError) as exc:
            audit.append(dict(reference=[h,hc,ccd],decision='reference_unavailable',detail=str(exc)))
            continue
        if not 1<=len(sites)<=8:
            audit.append(dict(reference=[h,hc,ccd],decision='no_associated_instance' if not sites else 'instance_multiplicity_resource_limit'))
            continue
        complete=[]
        for site in sites:
            outcome=fixed.attempt(check,dict(proto,ligand_instance=site),limits)
            reason=outcome.get('result',{}).get('reason',outcome.get('reason'))
            if reason=='aperture_below_frozen_margin':reason=assembly_reason(h,hc)
            identity=prior.source.instance(site)
            audit.append(dict(reference=[h,hc,ccd],instance=list(identity),decision=reason))
            if reason=='qualified_reference':complete.append(list(identity))
        if complete:
            for a,ac,uid in sorted(comparisons):
                key=idx.source.digest('|'.join((a,h,ac,hc,ccd)))
                rows[key]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=ccd,uniprot_id=uid,
                    cohort=NAME,physical_sampling_sha256=key,source_instances=sorted(complete))
        if i%100==0:print('REFERENCE_QC',i,len(eligible),len(rows),flush=True)
    sample=[rows[k] for k in sorted(rows)]
    for r in audit:reasons[r['decision']]+=1
    write_jsonl(OUT/'reference_quality.jsonl',audit);freeze(EXP/'source_sample.json',sample)
    dump(OUT/'selection.json',dict(parent_cohorts=len(PARENTS),source_physical_pairs=len({tuple(sorted(p[:2])) for p in parents}),
        source_PDB=len(ids),new_possible_specs=sum(map(len,eligible.values())),unexamined_reference_chain_CCD=len(eligible),
        selected_specs=len(sample),qualified_reference_instances=reasons['qualified_reference'],reference_qc_reasons=dict(reasons),
        selected_physical_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in sample}),remaining=0))
    print('ASSOCIATED_CCD',load(OUT/'selection.json'),flush=True)
    taxa=idx.parent.motion.TAXA|set(prior.CROPS)|set(load(catalog.EXP/'source_taxa.json'))
    with patch.object(idx.parent.motion,'TAXA',taxa):
        census.family_and_geometry(EXP,OUT,RES,entries,origin,lambda r,site:list(prior.source.instance(site)) in r['source_instances'])
    print(NAME,load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
