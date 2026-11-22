"""Test exact deposited siblings in the newly classified families and published lipid-transfer examples."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
from itertools import permutations
import json
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT, dump, fetch, load, read_jsonl, sha256, write_jsonl
from evaluation import strict_cath_released_20261121 as recovered
from evaluation import strict_all_reference_states_20261121 as earlier
from evaluation.pocket_family_blind_20261115 import freeze

NAME = 'strict_released_siblings_20261121'
EXP, OUT, RES = (ROOT / p / NAME for p in ('experiments', 'review', 'resources'))
ORIGIN = 'All deposited exact siblings for newly CATH-qualified targets and two published lipid-transfer proteins'
LITERATURE = {'P49638':'https://doi.org/10.1016/S0022-2836(03)00724-1', 'P33324':'https://www.rcsb.org/structure/3B7N'}


def domain_ranges(wanted, exposed):
    release = recovered.release
    table = release.RES/'cath-domain-list.txt'
    bounds = release.RES/'cath-domain-boundaries-seqreschopping.txt'
    for p in (table,bounds):
        assert sha256(p)==load(p.with_suffix('.txt.source.json'))['sha256']
    families={}; seen=set()
    with table.open(encoding='ascii') as stream:
        for line in stream:
            pid=line[:4].upper()
            if pid not in wanted and pid not in exposed:continue
            columns=line.split()
            if columns[1] not in ('1','2','3','4'):continue
            sf='.'.join(columns[1:5])
            if pid in exposed:seen.add(sf)
            if pid in wanted:families[columns[0]]=sf
    groups=defaultdict(lambda:defaultdict(list))
    with bounds.open(encoding='ascii') as stream:
        for line in stream:
            if line[:4].upper() not in wanted:continue
            domain,segments=line.split()
            if domain not in families:continue
            parts=[tuple(map(int,v.split('-'))) for v in segments.split(',')]
            assert all(len(p)==2 and 1<=p[0]<=p[1] for p in parts)
            groups[domain[:4].upper()][domain[4]].append((domain,families[domain],parts))
    return groups,seen


def run():
    census=recovered.release.recent.census
    idx, fixed, family=census.idx,earlier.source.fixed,census.idx.parent.base.family
    seeds=recovered.EXP/'ecod_qualified_candidates.json'
    named=(*recovered.release.evidence.COHORTS,recovered.NAME)
    files=[ROOT/'experiments'/n/'source_sample.json' for n in named]
    historical=ROOT/'review/remaining_units_20261120/latest_verified.json'
    original=EXP/'implementation_original.py'
    assert original.is_file()
    census.register(EXP,ORIGIN,dict(code_sha256=sha256(original),
        provenance={p.relative_to(ROOT).as_posix():sha256(p) for p in (seeds,historical,*files,recovered.EXP/'protocol.json')},
        literature=LITERATURE,released_annotations=load(recovered.release.OUT/'summary.json')['direct_release_sources'],
        selection='Use every RCSB sibling of the formally recovered exact targets and the human alpha-tocopherol and yeast Sfh1 literature targets. Require distinct diffraction entries at up to 2.5 A and an identical deposited complete canonical and chemical target sequence, accession and accessory protein-entity sequence multiset. Enumerate both directions, all chain copies, all nonbuffer CCDs including common CCDs. Remove earlier directed chain/CCDs. Before measuring any comparison freeze every fully occupied complete reference instance passing the original reference-only quality/assembly checks. Check all original Pfam, ECOD, sequence, partner and site rules. Read both old CATH mappings and current classified CATH v4.4 SEQRES intervals; reject an inconsistent classified source, out-of-range released interval or a historical superfamily on either target or folded partner. No passing reference-with-itself comparison, fixed number of registrations or inference output contributes to new cases.'))
    uids=sorted({r['uniprot_id'] for r in load(seeds)}|set(LITERATURE))
    with ThreadPoolExecutor(max_workers=4) as pool:
        deposits=dict(zip(uids,pool.map(lambda uid: sorted(idx.api.search_accession(RES/'accessions',uid)),uids)))
    ids={p for results in deposits.values() for p in results}
    entries=census.entry_metadata(RES/'metadata',ids);assert ids==set(entries)
    registry=load(EXP/'exclusion_registry.json'); exposed=set(registry['PDB'])
    groups,previous=domain_ranges(ids,exposed); previous.update(registry['CATH'])
    assert len(previous)==load(recovered.release.OUT/'summary.json')['excluded_classified_superfamilies']
    old=family.mappings
    sources={}

    @lru_cache(None)
    def overlay(p):
        data=deepcopy(old(p)); primary=family.RES/'mappings'/(p+'.json')
        assert sha256(primary)==load(primary.with_suffix('.source.json'))['sha256']
        cath=data.setdefault('CATH',{}); conflicts=set()
        for protein in entries[p]['polymer_entities'] or []:
            if protein['entity_poly']['rcsb_entity_polymer_type']!='Protein':continue
            length=len(idx.parent.base.bank.sequence(protein))
            for ch in protein['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']:
                old_set={sf for sf,v in cath.items() if sf.split('.')[0] in ('1','2','3','4')
                         and any(m.get('chain_id')==ch for m in v['mappings'])}
                members=groups[p].get(ch,[])
                newer={sf for _,sf,_ in members}
                if (old_set and newer and old_set!=newer) or previous&(old_set|newer):
                    conflicts.add(ch)
                if any(b>length for _,_,segments in members for a,b in segments):
                    conflicts.add(ch);continue
                for name,sf,segments in members:
                    for a,b in segments:
                        cath.setdefault(sf,{'mappings':[]})['mappings'].append(dict(chain_id=ch,start={'residue_number':a},
                            end={'residue_number':b},domain=name,source='CATH v4.4.0 SEQRES'))
        sources[p]=dict(PDBe_sha256=sha256(primary),release_domains=groups[p],excluded_chains=sorted(conflicts))
        return data,conflicts

    visited=set()
    for p in files:visited.update(earlier.unit(r) for r in load(p))
    for ref,digest in load(historical)['strict_pockets']['inputs_sha256'].items():
        if ref.endswith('.jsonl') and not ref.endswith('/measurements.jsonl'):
            p=ROOT/ref;assert sha256(p)==digest
            visited.update(earlier.unit(r['candidate']) for r in read_jsonl(p) if 'candidate' in r)
    solvents=idx.source.BUFFERS|idx.parent.motion.continuous.SOLVENT_CODES
    accession_groups=defaultdict(list)
    for uid,values in deposits.items():
        for pdb in values:
            if pdb in exposed:continue
            e=entries[pdb]; res=e['rcsb_entry_info']['resolution_combined'] or []
            if 'X-RAY DIFFRACTION' not in {m['method'] for m in e['exptl']} or not res or not 0<min(res)<=2.5:continue
            proteins=[t for t in e['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein']
            if not all(idx.parent.motion.in_scope(t) for t in proteins):continue
            chem=lambda t:''.join(t['entity_poly']['pdbx_seq_one_letter_code'].split())
            codes=sorted({s['pdbx_entity_nonpoly']['comp_id'] for s in e['nonpolymer_entities'] or []}-solvents)
            for t in proteins:
                ident=t['rcsb_polymer_entity_container_identifiers']
                if (ident['uniprot_ids'] or [])!=[uid]:continue
                seq=idx.parent.base.bank.sequence(t)
                if not 30<=len(seq)<=800:continue
                partners=tuple(sorted(chem(v) for v in proteins if v is not t))
                _,rejected=overlay(pdb)
                if any(set(v['rcsb_polymer_entity_container_identifiers']['auth_asym_ids'])&rejected for v in proteins
                       if v is not t and len(idx.parent.base.bank.sequence(v))>=80):continue
                chains=tuple(sorted(set(ident['auth_asym_ids'])-rejected))
                if chains:accession_groups[uid,seq,chem(t),partners].append((pdb,chains,codes))
    eligible=defaultdict(set)
    for (uid,_,__,___),units in accession_groups.items():
        for (a,ac_set,_),(h,hc_set,ligands) in permutations(units,2):
            if a==h:continue
            for ac in ac_set:
                for hc in hc_set:
                    for lig in ligands:
                        if re.fullmatch(r'[A-Z0-9]{1,3}',lig) and (a,h,ac,hc,lig) not in visited:
                            eligible[h,hc,lig].add((a,ac,uid))
    freeze(EXP/'release_decisions.json',json.loads(json.dumps(sources)))
    freeze(EXP/'compared_reference_units.json',[dict(unit=list(k),matches=list(map(list,sorted(v)))) for k,v in sorted(eligible.items())])
    freeze(EXP/'replay_note.json',dict(registered_code=sha256(original),replay_code=sha256(__file__),
        reason='Normalize Python tuples to the JSON lists already on disk when replaying the two nomination tables. The selection, atom checks and saved tables are unchanged.'))
    pids={h for h,_,_ in eligible}
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths=list(pool.map(lambda p:fetch('https://files.rcsb.org/download/'+p+'.cif',fixed.original.RAW/(p+'.cif')),sorted(pids)))
    freeze(EXP/'reference_coordinates_sha256.json',{p.name:sha256(p) for p in paths})
    limits=load(recovered.EXP/'protocol.json')['resource_limits'];verify,_,_=fixed.variants()
    cache={}; audits=[]; accepted={}
    for (h,hc,lig),comparisons in sorted(eligible.items()):
        proto=dict(apo=h,holo=h,apo_chain=hc,holo_chain=hc,ligand=lig)
        try:sites=fixed.nominate(proto)
        except (KeyError,ValueError) as exc:
            audits.append(dict(reference=[h,hc,lig],reason='reference_unavailable',detail=str(exc)));continue
        if not 1<=len(sites)<=8:
            audits.append(dict(reference=[h,hc,lig],reason='no_associated_instance' if not sites else 'instance_multiplicity_resource_limit'));continue
        complete=[]
        for site in sites:
            trial=fixed.attempt(verify,dict(proto,ligand_instance=site),limits)
            reason=trial.get('result',{}).get('reason',trial.get('reason'))
            if reason=='aperture_below_frozen_margin':
                if (h,hc) not in cache:
                    try: env=fixed.original.core.obstructions(fixed.original.state(h,hc))
                    except KeyError as exc:
                        if exc.args[0] in fixed.original.core.RADII or not str(exc.args[0]).isupper():raise
                        cache[h,hc]='unsupported_obstruction_element_'+str(exc.args[0])
                    else:cache[h,hc]='qualified_reference' if env and all(len(x)<=limits['max_assembly_heavy_atoms'] for x,_ in env.values()) else 'assembly_resource_limit'
                reason=cache[h,hc]
            instance=list(earlier.source.instance(site))
            audits.append(dict(reference=[h,hc,lig],instance=instance,reason=reason))
            if reason=='qualified_reference':complete.append(instance)
        for a,ac,uid in comparisons if complete else []:
            key=idx.source.digest('|'.join((a,h,ac,hc,lig)))
            accepted[key]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=uid,cohort=NAME,
                               physical_sampling_sha256=key,source_instances=sorted(complete))
    write_jsonl(OUT/'reference_quality.jsonl',audits)
    rows=[accepted[k] for k in sorted(accepted)];freeze(EXP/'source_sample.json',rows)
    selection=dict(accessions=uids,accession_deposits={k:len(v) for k,v in deposits.items()},distinct_PDB=len(ids),
         new_possible_specs=sum(map(len,eligible.values())),new_reference_chain_CCD=len(eligible),
         unique_reference_instances=sum('instance' in r for r in audits),reasons=dict(Counter(r['reason'] for r in audits)),
         selected_specs=len(rows),selected_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in rows}))
    dump(OUT/'selection.json',selection);print('RELEASE_SIBLINGS',selection,flush=True)
    with patch.object(family,'mappings',lambda p:overlay(p)[0]):
        census.family_and_geometry(EXP,OUT,RES,entries,ORIGIN,lambda r,s:list(earlier.source.instance(s)) in r['source_instances'])
    print('STRICT_RESULTS',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
