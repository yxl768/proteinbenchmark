"""Prospectively remeasure published CryptoSite examples and exact experimental siblings."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
import re
from unittest.mock import patch

from Bio import SeqIO
import pdfplumber

from conformation_grounding.io import ROOT, dump, fetch, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import strict_released_siblings_20261121 as previous
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_cryptosite_curated_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
ORIGIN='CryptoSite author tables S1 and S5 and unexamined exact deposited siblings of explicitly identified reference ligands'
PDF=ROOT/'resources/strict_cryptosite_20261121/cimermancic_2016.pdf'
SOURCE='https://salilab.org/pdf/Cimermancic_JMolBiol_2016.pdf'


def tables():
    fetch(SOURCE,PDF,'c09efb7aadbbf50aa3291c5ade200b97bbec22f0ea47af50b7e36cdd20560da0')
    rows=[]
    with pdfplumber.open(PDF) as doc:
        for n,name,total in ((35,'S1',79),(39,'S5',14)):
            page=doc.pages[n]
            text=page.extract_text(x_tolerance=.6)
            assert ('Table '+name+':') in text
            subset=[]
            for line in text.splitlines():
                tokens=line.split()
                if not tokens or not re.fullmatch(r'[1-9][A-Z0-9]{4}',tokens[0]):continue
                a,h,l=tokens[:3]
                assert re.fullmatch(r'[1-9][A-Z0-9]{4}(?:/[1-9][A-Z0-9]{4})*',h) and re.fullmatch(r'[A-Z0-9]{1,3}(?:/[A-Z0-9]{1,3})*',l)
                subset.append(dict(author_table=name,apo=a,holo=h,ligand=l))
            assert len(subset)==total
            rows.extend(subset)
    assert len(rows)==93
    return rows


def run():
    previous_data=previous.recovered
    census=previous_data.release.recent.census;idx=census.idx;family=idx.parent.base.family;fixed=previous.earlier.source.fixed
    author=tables()
    historical=ROOT/'review/remaining_units_20261120/latest_verified.json'
    earlier_names=(*previous_data.release.evidence.COHORTS,previous_data.NAME,previous.NAME)
    prior_files=[ROOT/'review'/n/'geometry_cases.jsonl' for n in earlier_names]
    census.register(EXP,ORIGIN,dict(code_sha256=sha256(__file__),published_reference_pdf=sha256(PDF),publication=SOURCE,
        source_paths={p.relative_to(ROOT).as_posix():sha256(p) for p in [*prior_files,historical]},
        selection='All 93 author rows on both printed tables. Single-CCD rows with unambiguous author chains, only original model-organism or natural metabolic examples. Exclude prior exposed PDBs/families/MMseqs matches and previously measured directed chain/CCDs. For a viable reference take all RCSB siblings of the exact deposited chemical sequence and accessory protein entities, X-ray <=2.5 A, including repeated CCDs. Clean reference requires initial ligand-associated distance, original atom, occupancy, alternate, local-anchor and assembly QC. Freeze every viable fixed site before comparing the two states. Diffraction source labels only nominate an experimental pair; new opening or closing requires the original two-alignment, chain/assembly and parameter grid with chemistry QA. The source paper training/test partition does not define the benchmark split.'))
    freeze(EXP/'author_rows.json',author)
    # An identical measured direction is counted only once even if published in both datasets.
    measured=set()
    for p in prior_files:
        measured.update(previous.earlier.unit(r['candidate']) for r in read_jsonl(p))
    for path,digest in load(historical)['strict_pockets']['inputs_sha256'].items():
        if not path.endswith('.jsonl') or path.endswith('/measurements.jsonl'):continue
        p=ROOT/path;assert sha256(p)==digest
        measured.update(previous.earlier.unit(r['candidate']) for r in read_jsonl(p) if 'candidate' in r)
    registry=load(EXP/'exclusion_registry.json');exposed=set(registry['PDB']);excluded_ecod=set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    exposed_sequences={str(v.seq) for v in SeqIO.parse(EXP/'excluded_sequences.fasta','fasta')}
    ids={r['apo'][:4] for r in author}|{h[:4] for r in author for h in r['holo'].split('/')}
    entries=census.entry_metadata(RES/'published_metadata',ids)
    proteins=lambda e:[t for t in e['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein']
    uid_of=lambda t:t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []
    chains=lambda t:t['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']
    seq=idx.parent.base.bank.sequence
    chem=lambda t:''.join(t['entity_poly']['pdbx_seq_one_letter_code'].split())
    def xray(e):
        res=e['rcsb_entry_info']['resolution_combined'] or []
        return 'X-RAY DIFFRACTION' in {r['method'] for r in e['exptl']} and res and 0<min(res)<=2.5
    def target(p,ch):
        hits=[v for v in proteins(entries[p]) if ch in chains(v)]
        return hits[0] if len(hits)==1 else None
    domains=official_chain_mapper(set(entries))
    def ecod_ok(p,ch):
        keys=set(map(tuple,domains.get((p,ch),{}).get('domain_keys',[])))
        return bool(keys and not keys&excluded_ecod)
    phase=[]; refs={}
    for r in author:
        h=r['holo'][:4];ch=r['holo'][4];lig=r['ligand'];reason='candidate'
        if '/' in r['holo'] or '/' in lig:reason='compound_reference_annotation'
        elif h in exposed or h not in entries:reason='prior_or_unavailable_reference_deposit'
        elif not xray(entries[h]) or not all(idx.parent.motion.in_scope(v) for v in proteins(entries[h])):reason='reference_resolution_or_source'
        else:
            t=target(h,ch)
            if t is None or len(uid_of(t))!=1 or not 30<=len(seq(t))<=800:reason='unresolved_author_target_or_length'
            elif seq(t) in exposed_sequences or set(registry['Pfam'])&{x['rcsb_pfam_accession'] for x in t.get('pfams') or []}:reason='previous_sequence_or_Pfam'
            elif not ecod_ok(h,ch) or any(not ecod_ok(h,sorted(chains(x))[0]) for x in proteins(entries[h]) if x is not t and len(seq(x))>=80):reason='previous_or_unknown_ECOD'
            elif lig not in {x['pdbx_entity_nonpoly']['comp_id'] for x in entries[h]['nonpolymer_entities'] or []}:reason='reference_ligand_missing'
            else:refs[h,ch,lig]=t
        phase.append(dict(r,decision=reason))
    write_jsonl(OUT/'author_row_review.jsonl',phase)
    limits=load(previous_data.EXP/'protocol.json')['resource_limits'];check,_,_=fixed.variants()
    sites={};reviews=[]
    for (h,ch,lig),t in sorted(refs.items()):
        fetch('https://files.rcsb.org/download/'+h+'.cif',fixed.original.RAW/(h+'.cif'))
        p=dict(apo=h,holo=h,apo_chain=ch,holo_chain=ch,ligand=lig)
        all_sites=fixed.nominate(p)
        if not 1<=len(all_sites)<=8:
            reviews.append(dict(reference=[h,ch,lig],reason='no_unique_set_of_associated_sites',count=len(all_sites)));continue
        for s in all_sites:
            out=fixed.attempt(check,dict(p,ligand_instance=s),limits);reason=out.get('result',{}).get('reason',out.get('reason'))
            if reason=='aperture_below_frozen_margin':
                try:obs=fixed.original.core.obstructions(fixed.original.state(h,ch))
                except KeyError as exc:
                    if exc.args[0] in fixed.original.core.RADII or not str(exc.args[0]).isupper():raise
                    reason='unsupported_obstruction_element_'+str(exc.args[0])
                else:reason='complete_reference' if obs and all(len(v)<=limits['max_assembly_heavy_atoms'] for v,_ in obs.values()) else 'assembly_resource_limit'
            inst=list(previous.earlier.source.instance(s))
            reviews.append(dict(reference=[h,ch,lig],instance=inst,reason=reason))
            if reason=='complete_reference':sites.setdefault((h,ch,lig),[]).append(inst)
    write_jsonl(OUT/'reference_quality.jsonl',reviews)
    uids=sorted({uid_of(refs[k])[0] for k in sites})
    with ThreadPoolExecutor(max_workers=4) as pool:
        deposits=dict(zip(uids,pool.map(lambda uid:sorted(idx.api.search_accession(RES/'accessions',uid)),uids)))
    siblings={p for values in deposits.values() for p in values};entries.update(census.entry_metadata(RES/'sibling_metadata',siblings))
    allids=siblings|{k[0] for k in sites}
    lookup,seen=previous.domain_ranges(allids,exposed);seen.update(registry['CATH'])
    raw_map=family.mappings
    @lru_cache(None)
    def annotated(p):
        ann=deepcopy(raw_map(p));cath=ann.setdefault('CATH',{});bad=set()
        for t in proteins(entries[p]):
            for ch in chains(t):
                current_set={k for k,v in cath.items() if k.split('.')[0] in ('1','2','3','4') and any(m.get('chain_id')==ch for m in v['mappings'])}
                members=lookup[p].get(ch,[]);released={s for _,s,_ in members}
                if (released and current_set and released!=current_set) or seen&(released|current_set):bad.add(ch)
                if any(b>len(seq(t)) for _,_,segs in members for a,b in segs):bad.add(ch);continue
                for name,sf,segs in members:
                    for a,b in segs:
                        cath.setdefault(sf,{'mappings':[]})['mappings'].append(dict(chain_id=ch,start={'residue_number':a},end={'residue_number':b},domain=name,source='CATH v4.4.0 SEQRES'))
        return ann,bad
    rows={};source_ref_checks=[]
    def family_ok(p,t,ch):
        bad=annotated(p)[1]
        return ch not in bad and all(not set(chains(x))&bad for x in proteins(entries[p]) if x is not t and len(seq(x))>=80)
    def accessories(p,t):return sorted(chem(x) for x in proteins(entries[p]) if x is not t)
    for (h,hc,lig),instances in sorted(sites.items()):
        ht=refs[h,hc,lig];uid=uid_of(ht)[0]
        source_ref_checks.append(dict(reference=[h,hc,lig],CATH_prior_or_conflicting=not family_ok(h,ht,hc)))
        if not family_ok(h,ht,hc):continue
        for a in deposits[uid]:
            if a==h or a in exposed or a not in entries or not xray(entries[a]) or not all(idx.parent.motion.in_scope(v) for v in proteins(entries[a])):continue
            for t in proteins(entries[a]):
                if uid_of(t)!=[uid] or seq(t)!=seq(ht) or chem(t)!=chem(ht) or accessories(a,t)!=accessories(h,ht):continue
                for ac in sorted(chains(t)):
                    spec=(a,h,ac,hc,lig)
                    if spec in measured or not family_ok(a,t,ac):continue
                    key=idx.source.digest('|'.join(spec))
                    rows[key]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=uid,cohort=NAME,
                                   physical_sampling_sha256=key,source_instances=sorted(instances))
    freeze(EXP/'release_source_checks.json',source_ref_checks)
    sample=[rows[k] for k in sorted(rows)];freeze(EXP/'source_sample.json',sample)
    required={r[k] for r in sample for k in ('apo','holo')}
    freeze(EXP/'released_mappings.json',{p:annotated(p)[0] for p in sorted(required)})
    summary=dict(author_rows=len(author),source_PDB=len(ids),retrieved_PDB=len(entries.keys()&ids),eligible_reference_CCDs=len(refs),
        source_reasons=dict(Counter(r['decision'] for r in phase)),reference_atom_reasons=dict(Counter(r['reason'] for r in reviews)),
        clean_reference_CCDs=len(sites),clean_reference_accessions=len(uids),sibling_deposits=len(siblings),selected_specs=len(sample),
        selected_physical_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in sample}))
    dump(OUT/'selection.json',summary);print('CRYPTOSITE',summary,flush=True)
    with patch.object(family,'mappings',lambda p:annotated(p)[0]):
        census.family_and_geometry(EXP,OUT,RES,entries,ORIGIN,lambda r,s:list(previous.earlier.source.instance(s)) in r['source_instances'])
    print('CRYPTOSITE_DONE',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
