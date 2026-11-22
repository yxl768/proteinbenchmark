"""Check two independently curated public experimental pair lists with the frozen pocket assay."""
import argparse
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from pathlib import PurePosixPath
import re
import tarfile
from unittest.mock import patch

from Bio import SeqIO
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import strict_ahoj_enzyme_species_20261121 as enzymes
from evaluation import strict_rcsb_census_20261121 as census
from evaluation import strict_reaudit_evidence_20261121 as evidence
from evaluation import strict_released_siblings_20261121 as siblings
from evaluation.pocket_family_blind_20261115 import freeze


STUDIES = {
    'cazyme': ('strict_cazyme_pairs_20261122', 'Alonso-Gil experimental CAZyme apo and sugar-bound lists', 'https://doi.org/10.1080/07391102.2026.2655805'),
    'd3pm': ('strict_d3pm_archive_20261122', 'Experimental D3PM chain pairs in the SBAlign author deposit', 'https://doi.org/10.5281/zenodo.8066711'),
}


def source_pairs(study, res):
    if study == 'd3pm':
        archive = res/'d3pm_processed.tar.gz'
        assert sha256(archive) == load(archive.with_suffix('.gz.source.json'))['sha256']
        assert load(archive.with_suffix('.gz.source.json'))['source_checksum'] == 'md5:463b41d5ecba77aecaae412834c7d73b'
        author_code = res/'prepare_dataset.py'
        assert sha256(author_code) == load(author_code.with_suffix('.py.source.json'))['sha256']
        assert "[['Structure_apo', 'Structure_bound']]" in author_code.read_text()
        groups = {}
        with tarfile.open(archive, 'r:gz') as stream:
            for member in stream:
                if not member.isfile():
                    continue
                name = PurePosixPath(member.name)
                a, ac, b, bc = name.stem.split('_')
                assert name.suffix == '.pt' and all(re.fullmatch('[0-9][A-Za-z0-9]{3}', p) for p in (a, b))
                groups.setdefault((a.upper(), ac, b.upper(), bc), []).append(name.parent.name)
        return groups, {archive.name:sha256(archive),author_code.name:sha256(author_code)}
    from openpyxl import load_workbook
    path = res/'Apo-holo-exo.xlsx'
    secondary = res/'Apo-holo.xlsx'
    primary_rows = list(load_workbook(path, read_only=True, data_only=True).active.values)
    other_rows = list(load_workbook(secondary, read_only=True, data_only=True).active.values)
    assert primary_rows[0][:3] == ('Family', 'Apo', 'Holo') and other_rows[0][:3] == ('Apo', 'Holo', 'Family')
    pairs = {}
    for family,a,b,*_ in primary_rows[1:]:
        assert isinstance(family,int) and all(re.fullmatch('[0-9][A-Za-z0-9]{3}', p.strip()) for p in (a,b)),(family,a,b)
        pairs.setdefault((a.strip().upper(),None,b.strip().upper(),None),[]).append(str(family))
    for a,b,family,*_ in other_rows[1:]:
        if isinstance(a,str) and isinstance(b,str) and all(re.fullmatch('[0-9][A-Za-z0-9]{3}',p.strip()) for p in (a,b)):
            key=(a.strip().upper(),None,b.strip().upper(),None)
            pairs.setdefault(key,[]).append('first_table_'+str(family))
    sources={p.name:sha256(p) for p in (path,secondary)}
    for p in sorted(res.glob('*.rar')):
        rec=load(p.with_suffix('.rar.source.json'))
        assert sha256(p)==rec['sha256']
        sources[p.name]=rec['sha256']
    assert sum(n.endswith('.rar') for n in sources)==3
    return pairs,sources


def run(study):
    name,origin,url=STUDIES[study]
    exp,out,res=(ROOT/d/name for d in ('experiments','review','resources'))
    pairs,source=source_pairs(study,res)
    idx=census.idx
    family=idx.parent.base.family
    green=enzymes.ahoj.plants
    taxa=set(map(int,load(enzymes.EXP/'source_taxa.json')['taxa']))|idx.parent.motion.TAXA|set(green.crop.CROPS)|set(map(int,load(green.EXP/'source_taxa_and_entries.json')['taxa']))
    cohort_names=(*evidence.COHORTS,*evidence.FORMAL_RECOVERIES,'strict_food_lipases_20261122','strict_gate_carriers_20261122')
    old_files=[ROOT/'experiments'/n/'source_sample.json' for n in cohort_names]
    history=ROOT/'review/remaining_units_20261120/latest_verified.json'
    census.register(exp,origin,dict(source=url,files=source,implementation=sha256(__file__),taxa=sorted(taxa),
        previous={str(p.relative_to(ROOT).as_posix()):sha256(p) for p in [history,*old_files]},
        design='All author-listed pairs irrespective of motion magnitude or model output. Start with separately deposited experimental PDB entries. Require matching accession, canonical and deposited chemical constructs for the target and all protein partners, original paper chain IDs where available and all chain copies where unspecified. For both studies take all nonbuffer single CCD ligands in the bound state absent from the free state. Keep the existing resolution, sequence/MMseqs, ECOD H, Pfam, released CATH plus compatible PDBe, heavy atom occupancy, biological assembly, aperture, volume, accessibility and sensitivity rules. Limit atom processing to the registered ordinary metabolic, nutrient-binding and carbohydrate-processing proteins. Author motion and sugar-binding labels never supply benchmark truth. The D3PM archive is used only for public experimental identifiers.'))
    freeze(exp/'public_pairs.json',[dict(apo=a,apo_chain=ac,holo=b,holo_chain=bc,source_rows=refs) for (a,ac,b,bc),refs in sorted(pairs.items())])
    previous={siblings.earlier.unit(r) for p in old_files for r in load(p)}
    for f,h in load(history)['strict_pockets']['inputs_sha256'].items():
        if f.endswith('.jsonl') and not f.endswith('/measurements.jsonl'):
            assert sha256(ROOT/f)==h
            previous.update(siblings.earlier.unit(r['candidate']) for r in read_jsonl(ROOT/f) if 'candidate' in r)
    reg=load(exp/'exclusion_registry.json')
    oldp=set(reg['PDB']);oldpf=set(reg['Pfam']);old_ecod=set(map(tuple,load(exp/'excluded_ECOD_H.json')))
    oldseq={str(r.seq) for r in SeqIO.parse(exp/'excluded_sequences.fasta','fasta')}
    ids={p for a,_,b,_ in pairs for p in (a,b)}
    Ec=official_chain_mapper(ids)
    released,excluded_cath=siblings.domain_ranges(ids,oldp);excluded_cath.update(reg['CATH'])
    def ecod_ok(p,c):
        keys=idx.parent.base.ecod_keys(Ec,p,c)
        return keys if keys and not (keys&old_ecod) else set()
    # For published chain IDs, classify their family first. Other stages require entry metadata only for surviving pairs.
    def upfront(a,ac,b,bc):
        if a==b or {a,b}&oldp:return 'same_or_historical_deposit'
        if ac is not None and (not ecod_ok(a,ac) or ecod_ok(a,ac)!=ecod_ok(b,bc)):return 'unclassified_historical_or_distinct_ECOD'
        return None
    needed={p for key in pairs if upfront(*key) is None for p in (key[0],key[2])}
    entries=census.entry_metadata(res/'metadata',needed)
    def proteins(e):
        return [t for t in e['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein']
    def allowed(t):
        tax={z['ncbi_taxonomy_id'] for z in t['rcsb_entity_source_organism'] or []}
        desc=t['rcsb_polymer_entity']['pdbx_description'] or ''
        return bool(tax and tax<=taxa and re.search(enzymes.ANNOTATION+r'|glycosidase|glucosidase|galactosidase|mannosidase|fucosidase|arabinosidase|arabinosyl|glucanase|saccharidase|fructosidase|hydrolase',desc,re.I) and not re.search(green.EXCLUDE,desc,re.I))
    def chem(t):
        return (tuple(sorted(t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])),
                idx.parent.base.bank.sequence(t),''.join(t['entity_poly']['pdbx_seq_one_letter_code'].split()))
    raw_map=family.mappings
    @lru_cache(None)
    def domains(p):
        mapped=deepcopy(raw_map(p));cath=mapped.setdefault('CATH',{});reject=set()
        for t in proteins(entries[p]):
            for ch in t['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']:
                online={k for k,v in cath.items() if k.split('.')[0] in {'1','2','3','4'} and any(m.get('chain_id')==ch for m in v['mappings'])}
                ds=released[p].get(ch,[]);official={sf for _,sf,_ in ds}
                if ((online and official and online!=official) or (online|official)&excluded_cath
                    or any(b>len(chem(t)[1]) for _,_,ranges in ds for _,b in ranges)):
                    reject.add(ch);continue
                for dom,sf,ranges in ds:
                    for a,b in ranges:
                        cath.setdefault(sf,{'mappings':[]})['mappings'].append(dict(chain_id=ch,domain=dom,start={'residue_number':a},end={'residue_number':b},source='CATH v4.4.0 SEQRES'))
        return mapped,reject
    solvents=idx.source.BUFFERS|idx.parent.motion.continuous.SOLVENT_CODES
    def qualify(a,ac,b,bc):
        reason=upfront(a,ac,b,bc)
        if reason:return reason,[],{}
        if not {a,b}<=entries.keys():return 'obsolete_or_unavailable',[],{}
        both=[entries[a],entries[b]]
        if not all(any(m['method']=='X-RAY DIFFRACTION' for m in e['exptl']) and e['rcsb_entry_info']['resolution_combined']
                   and 0<min(e['rcsb_entry_info']['resolution_combined'])<=2.5 for e in both):return 'method_or_resolution',[],{}
        pa,pb=[proteins(e) for e in both]
        if not (pa and pb and all(map(allowed,pa+pb))):return 'source_or_function',[],{}
        if sorted(map(chem,pa))!=sorted(map(chem,pb)):return 'unequal_protein_constructs',[],{}
        la,lb=[{v['pdbx_entity_nonpoly']['comp_id'] for v in e['nonpolymer_entities'] or []} for e in both]
        ccd=sorted(v for v in lb-la-solvents if re.fullmatch('[A-Z0-9]{1,3}',v))
        if not ccd:return 'no_bound_specific_single_CCD',[],{}
        checks=Counter();specs=[]
        for x in pa:
            for y in pb:
                u,seq,k=chem(y)
                if len(u)!=1 or chem(x)!=(u,seq,k) or seq in oldseq or not 30<=len(seq)<=800:
                    checks['target_chemistry_length_or_seen_sequence']+=1;continue
                if any({v['rcsb_pfam_accession'] for v in t['pfams'] or []}&oldpf for t in (x,y)):
                    checks['historical_Pfam']+=1;continue
                for left in x['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']:
                    for right in y['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']:
                        if (ac is not None and ac!=left) or (bc is not None and bc!=right):continue
                        if not ecod_ok(a,left) or ecod_ok(a,left)!=ecod_ok(b,right):
                            checks['historical_distinct_or_unresolved_ECOD']+=1;continue
                        if domains(a)[1] or domains(b)[1]:
                            checks['incompatible_or_historical_CATH']+=1;continue
                        for ligand in ccd:
                            key=(a,b,left,right,ligand)
                            if key in previous:checks['previous_direction_chain_CCD']+=1;continue
                            specs.append(dict(zip(('apo','holo','apo_chain','holo_chain','ligand'),key),
                                uniprot_id=u[0],cohort=name,physical_sampling_sha256=idx.source.digest('|'.join(key))))
        return ('registered' if specs else 'chain_or_family_gate'),specs,dict(checks)
    audit=[];sample={}
    for (a,ac,b,bc),refs in sorted(pairs.items()):
        reason,specs,checks=qualify(a,ac,b,bc)
        sample.update((r['physical_sampling_sha256'],r) for r in specs)
        audit.append(dict(apo=a,apo_chain=ac,holo=b,holo_chain=bc,source_rows=refs,reason=reason,chain_checks=checks,specs=len(specs)))
    freeze(exp/'source_sample.json',[sample[k] for k in sorted(sample)])
    write_jsonl(out/'author_pairs.jsonl',audit)
    summary=dict(author_chain_pairs=len(pairs),physical_source_pairs=len({tuple(sorted((a,b))) for a,_,b,_ in pairs}),
        source_entries=len(ids),requested_metadata=len(needed),fetched_metadata=len(entries),registered_specs=len(sample),
        registered_physical_pairs=len({tuple(sorted((s['apo'],s['holo']))) for s in sample.values()}),reasons=dict(Counter(r['reason'] for r in audit)))
    dump(out/'selection.json',summary);print('PUBLIC_PAIR_SCREEN',name,summary,flush=True)
    with patch.object(family,'mappings',lambda p:domains(p)[0]),patch.object(idx.parent.motion,'in_scope',allowed):
        census.family_and_geometry(exp,out,res,entries,origin)
    print('MEASURED',name,load(out/'summary.json'),flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('study',choices=STUDIES);run(arg.parse_args().study)
