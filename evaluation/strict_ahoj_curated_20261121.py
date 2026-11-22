"""Test explicit full-pocket AHoJ-DB nominations using the original PDB geometries."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
from functools import lru_cache
from io import TextIOWrapper
import json
import re
from unittest.mock import patch
from zipfile import ZipFile

from Bio import SeqIO
from conformation_grounding.io import ROOT, dump, fetch, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import strict_green_metabolism_20261121 as plants
from evaluation import strict_plinder_20261121 as pl
from evaluation import strict_released_siblings_20261121 as sibling
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_ahoj_curated_20261121'
EXP,OUT,RES=(ROOT/p/NAME for p in ('experiments','review','resources'))
INDEX=RES/'ahojdb_v1_subset2.zip'
URL='https://apoholo.cz/api/db/archive/download/v1/parsing_v6a1_647batches_517442jobs_100mpdrsd_4.5res_1fullpockets.zip'
ORIGIN='AHoJ-DB full-pocket subset 2 nominations, published APS/HPS measurements and original diffraction coordinates'
CAP_REFERENCES=10
CAP_PER_ROLE=4
REGISTERED=EXP/'implementation_registered.py'


def run(remaining_from=None):
    census=pl.census;idx=census.idx;fixed=sibling.earlier.source.fixed;family=idx.parent.base.family
    previous=(*plants.evidence.COHORTS,sibling.recovered.NAME,sibling.NAME,'strict_cryptosite_curated_20261121',plants.NAME)
    sources=[ROOT/'experiments'/n/'source_sample.json' for n in previous]
    history=ROOT/'review/remaining_units_20261120/latest_verified.json'
    tax_path=plants.EXP/'source_taxa_and_entries.json'
    taxa=idx.parent.motion.TAXA|set(plants.crop.CROPS)|set(map(int,load(tax_path)['taxa']))
    fetch(URL,INDEX,'da0ec9b09e25d60c023fdf87965adc8480ff75e6e8f044cdd0bda06ee3a0c975')
    idx_files={n:sha256(pl.src.get_table(n)) for n in (pl.METADATA,pl.CHAINS)}
    if remaining_from:
        parent_pool=remaining_from/'eligible_references.json';parent_selected=remaining_from/'selected_references.json'
        freeze(EXP/'remainder_protocol.json',dict(pool=sha256(parent_pool),tested=sha256(parent_selected),
            first_implementation=sha256(REGISTERED),implementation=sha256(__file__),
            selection='Every remaining reference in the original frozen pool, same source coordinates, comparison cap and thresholds.'))
    census.register(EXP,ORIGIN,dict(source_archive=URL,archive_sha256=sha256(INDEX),PLINDER=idx_files,
        source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in [*sources,history,tax_path]},
        code_sha256=sha256(__file__) if remaining_from else sha256(REGISTERED),previous_criteria_source=sha256(plants.__file__),
        protocol='Use all author rows in query_summaries.csv from the published full-pocket subset which report an apo match. Require a single target chain and a named single ligand residue. Use experimental X-ray entries <=2.5 A, model species and ordinary metabolic/photochemical annotations for all protein entities. Require both chains >=95% observed, exact UniProt, canonical and full chemical sequences, previously unseen matching ECOD H and >=80% released CATH coverage with no historic superfamily. Exclude previously registered directional chain/CCD specs; do not select on local two-state geometry or LLM outcomes. Rank reference sites by lower resolution number, more source apo matches, then key. Round robin across accession and ligand with at most ten references per novel domain signature. Before comparisons, check the explicit reference instance using the original atom/occupancy/assembly rules. In the public current AHoJ-DB query output, require an exact candidate chain, 100% pocket mapping and zero unobserved mapped residues. Pick up to four apo and four holo results per reference by descending deposited-source pocket RMSD with digest ties. Reject inconsistent current and released CATH sources or previously used domain in a target or folded partner. Independently recalculate the original benchmark aperture, volume, access and sensitivity for all admitted explicit sites. Record unretrievable source data separately.'))
    previous_keys={sibling.earlier.unit(r) for p in sources for r in load(p)}
    for k,h in load(history)['strict_pockets']['inputs_sha256'].items():
        if not k.endswith('.jsonl') or k.endswith('/measurements.jsonl'):continue
        p=ROOT/k;assert sha256(p)==h
        previous_keys.update(sibling.earlier.unit(r['candidate']) for r in read_jsonl(p) if 'candidate' in r)
    registry=load(EXP/'exclusion_registry.json');occupied=set(registry['PDB'])
    excluded=set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    seen_seqs={str(s.seq) for s in SeqIO.parse(EXP/'excluded_sequences.fasta','fasta')}
    solvents=idx.source.BUFFERS|idx.parent.motion.continuous.SOLVENT_CODES
    resolution={}
    for r in pl.batches(pl.METADATA,['entry_pdb_id','entry_source_taxonomy_ids','entry_determination_method','entry_resolution']):
        p=r['entry_pdb_id'].upper();t=set(r['entry_source_taxonomy_ids'] or [])
        if p not in occupied and t and t<=taxa and r['entry_determination_method']=='X-RAY DIFFRACTION' and r['entry_resolution'] and 0<r['entry_resolution']<=2.5:
            resolution[p]=r['entry_resolution']
    by_chain={};siblings=defaultdict(set)
    cols=['entry_pdb_id','chain_auth_id','chain_sequence','chain_sequence_noncanonical','chain_receptor_type','chain_uniprot_ids','chain_num_unresolved_residues']
    for r in pl.batches(pl.CHAINS,cols):
        p=r['entry_pdb_id'].upper();uids=r['chain_uniprot_ids'] or [];s=r['chain_sequence'];chem=r['chain_sequence_noncanonical'];n=r['chain_num_unresolved_residues']
        if p not in resolution or r['chain_receptor_type']!='protein' or len(uids)!=1 or not s or not chem or not 30<=len(s)<=800 or s in seen_seqs or n is None or not 0<=n*20<=len(s):continue
        pos=p,r['chain_auth_id'];construct=uids[0],s,chem
        assert pos not in by_chain or by_chain[pos]==construct
        by_chain[pos]=construct;siblings[construct].add(pos)
    refs=[];total=0
    with ZipFile(INDEX) as z, z.open('query_summaries.csv') as f:
        assert z.testzip() is None
        for r in csv.DictReader(TextIOWrapper(f,encoding='utf-8-sig')):
            total+=1;q=r['ahoj_query'].split();h=r['qstruct'].upper();hc=r['qchains3'];code=r['qlig'];uid=r['qUNPs'];n=int(r['num_apo_pockets'])
            if n<=0 or len(q)!=4 or len(hc.split(','))!=1 or not re.fullmatch(r'[A-Z0-9]{1,3}',code) or code in solvents:continue
            if (h,hc) not in by_chain or by_chain[h,hc][0]!=uid or len(siblings[by_chain[h,hc]])<2:continue
            if q[0].upper()!=h or q[2]!=code or not re.fullmatch(r'-?\d+',q[3]):continue
            refs.append(dict(key='-'.join(q),pdb=h,chain=hc,ligand=code,ligand_chain=q[1],ligand_index=int(q[3]),
                accession=uid,published_apo_count=n))
    ids={p for r in refs for p,c in siblings[by_chain[r['pdb'],r['chain']]]}
    ecod=official_chain_mapper(ids)
    release,old_domains=sibling.domain_ranges(ids,occupied)
    old_domains.update(registry['CATH'])
    def get_domains(p,c):
        ek=idx.parent.base.ecod_keys(ecod,p,c);members=release[p].get(c,[]);cath={k for _,k,_ in members}
        if not ek or ek&excluded or not cath or cath&old_domains:return None
        length=len(by_chain[p,c][1]);intervals={i for _,_,segs in members for a,b in segs for i in range(a,b+1)}
        if not intervals or max(intervals)>length or len(intervals)/length<.8:return None
        return tuple(sorted(ek)),tuple(sorted(cath))
    domain=lru_cache(None)(get_domains)
    eligible={};by_family=defaultdict(list)
    for r in refs:
        p,c,lig=r['pdb'],r['chain'],r['ligand'];fam=domain(p,c)
        if not fam:continue
        matches=sorted((a,ac) for a,ac in siblings[by_chain[p,c]] if a!=p and (a,p,ac,c,lig) not in previous_keys and domain(a,ac)==fam)
        if not matches:continue
        r['comparisons']=[list(x) for x in matches];eligible[r['key']]=r
        by_family[fam].append(r)
    def proteins(entry):return [t for t in entry['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein']
    def metabolic(t):
        source={s['ncbi_taxonomy_id'] for s in t['rcsb_entity_source_organism'] or []}
        title=t['rcsb_polymer_entity']['pdbx_description'] or ''
        return bool(source and source<=taxa and re.search(plants.METABOLISM,title,re.I) and not re.search(plants.EXCLUDE,title,re.I))
    refs_meta=census.entry_metadata(RES/'reference_metadata',{r['pdb'] for r in eligible.values()})
    pool=[];selected=[]
    for fam,rows in sorted(by_family.items()):
        strata=defaultdict(list)
        for r in sorted(rows,key=lambda v:(resolution[v['pdb']],-v['published_apo_count'],v['key'])):
            e=refs_meta.get(r['pdb']);ts=proteins(e) if e else []
            if not ts or not all(map(metabolic,ts)):continue
            t,=[t for t in ts if r['chain'] in t['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
            if {v['rcsb_pfam_accession'] for v in t.get('pfams') or []}&set(registry['Pfam']):continue
            strata[r['accession'],r['ligand']].append(r)
        groups=sorted(strata.values(),key=lambda g:(resolution[g[0]['pdb']],-g[0]['published_apo_count'],g[0]['key']))
        if not groups:continue
        ranked=[g[i] for i in range(max(map(len,groups))) for g in groups if i<len(g)]
        pool.extend(ranked);selected.extend(ranked[:CAP_REFERENCES])
    if remaining_from:
        assert pool==load(parent_pool) and selected==load(parent_selected)
        excluded_keys={r['key'] for r in selected}
        pool=[r for r in pool if r['key'] not in excluded_keys];selected=list(pool)
    freeze(EXP/'eligible_references.json',pool);freeze(EXP/'selected_references.json',selected)
    print('AHOJ_SOURCE',total,len(refs),len(eligible),len(pool),len(selected),flush=True)
    limits=load(sibling.recovered.EXP/'protocol.json')['resource_limits'];pre,_,_=fixed.variants()
    clean={};atom_checks=[];records=[];source_issues=[]
    with ThreadPoolExecutor(max_workers=3) as workers:
        for p in workers.map(lambda pid:fetch('https://files.rcsb.org/download/'+pid+'.cif',fixed.original.RAW/(pid+'.cif')),
                sorted({r['pdb'] for r in selected})):assert p.is_file()
        for p in workers.map(lambda c:fetch('https://files.rcsb.org/ligands/download/'+c+'.cif',fixed.pre.CCD/(c+'.cif')),
                sorted({r['ligand'] for r in selected})):assert p.is_file()
    for r in selected:
        p,c,lig=r['pdb'],r['chain'],r['ligand'];spec=dict(holo=p,apo=p,holo_chain=c,apo_chain=c,ligand=lig)
        matches=[s for s in fixed.nominate(spec) if (s['auth_chain'],s['auth_seq_id'],s['insertion_code'].strip())==(r['ligand_chain'],r['ligand_index'],'')]
        reason='explicit_instance_unavailable'
        if len(matches)==1:
            result=fixed.attempt(pre,dict(spec,ligand_instance=matches[0]),limits);reason=result.get('result',{}).get('reason',result.get('reason'))
            if reason=='aperture_below_frozen_margin':
                try:env=fixed.original.core.obstructions(fixed.original.state(p,c))
                except KeyError as exc:reason='unsupported_obstruction_element_'+str(exc.args[0])
                else:reason='complete_reference' if env and all(len(x)<=limits['max_assembly_heavy_atoms'] for x,_ in env.values()) else 'assembly_resource_limit'
        atom_checks.append(dict(key=r['key'],reason=reason,count=len(matches)))
        if reason=='complete_reference':clean[r['key']]=matches[0]
    write_jsonl(OUT/'reference_qc.jsonl',atom_checks)
    def lookup_source(key):
        from requests import HTTPError
        uri='https://apoholo.cz/api/db/entry/'+key+'/query-result';f=RES/'source_queries'/(key+'.json')
        if not f.exists():
            try:v=idx.api.fetch_json(uri,{})
            except RuntimeError as exc:
                cause=exc.__cause__
                if isinstance(cause,HTTPError) and cause.response is not None and cause.response.status_code==404:
                    v={'unavailable_current_release':True,'source_status':404}
                else:raise
            freeze(f,v);freeze(f.with_suffix('.source.json'),dict(url=uri,sha256=sha256(f)))
        assert sha256(f)==load(f.with_suffix('.source.json'))['sha256']
        return load(f)
    for r in selected:
        key=r['key']
        if key not in clean:continue
        doc=lookup_source(key)
        if doc.get('unavailable_current_release') or doc.get('failed'):
            source_issues.append(key);continue
        assert doc['entry_key'].lower()==key.lower() and doc['target_pdb_id'].upper()==r['pdb']
        possible=set(map(tuple,r['comparisons']))
        for role in ('found_apo','found_holo'):
            ranked={}
            for v in doc[role]:
                a=v['pdb_id'].upper();cs=v['chains'];rms=v.get('pocket_rmsd')
                if len(cs)!=1 or (a,cs[0]) not in possible or v.get('is_alphafold') or v.get('is_query_pocket') or v['uniprot_ids']!=[r['accession']]:continue
                if v['mapped_binding_residues_percent']!=100 or v['mapped_binding_residues_unobserved']!=0 or not v['mapped_binding_residues_observed'] or rms is None:continue
                aa=(a,cs[0]);ranked[aa]=max(float(rms),ranked.get(aa,-1.))
            for (a,ac),rms in sorted(ranked.items(),key=lambda x:(-x[1],x[0]))[:CAP_PER_ROLE]:
                records.append(dict(apo=a,holo=r['pdb'],apo_chain=ac,holo_chain=r['chain'],ligand=r['ligand'],uniprot_id=r['accession'],
                    query_key=key,source_role=role,source_rmsd=rms,instance=list(sibling.earlier.source.instance(clean[key]))))
    freeze(EXP/'database_nominations.json',records)
    entries=census.entry_metadata(RES/'pair_metadata',{r[k] for r in records for k in ('apo','holo')})
    old_mapping=family.mappings;mapping_receipts={}
    @lru_cache(None)
    def annotated(p):
        doc=deepcopy(old_mapping(p));cath=doc.setdefault('CATH',{});bad=set()
        original=family.RES/'mappings'/(p+'.json')
        assert sha256(original)==load(original.with_suffix('.source.json'))['sha256']
        for t in proteins(entries[p]):
            length=len(idx.parent.base.bank.sequence(t))
            for c in t['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']:
                cur={k for k,v in cath.items() if k.split('.')[0] in {'1','2','3','4'} and any(m.get('chain_id')==c for m in v['mappings'])}
                members=release[p].get(c,[]);new={sf for _,sf,_ in members}
                if (cur and new and cur!=new) or (cur|new)&old_domains or any(b>length for _,_,segs in members for a,b in segs):
                    bad.add(c);continue
                for dom,sf,segs in members:
                    for a,b in segs:cath.setdefault(sf,{'mappings':[]})['mappings'].append(dict(chain_id=c,start={'residue_number':a},end={'residue_number':b},domain=dom,source='CATH v4.4.0 SEQRES'))
        mapping_receipts[p]=dict(PDBe=sha256(original),CATH=release[p],excluded=sorted(bad))
        return doc,bad
    result={}
    for s in records:
        if not all(proteins(entries[p]) and all(map(metabolic,proteins(entries[p]))) and not annotated(p)[1] for p in (s['apo'],s['holo'])):continue
        spec=sibling.earlier.unit(s);sig=idx.source.digest('|'.join(spec))
        if sig not in result:result[sig]=dict(zip(('apo','holo','apo_chain','holo_chain','ligand'),spec),uniprot_id=s['uniprot_id'],
            physical_sampling_sha256=sig,cohort=NAME,source_instances=[],published_queries=[])
        if s['instance'] not in result[sig]['source_instances']:result[sig]['source_instances'].append(s['instance'])
        result[sig]['published_queries'].append(s['query_key'])
    cases=[result[k] for k in sorted(result)]
    freeze(EXP/'released_mapping_provenance.json',json.loads(json.dumps(mapping_receipts)))
    freeze(EXP/'source_sample.json',cases)
    summary=dict(public_rows=total,source_archive_sha256=sha256(INDEX),repeated_exact_chain_annotations=len(refs),
        family_eligible_references=len(eligible),metabolic_pool=len(pool),selected_references=len(selected),unselected_references=len(pool)-len(selected),
        complete_references=len(clean),reference_reasons=dict(Counter(r['reason'] for r in atom_checks)),unresolved_public_queries=source_issues,
        source_comparisons=len(records),selected_specs=len(cases),selected_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in cases}))
    dump(OUT/'selection.json',summary);print('AHOJ_SELECTED',summary,flush=True)
    with patch.object(family,'mappings',lambda p:annotated(p)[0]),patch.object(idx.parent.motion,'in_scope',metabolic):
        census.family_and_geometry(EXP,OUT,RES,entries,ORIGIN,lambda r,s:list(sibling.earlier.source.instance(s)) in r['source_instances'])
    print('AHOJ_MEASURED',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['remainder']:
        parent_folder=EXP
        NAME='strict_ahoj_remainder_20261121';EXP,OUT,RES=(ROOT/p/NAME for p in ('experiments','review','resources'))
        run(remaining_from=parent_folder)
    else:
        assert len(sys.argv)==1
        run()
