"""Discover exact-construct pocket pairs directly from model-organism diffraction deposits."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
import re
from unittest.mock import patch

from Bio import SeqIO
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import strict_apobind_remainder_20261121 as idx
from evaluation import strict_lab_metabolism_20261120 as lab
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_rcsb_census_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
TAXA=(3702,4530,4932,559292,83333,511145,224308,2336,243274,2190)
EUK={3702,4530,4932,559292}
CAP=12
NEW=('strict_animal_proteomes_20261121','strict_apobind_remainder_20261121',
     'strict_apobind_siblings_20261121','strict_alternate_references_20261121','strict_contact_holdout_cryptobench_20261121')


def historical():
    animal=idx.animal.EXP;old=load(animal/'selection_protocol.json')
    seen,hashes=idx.animal.previous_pairs(old)
    previous=load(ROOT/'review/remaining_units_20261120/latest_verified.json')['strict_pockets']['inputs_sha256']
    for p,h in previous.items():
        if not p.endswith('.jsonl') or '/measurements.jsonl' in p:continue
        assert sha256(ROOT/p)==h
        for row in read_jsonl(ROOT/p):
            if 'candidate' in row:
                c=row['candidate'];seen.add(tuple(sorted((c['holo'],c['apo']))))
    for name in NEW:
        p=ROOT/'experiments'/name/'source_sample.json'
        hashes[p.relative_to(ROOT).as_posix()]=sha256(p)
        seen.update(tuple(sorted((r['apo'],r['holo']))) for r in load(p))
    return old,seen,hashes


def register(folder,origin,selection):
    old,seen,hashes=historical();animal=idx.animal.EXP
    registry={name:sha256(animal/name) for name in idx.REGISTRY_FILES}
    freeze(folder/'selection_protocol.json',dict(source=origin,selection=selection,
        prior_selection_files_sha256=hashes,prior_geometry_inputs=old['geometry_exclusions'],
        excluded_physical_pairs=len(seen),exclusion_files_sha256=registry,
        original_plan_sha256=old['original_plan_sha256'],implementation_sha256=old['implementation_sha256'],
        explicit_site_kernel_sha256=old['explicit_site_kernel_sha256'],classifier_sha256=old['classifier_sha256']))
    for name,h in registry.items():
        dst=folder/name
        if not dst.exists():dst.write_bytes((animal/name).read_bytes())
        assert sha256(dst)==h
    return seen


def rcsb_search():
    def criterion(attribute,operator,value):
        return dict(type='terminal',service='text',parameters=dict(attribute=attribute,operator=operator,value=value))
    nodes=[criterion('rcsb_entity_source_organism.taxonomy_lineage.id','in',list(map(str,TAXA))),
           criterion('exptl.method','exact_match','X-RAY DIFFRACTION'),
           criterion('rcsb_entry_info.resolution_combined','less_or_equal',2.5)]
    query=dict(query=dict(type='group',logical_operator='and',nodes=nodes),return_type='entry',request_options=dict(return_all_hits=True))
    freeze(EXP/'source_query.json',query)
    path=RES/'entry_search.json'
    if not path.exists():
        url='https://search.rcsb.org/rcsbsearch/v2/query'
        value=idx.api.fetch_json(url,dict(json=json.dumps(query,separators=(',',':'))))
        freeze(path,value);freeze(path.with_suffix('.source.json'),dict(url=url,query=query,sha256=sha256(path)))
    rec=load(path.with_suffix('.source.json'));assert rec['query']==query and rec['sha256']==sha256(path)
    j=load(path);ids={r['identifier'].upper() for r in j['result_set']};assert len(ids)==j['total_count']
    return ids


def entry_metadata(folder,ids):
    entries={};ids=sorted(ids)
    with ThreadPoolExecutor(max_workers=4) as workers:
        for part in workers.map(lambda group:idx.api.entries(folder,group),[ids[i:i+18] for i in range(0,len(ids),18)]):
            entries.update((r['rcsb_id'],r) for r in part)
    return entries


def family_and_geometry(exp,out,res,entries,origin,published=None):
    parent=idx.parent
    def save(p,v):
        if p==exp/'candidates.json':v=[dict(r,source=origin) for r in v]
        freeze(p,v)
    with patch.multiple(parent,EXP=exp,OUT=out,RES=res,freeze=save),patch.multiple(
        parent.base,EXP=exp,OUT=out,RES=res,fetch_entries=lambda b:[entries[p] for p in b if p in entries]):
        parent.metadata()
        if published is None:parent.base.qualify_and_measure()
        else:
            raw=parent.base.measure.fixed.nominate
            def nominate(r):return [s for s in raw(r) if published(r,s)]
            with patch.object(parent.base.measure.fixed,'nominate',nominate):parent.base.qualify_and_measure()


def sample():
    origin='RCSB PDB experimental diffraction deposits, independent of published apo/holo lists'
    seen=register(EXP,origin,dict(taxa=TAXA,source_code_sha256=sha256(__file__),
        method='All X-ray entries <=2.5 A from the registered plants, yeast and laboratory metabolic organisms. Check exact deposited source for all protein entities. Enumerate equal accession, chemical sequence, canonical sequence and ECOD H sets, outside every historic exposure including E6. Require distinct entries and a non-solvent holo CCD absent from the comparison entry. For each physical pair retain one direction and CCD by the lower maximum resolution, then smaller number of competing comparison-state CCDs then a fixed digest. Within each ECOD combination round-robin accession and CCD with at most 12 distinct pairs, high resolution first with digest ties. Local site quality, geometric truth and LLM answers play no role in nomination. Keep the full preregistered pool and all original thresholds.'))
    ids=rcsb_search()
    reg=load(EXP/'exclusion_registry.json');excluded=set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    seqs={str(r.seq) for r in SeqIO.parse(EXP/'excluded_sequences.fasta','fasta')};pf=set(reg['Pfam'])
    mapping=official_chain_mapper(ids-set(reg['PDB']))
    allowed={k:frozenset(map(tuple,v['domain_keys'])) for k,v in mapping.items()
             if v['domain_keys'] and not set(map(tuple,v['domain_keys']))&excluded}
    entries=entry_metadata(RES/'metadata',{p for p,c in allowed});solvents=idx.source.BUFFERS|idx.parent.motion.continuous.SOLVENT_CODES
    print('CENSUS',len(ids),'ELIGIBLE_DOMAIN_ENTRIES',len(entries),flush=True)
    groups=defaultdict(dict);flags=Counter()
    for p,e in sorted(entries.items()):
        proteins=[r for r in e['polymer_entities'] or [] if r['entity_poly']['rcsb_entity_polymer_type']=='Protein']
        if not proteins or not all(idx.parent.motion.in_scope(r) for r in proteins):continue
        res=e['rcsb_entry_info']['resolution_combined'] or []
        if not res or not 0<min(res)<=2.5:continue
        lig={n['pdbx_entity_nonpoly']['comp_id'] for n in e['nonpolymer_entities'] or []}
        for r in proteins:
            tax={a['ncbi_taxonomy_id'] for a in r['rcsb_entity_source_organism'] or []}
            ids2=r['rcsb_polymer_entity_container_identifiers'];uids=ids2['uniprot_ids'] or []
            title=r['rcsb_polymer_entity']['pdbx_description'] or ''
            if not tax or not tax<=set(TAXA) or len(uids)!=1:continue
            if re.search(lab.EXCLUDE,title,re.I) or not tax&EUK and not re.search(lab.NAMES,title,re.I):continue
            seq=idx.parent.base.bank.sequence(r);chem=''.join(r['entity_poly']['pdbx_seq_one_letter_code'].split())
            if not 30<=len(seq)<=800 or seq in seqs or {v['rcsb_pfam_accession'] for v in r.get('pfams') or []}&pf:continue
            valid=[c for c in sorted(ids2['auth_asym_ids']) if (p,c) in allowed]
            if not valid:continue
            chain=valid[0];family=tuple(sorted(allowed[p,chain]));k=(uids[0],seq,chem,family)
            record=(p,chain,frozenset(lig),min(res))
            if p not in groups[k] or chain<groups[k][p][1]:groups[k][p]=record
    pool=defaultdict(dict)
    for (uid,seq,chem,family),members in groups.items():
        for left,right in combinations(members.values(),2):
            pair=tuple(sorted((left[0],right[0])))
            if pair in seen:continue
            for (a,ac,al,ar),(h,hc,hl,hr) in ((left,right),(right,left)):
                for lig in sorted(hl-al-solvents):
                    if not re.fullmatch('[A-Z0-9]{1,3}',lig):continue
                    key=idx.source.digest('|'.join((a,h,ac,hc,lig)))
                    rank=(max(ar,hr),len(al-solvents),key)
                    older=pool[family].get(pair)
                    if older and older[0]<=rank:continue
                    rec=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=uid,cohort=NAME,
                             resolutions=[ar,hr],physical_sampling_sha256=key)
                    pool[family][pair]=(rank,rec)
    all_rows=[];selected=[]
    for family,choices in sorted(pool.items()):
        strata=defaultdict(list)
        for rank,r in sorted(choices.values(),key=lambda v:v[0]):
            strata[r['uniprot_id'],r['ligand']].append((rank,r))
        groups2=sorted(strata.values(),key=lambda v:v[0][0])
        ordered=[g[i][1] for i in range(max(map(len,groups2))) for g in groups2 if len(g)>i]
        all_rows.extend(ordered);selected.extend(ordered[:CAP])
    freeze(EXP/'eligible_pool.json',all_rows);freeze(EXP/'source_sample.json',selected)
    summary=dict(query_entries=len(ids),domain_candidate_entries=len(entries),physical_pairs_in_pool=len({tuple(sorted((r['apo'],r['holo']))) for r in all_rows}),
                 eligible_pool=len(all_rows),eligible_domain_sets=len(pool),selected_specs=len(selected),unselected_specs=len(all_rows)-len(selected))
    dump(OUT/'selection.json',summary);print('REGISTERED',summary,flush=True)
    family_and_geometry(EXP,OUT,RES,entries,origin)
    print('FINAL',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':sample()
