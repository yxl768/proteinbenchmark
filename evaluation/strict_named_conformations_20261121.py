"""Find ligand-site pairs from depositor-described open and closed protein structures."""
from collections import defaultdict
from itertools import combinations
import json
import re
from unittest.mock import patch

from Bio import SeqIO
from conformation_grounding.io import ROOT, dump, load, sha256
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import strict_catalog_families_20261121 as catalog
from evaluation import strict_plinder_20261121 as pl
from evaluation.strict_crop_constructs_20261121 import CROPS
from evaluation.strict_lab_metabolism_20261120 import EXCLUDE
from evaluation.pocket_family_blind_20261115 import freeze


NAME='strict_named_conformations_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
ROOTS=(*catalog.PARENTS,catalog.ALL_STATES,'strict_source_recovery_20261121',catalog.NAME)


def criterion(attribute,operator,value):
    return dict(type='terminal',service='text',parameters=dict(attribute=attribute,operator=operator,value=value))


def run():
    idx,census=pl.idx,pl.census
    taxa=idx.parent.motion.TAXA|set(CROPS)|set(load(catalog.EXP/'source_taxa.json'))
    title_search=dict(type='group',logical_operator='or',nodes=[criterion('struct.title','contains_words',w) for w in ('open','closed','closure')])
    query=dict(query=dict(type='group',logical_operator='and',nodes=[title_search,
        criterion('rcsb_entity_source_organism.taxonomy_lineage.id','in',list(map(str,sorted(taxa)))),
        criterion('exptl.method','exact_match','X-RAY DIFFRACTION'),criterion('rcsb_entry_info.resolution_combined','less_or_equal',2.5)]),
        return_type='entry',request_options=dict(return_all_hits=True))
    files=[ROOT/'experiments'/n/'source_sample.json' for n in ROOTS]
    origin='Experimental crystallographic states explicitly described as open or closed by RCSB depositors'
    previous=census.register(EXP,origin,dict(rcsb_query=query,source_code_sha256=sha256(__file__),
        archive_sha256={n:sha256(pl.src.get_table(n)) for n in (pl.CHAINS,pl.METADATA)},
        previous={p.relative_to(ROOT).as_posix():sha256(p) for p in files},
        sampling='Require one diffraction deposition with a depositor title containing open, closed or closure, other than open reading frame; use all source-matched exact chemical/sequence constructs in the pinned archive. Limit to the named model organisms. Exclude prior sampled PDB pairs and all historical family, structure, sequence and partner overlap. All single, nonbuffer reference CCDs in both directions are eligible. Prefer complementary deposited title states, different ligand content, minimum limiting resolution and a fixed hash. Take up to 96 specifications per ECOD signature, round robin over accession and CCD, retaining the unsampled pool. Titles guide discovery only; the strict truth is measured on original coordinates.'))
    for p in files:previous.update(tuple(sorted((r['apo'],r['holo']))) for r in load(p))
    path=RES/'title_search.json';url='https://search.rcsb.org/rcsbsearch/v2/query'
    if not path.is_file():
        result=idx.api.fetch_json(url,dict(json=json.dumps(query,separators=(',',':'))))
        freeze(path,result);freeze(path.with_suffix('.source.json'),dict(url=url,query=query,sha256=sha256(path)))
    assert load(path.with_suffix('.source.json'))==dict(url=url,query=query,sha256=sha256(path))
    result=load(path);hits={r['identifier'].upper() for r in result['result_set']};assert len(hits)==result['total_count']
    reg=load(EXP/'exclusion_registry.json');exclude=set(reg['PDB']);pfs=set(reg['Pfam'])
    oldseq={str(r.seq) for r in SeqIO.parse(EXP/'excluded_sequences.fasta','fasta')}
    excluded_ecod=set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    emap=official_chain_mapper(hits-exclude)
    refs={p for (p,c),v in emap.items() if v['domain_keys'] and not set(map(tuple,v['domain_keys']))&excluded_ecod}
    data=census.entry_metadata(RES/'metadata',refs);named={}
    for p,e in data.items():
        title=e['struct']['title'] or ''
        words=set(re.findall(r'\b(open|closed|closure)\b',re.sub(r'open reading frames?','',title,flags=re.I).lower()))
        if words and not re.search(EXCLUDE,title,re.I):named[p]=words
    metadata={}
    for r in pl.batches(pl.METADATA,['entry_pdb_id','entry_source_taxonomy_ids','entry_resolution','entry_determination_method']):
        p=r['entry_pdb_id'].upper();t=set(r['entry_source_taxonomy_ids'] or []);v=r['entry_resolution']
        if p not in exclude and t and t<=taxa and v and 0<v<=2.5 and r['entry_determination_method']=='X-RAY DIFFRACTION':metadata[p]=v
    cols=['entry_pdb_id','chain_receptor_type','chain_auth_id','chain_uniprot_ids','chain_sequence','chain_sequence_noncanonical','chain_num_unresolved_residues']
    def chain(r):
        p=r['entry_pdb_id'].upper();seq=r['chain_sequence'];chem=r['chain_sequence_noncanonical'];u=r['chain_uniprot_ids'] or []
        if p in metadata and r['chain_receptor_type']=='protein' and len(u)==1 and seq and 30<=len(seq)<=800 and chem and seq not in oldseq:
            return p,(u[0],seq,chem),r['chain_auth_id']
    constructs=set()
    for r in pl.batches(pl.CHAINS,cols):
        if r['entry_pdb_id'].upper() not in named:continue
        x=chain(r)
        if x and (x[0],x[2]) in emap:constructs.add(x[1])
    groups=defaultdict(dict)
    for r in pl.batches(pl.CHAINS,cols):
        x=chain(r)
        if x and x[1] in constructs:
            p,k,c=x;n=r['chain_num_unresolved_residues'];groups[k][p,c]=n if n is not None else len(k[1])
    ids={p for v in groups.values() for p,c in v}
    domains=official_chain_mapper(ids);data.update(census.entry_metadata(RES/'metadata',ids))
    solvents=idx.source.BUFFERS|idx.parent.motion.continuous.SOLVENT_CODES;pool=defaultdict(dict)
    with patch.object(idx.parent.motion,'TAXA',taxa):
        for (uid,seq,chem),members in sorted(groups.items()):
            states=defaultdict(dict)
            for (p,c),n in members.items():
                fam=idx.parent.base.ecod_keys(domains,p,c)
                if not fam or fam&excluded_ecod:continue
                e=data[p];proteins=[x for x in e['polymer_entities'] or [] if x['entity_poly']['rcsb_entity_polymer_type']=='Protein']
                if not proteins or not all(idx.parent.motion.in_scope(x) for x in proteins):continue
                target=[x for x in proteins if c in x['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
                if len(target)!=1 or idx.parent.base.bank.sequence(target[0])!=seq or {v['rcsb_pfam_accession'] for v in target[0].get('pfams') or []}&pfs:continue
                ligands={x['pdbx_entity_nonpoly']['comp_id'] for x in e['nonpolymer_entities'] or []}-solvents
                f=tuple(sorted(fam));entry=states[f].get(p)
                if not entry or (n,c)<entry[:2]:states[f][p]=(n,c,ligands)
            for f,m in states.items():
                for a,b in combinations(sorted(m),2):
                    if (a,b) in previous or not ({a,b}&named.keys()):continue
                    forms=lambda p:{'closed' if w=='closure' else w for w in named.get(p,set())}
                    opposite=forms(a)|forms(b)=={'open','closed'} and forms(a) in ({'open'},{'closed'}) and forms(b) in ({'open'},{'closed'})
                    for apo,holo in ((a,b),(b,a)):
                        na,ac,al=m[apo];nh,hc,hl=m[holo]
                        for ccd in sorted(hl):
                            if not re.fullmatch('[A-Z0-9]{1,3}',ccd):continue
                            key=idx.source.digest('|'.join((apo,holo,ac,hc,ccd)))
                            rank=(not opposite,ccd in al,max(metadata[apo],metadata[holo]),na+nh,key)
                            pool[f][key]=(rank,dict(apo=apo,holo=holo,apo_chain=ac,holo_chain=hc,ligand=ccd,uniprot_id=uid,
                                cohort=NAME,physical_sampling_sha256=key,matched_opposite_titles=opposite))
        selected=[];full=[]
        for f,candidates in sorted(pool.items()):
            strata=defaultdict(list)
            for rank,r in sorted(candidates.values(),key=lambda v:v[0]):strata[r['uniprot_id'],r['ligand']].append((rank,r))
            blocks=sorted(strata.values(),key=lambda b:b[0][0])
            ordered=[block[i][1] for i in range(max(map(len,blocks))) for block in blocks if i<len(block)]
            full.extend(ordered);selected.extend(ordered[:96])
        freeze(EXP/'eligible_pool.json',full);freeze(EXP/'source_sample.json',selected)
        dump(OUT/'selection.json',dict(title_hits=len(hits),title_entries_after_ECOD=len(named),matching_constructs=len(constructs),
            metadata_structures=len(ids),ECOD_signatures=len(pool),eligible_pool=len(full),selected_specs=len(selected),remaining=len(full)-len(selected),
            physical_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in selected}),opposite_title_specs=sum(r['matched_opposite_titles'] for r in selected)))
        print('NAMED_STATES',load(OUT/'selection.json'),flush=True)
        census.family_and_geometry(EXP,OUT,RES,data,origin)
    print(NAME,load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
