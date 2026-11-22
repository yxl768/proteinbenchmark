"""Prospective additional conformations of already approved development proteins."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from urllib.parse import urlencode

from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation import md_reaudit_pockets_20261114 as upstream
from evaluation import cryptobank_pocket_screen_20261117 as source
from evaluation.pocket_family_blind_20261115 import freeze

NAME='development_anchor_extension_20261119'
EXP,OUT,RES,DATA=[ROOT/d/NAME for d in ['experiments','review','resources','datasets']]


def anchors():
    original=read_jsonl(ROOT/'experiments/e6_adapter_20261111/development.jsonl')
    members={r['dataset_root']+'::'+r['pair_id']:r for r in read_jsonl(ROOT/'splits/release_joint_v3/members.jsonl')}
    old=[];hashes={}
    for pid in sorted({r['pair_id'] for r in original}):
        ds,p=pid.split('::');path=ROOT/ds/'data_manifest/pilot_manifest.jsonl'
        hashes[path.relative_to(ROOT).as_posix()]=sha256(path)
        m=next(r for r in read_jsonl(path) if r['pair_id']==p)
        n=ROOT/ds/'structures/normalized'/(p+'.json')
        assert sha256(n)==m['normalized_sha256']
        assert members[pid]['recommended_partition']=='development'
        old.append(dict(anchor=pid,sequence=m.get('sequence') or load(n)['sequence'],
            source_group=m['source_group'],domain_keys=members[pid]['domain_keys'],
            raw={s:dict(path=(ROOT/ds/m['raw_'+s]).relative_to(ROOT).as_posix(),sha256=m['raw_sha256_'+s],
                       pdb=(ROOT/ds/m['raw_'+s]).stem.upper(),chain=m['metadata_'+s]['auth_chain']) for s in 'AB'}))
    for name in ['development_extension_20261118','development_remaining_20261118']:
        path=ROOT/'datasets'/name/'data_manifest/pilot_manifest.jsonl';hashes[path.relative_to(ROOT).as_posix()]=sha256(path)
        for m in read_jsonl(path):
            c=m['source_candidate'];d=ROOT/'datasets'/name
            keys=[['CATH',k] for k in c['CATH']]+[['Pfam',k] for k in c['Pfam']]+c['ECOD_H']
            old.append(dict(anchor='datasets/'+name+'::'+m['pair_id'],sequence=m['sequence'],source_group=m['source_group'],
                domain_keys=keys,raw={s:dict(path=(d/m['raw_'+s]).relative_to(ROOT).as_posix(),sha256=m['raw_sha256_'+s],
                    pdb=(d/m['raw_'+s]).stem.upper(),chain=m['metadata_'+s]['auth_chain']) for s in 'AB'}))
    assert len(old)==63 and len({r['sequence'] for r in old})==63
    for r in old:
        r['anchor_key']=upstream.digest(r['anchor'])[:20]
        r['sequence_sha256']=upstream.digest(r['sequence'])
    freeze(EXP/'anchors.json',old)
    freeze(EXP/'protocol.json',dict(
        source_manifest_sha256=hashes,anchors=63,existing_pairs=63,existing_questions=663,existing_groups=21,
        research_source_sha256=sha256(ROOT/'同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md'),
        purpose='Additional nonredundant experimental conformations of already approved development proteins; no new independent-family claim and no changes to historical tests or training.',
        search='RCSB sequence identity1.0 search for every exact full anchor sequence. Keep at most16 new SHA-ranked PDB identifiers per anchor plus its original endpoints; metadata must independently confirm exact whole construct and one protein entity. Freeze up to12 SHA-ranked new unordered PDB pairs per anchor, excluding every previously curated benchmark pair.',
        geometry='Unchanged pilot.json contact cutoffs, full chemical sequence, disulfides, independent coordinate parsers and endpoint quality. Each admitted pair needs qualified changed and stable questions. All versions remain development-only.',
        redundancy='At most2 new pairs per anchor. Require aligned pair RMSD>=0.25A; at least one endpoint must differ by RMSD>=0.25A from every original/previously admitted endpoint of that anchor. Count dependent pairs inside the same conservative group.',
        target_new_pairs=37,model_generations=0,training_updates=0,
        config_sha256=sha256(ROOT/'configs/pilot.json'),model_outputs_used_for_selection=False))
    return old


def search():
    aa=anchors()
    def one(a):
        path=RES/'search'/(a['sequence_sha256']+'.json')
        payload=dict(query=dict(type='terminal',service='sequence',parameters=dict(evalue_cutoff=.1,identity_cutoff=1.,sequence_type='protein',value=a['sequence'])),return_type='polymer_entity',request_options=dict(return_all_hits=True))
        try:
            upstream.fetch('https://search.rcsb.org/rcsbsearch/v2/query?'+urlencode({'json':json.dumps(payload)}),path)
            response=load(path)
            hits={r['identifier'].split('_')[0] for r in response.get('result_set',[])}
            originals={v['pdb'] for v in a['raw'].values()}
            chosen=sorted(hits-originals,key=upstream.digest)[:16]
            return dict(anchor_key=a['anchor_key'],all_hits=len(hits),selected_pdb=sorted(originals|set(chosen)),response_sha256=sha256(path))
        except Exception as e:
            return dict(anchor_key=a['anchor_key'],error=repr(e))
    results=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,row in enumerate(pool.map(one,aa),1):
            results.append(row)
            if i%10==0:print('ANCHOR_SEARCH',i,'/',len(aa),flush=True)
    write_jsonl(OUT/'search_audit.jsonl',results)
    errors=[r for r in results if 'error' in r]
    if errors:raise RuntimeError('Search transport failures retained; retry before freezing: '+str(errors))
    freeze(EXP/'search_selection.json',results)
    print(json.dumps(dict(anchors=len(aa),anchors_with_new_deposits=sum(len(r['selected_pdb'])>2 for r in results),
        selected_unique_PDBs=len({p for r in results for p in r['selected_pdb']}),search_errors=0)),flush=True)


def metadata():
    aa={r['anchor_key']:r for r in load(EXP/'anchors.json')};sel=load(EXP/'search_selection.json')
    ids={p for r in sel for p in r['selected_pdb']};entries,_=source.metadata()
    absent=sorted(ids-entries.keys());upstream.RES=RES
    with ThreadPoolExecutor(max_workers=4) as pool:
        for chunk in pool.map(upstream.metadata_batch,[absent[i:i+20] for i in range(0,len(absent),20)]):
            entries.update({e['rcsb_id']:e for e in chunk if e})
    relevant={p:entries[p] for p in sorted(ids) if p in entries};freeze(EXP/'original_entries.json',relevant)
    prior={tuple(sorted(p.upper() for p in r['pdb_ids'])) for r in read_jsonl(ROOT/'splits/release_joint_v3/members.jsonl') if len(r['pdb_ids'])==2}
    for a in aa.values():prior.add(tuple(sorted(v['pdb'] for v in a['raw'].values())))
    candidates=[];audit=[]
    for s in sel:
        a=aa[s['anchor_key']];states={}
        for p in s['selected_pdb']:
            reason='metadata_missing';e=None
            if p in relevant:
                proteins=[x for x in relevant[p]['polymer_entities'] or [] if x['entity_poly']['rcsb_entity_polymer_type']=='Protein']
                reason='nonunique_protein_entity_or_whole_construct_mismatch'
                if len(proteins)==1 and source.sequence(proteins[0])==a['sequence']:
                    e=proteins[0];reason='pass';states[p]=e
            audit.append(dict(anchor_key=a['anchor_key'],pdb=p,reason=reason))
        for x,y in sorted(combinations(sorted(states),2),key=lambda p:upstream.digest('|'.join(p)))[:100000]:
            if (x,y) in prior:continue
            ex,ey=states[x],states[y];cx,cy=[sorted(e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids'])[0] for e in [ex,ey]]
            key=upstream.digest('|'.join([x,cx,y,cy]));candidates.append(dict(anchor_key=a['anchor_key'],candidate_id=key,pdb_A=x,pdb_B=y,
                reference_A=dict(kind='auth',chain=cx),reference_B=dict(kind='auth',chain=cy),sequence_sha256=a['sequence_sha256'],source='PDB_development_anchor'))
    ranked=defaultdict(list)
    for c in candidates:ranked[c['anchor_key']].append(c)
    candidates=[r for key in sorted(ranked,key=upstream.digest) for r in sorted(ranked[key],key=lambda r:r['candidate_id'])[:12]]
    freeze(EXP/'candidates.json',candidates);write_jsonl(OUT/'metadata_audit.jsonl',audit)
    dump(OUT/'selection_summary.json',dict(anchors=len(aa),candidate_specs=len(candidates),candidate_anchors=len(ranked),metadata_records=len(relevant),
        metadata_missing=len(ids-set(relevant)),metadata_reasons=dict(Counter(r['reason'] for r in audit))))
    print(json.dumps(load(OUT/'selection_summary.json')),flush=True)


def clusters():
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    aa=load(EXP/'anchors.json')
    cluster=RES/'clusters-by-entity-100.txt'
    receipt=load(cluster.with_suffix('.txt.source.json'))
    assert sha256(cluster)==receipt['sha256']
    assert (EXP/'acquisition_amendment.json').exists()
    if (EXP/'search_selection.json').exists():
        print('Original search already complete; preserve its frozen selection',flush=True);return
    endpoint_to_anchors=defaultdict(set)
    for a in aa:
        for r in a['raw'].values():
            p=ROOT/r['path'];assert sha256(p)==r['sha256']
            doc=MMCIF2Dict(str(p))
            ent={e for e,ch,pos in zip(doc['_atom_site.label_entity_id'],doc['_atom_site.auth_asym_id'],doc['_atom_site.label_seq_id']) if ch==r['chain'] and pos.isdigit()}
            assert len(ent)==1
            endpoint_to_anchors[r['pdb']+'_'+next(iter(ent))].add(a['anchor_key'])
    hits=defaultdict(set);evidence=[]
    for line_number,line in enumerate(cluster.read_text('ascii').splitlines(),1):
        ids=set(line.split());matched=ids&endpoint_to_anchors.keys()
        if not matched:continue
        keys=set.union(*(endpoint_to_anchors[e] for e in matched))
        pdbs={e.split('_')[0].upper() for e in ids if len(e.split('_')[0])==4}
        for key in keys:hits[key]|=pdbs
        evidence.append(dict(line=line_number,matched_endpoints=sorted(matched),anchor_keys=sorted(keys),polymer_entities=len(ids),line_sha256=upstream.digest(line)))
    rows=[]
    for a in aa:
        originals={v['pdb'] for v in a['raw'].values()}
        selected=set(sorted(hits[a['anchor_key']]-originals,key=upstream.digest)[:16])|originals
        rows.append(dict(anchor_key=a['anchor_key'],all_hits=len(hits[a['anchor_key']]),selected_pdb=sorted(selected),
            acquisition='official_RCSB100percent_cluster',source_sha256=sha256(cluster)))
    freeze(EXP/'cluster_membership_evidence.json',evidence)
    freeze(EXP/'search_selection.json',rows)
    dump(OUT/'cluster_selection_summary.json',dict(anchors=len(rows),anchors_with_cluster_hits=len(hits),
        anchors_with_new_deposits=sum(len(r['selected_pdb'])>2 for r in rows),selected_unique_PDBs=len({p for r in rows for p in r['selected_pdb']}),
        source_sha256=sha256(cluster),failed_sequence_queries=sum('error' in r for r in read_jsonl(OUT/'search_audit.jsonl'))))
    print(json.dumps(load(OUT/'cluster_selection_summary.json')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['search','metadata','clusters']);args=p.parse_args()
    {'search':search,'metadata':metadata,'clusters':clusters}[args.step]()
