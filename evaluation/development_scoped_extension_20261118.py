"""Apply the MD's train/development versus held-out family split to new constructs.

Earlier all-historical-family exclusions remain intact in their own cohorts.
This cohort can reuse a development-only family, never a held-out/ambiguous one.
"""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
import json
import subprocess
import sys

from Bio import SeqIO
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from conformation_grounding import release_domain_reaudit as ecod
from evaluation import cryptobank_pocket_screen_20261117 as source
from evaluation import md_reaudit_pockets_20261114 as original
from evaluation import pocket_family_blind_20261115 as family
from evaluation import pocket_blind_geometry_20261115 as geometry

NAME='development_scoped_extension_20261118'
EXP,OUT,DATA=[ROOT/d/NAME for d in ['experiments','review','datasets']]


def select():
    members=read_jsonl(ROOT/'splits/release_joint_v3/members.jsonl')
    dev=[m for m in members if m['recommended_partition']=='development']
    other=[m for m in members if m['recommended_partition']!='development']
    def domain(rows,kind):return {k[-1] for r in rows for k in r['domain_keys'] if k[0]==kind}
    def pdbs(rows):return {p.upper() for r in rows for p in r['pdb_ids']}
    devp,nonp=pdbs(dev),pdbs(other)
    parent=ROOT/'experiments/development_remaining_20261118'
    registry=load(parent/'exclusion_registry.json')
    allowed_cath=domain(dev,'CATH')-domain(other,'CATH')
    allowed_ecod=domain(dev,'ECOD_OFFICIAL_H')-domain(other,'ECOD_OFFICIAL_H')
    # Collect external domains before opening any new candidate coordinates.
    pf_by_pdb={}
    for p in (family.RES/'mappings').glob('*.json'):
        if p.name.endswith('.source.json'):continue
        body=load(p);key=p.stem.upper()
        if key.lower() in body:pf_by_pdb[key]=set(body[key.lower()].get('Pfam',{}))
    def pf(ids):return set.union(*(pf_by_pdb.get(p,set()) for p in ids),set())
    extra=set(registry['PDB'])-pdbs(members)
    allowed_pf=pf(devp)-pf(nonp|extra)
    # Explicitly retain all five native and both gate panel families as exclusions.
    native=load(ROOT/'review/native_cdk2_exact_partners_20261117/family_independence_audit.json')
    for check in native['checks']:
        allowed_cath-=set(check['CATH']);allowed_pf-=set(check['Pfam'])
    registry['CATH']=sorted(set(registry['CATH'])-allowed_cath)
    registry['Pfam']=sorted(set(registry['Pfam'])-allowed_pf)
    registry['scope']='Development-only extension: permit domains confined to historical development; exclude every nondevelopment/held-out/unresolved historical member and all other known native/gate/reserved families.'
    registry['ECOD_excluded_PDB']=sorted(nonp|extra)
    registry['ECOD_excluded_keys']=sorted({tuple(k) for m in other for k in m['domain_keys'] if k[0]=='ECOD_OFFICIAL_H'})
    freeze=family.freeze
    freeze(EXP/'exclusion_registry.json',registry)
    dh={h for r in dev for h in r['sequence_group_ids']};oh={h for r in other for h in r['sequence_group_ids']}
    allseq={str(r.seq) for r in SeqIO.parse(str(parent/'excluded_sequences.fasta'),'fasta')}
    excluded={s for s in allseq if original.digest(s) not in dh-oh}
    body=''.join('>'+original.digest(s)+'\n'+s+'\n' for s in sorted(excluded))
    path=EXP/'excluded_sequences.fasta'
    if path.exists():assert path.read_text('ascii')==body
    else:path.write_text(body,encoding='ascii')
    existing=set(allseq)
    for name in ['development_extension_20261118','development_remaining_20261118']:
        for m in read_jsonl(ROOT/'datasets'/name/'data_manifest/pilot_manifest.jsonl'):
            existing.add(m['sequence']);registry['PDB']+= [m['source_candidate']['pdb_A'],m['source_candidate']['pdb_B']]
    entries,hashes=source.metadata()
    freeze(EXP/'protocol.json',dict(source_metadata_sha256=hashes,
        original_config_sha256=sha256(ROOT/'configs/pilot.json'),
        historical_members_sha256=sha256(ROOT/'splits/release_joint_v3/members.jsonl'),
        exclusion_registry_sha256=sha256(EXP/'exclusion_registry.json'),
        selection='Canonical exact whole constructs, one protein entity, single accession, length50..1200. Exclude every known PDB and exact sequence, all prohibited Pfam, choose one SHA-ranked construct per accession and up to three SHA-ranked PDB pairs. First256 new accessions by SHA, all candidate specifications frozen before geometry.',
        scope='New development curation. Original MD requires family separation from test; it does not require each new development sample to define an all-project-unseen family. No blind-test claim.',
        geometry='Unchanged release_contact_expansion/pilot.json, independent parsers, endpoint quality, natural changed and stable questions; no label-threshold changes.',
        permitted_historical_development_CATH=sorted(allowed_cath),
        permitted_historical_development_ECOD=sorted(allowed_ecod),
        permitted_historical_development_Pfam=sorted(allowed_pf),
        prohibited_scope='Every nondevelopment/held-out/unknown/quarantined member plus all current native/gate/reserved families. Same frozen homology thresholds.',
        target_additional_pairs=37,model_generations=0,training_updates=0))
    by_construct=defaultdict(dict)
    for pdb,entry in entries.items():
        proteins=[e for e in entry['polymer_entities'] or [] if e['entity_poly']['rcsb_entity_polymer_type']=='Protein']
        if len(proteins)!=1 or pdb in set(registry['PDB']):continue
        e=proteins[0];s=source.sequence(e);uids=e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []
        if len(uids)!=1 or s in existing or not 50<=len(s)<=1200 or set(s)-set('ACDEFGHIKLMNPQRSTVWY'):continue
        if {v['rcsb_pfam_accession'] for v in e.get('pfams') or []}&set(registry['Pfam']):continue
        by_construct[uids[0],s][pdb]=e
    by_uid=defaultdict(list)
    for (uid,s),states in by_construct.items():
        if len(states)>=2:by_uid[uid].append((s,states))
    specs=[]
    for uid in sorted(by_uid,key=original.digest)[:256]:
        s,states=min(by_uid[uid],key=lambda x:original.digest(x[0]))
        for a,b in sorted(combinations(sorted(states),2),key=lambda p:original.digest('|'.join(p)))[:3]:
            ea,eb=states[a],states[b];ia,ib=[e['rcsb_polymer_entity_container_identifiers'] for e in [ea,eb]]
            ac,bc=[sorted(v['auth_asym_ids'])[0] for v in [ia,ib]]
            specs.append(dict(apo=a,holo=b,apo_chain=ac,holo_chain=bc,uniprot_id=uid,
                physical_sampling_sha256=original.digest('|'.join([a,ac,b,bc])),sequence=s,
                source_sequence_length=len(s),family_prescreen='eligible_metadata',
                reference_entity=ib['entity_id'],target_entity=ia['entity_id'],
                source_pfams=sorted({p['rcsb_pfam_accession'] for e in [ea,eb] for p in e.get('pfams') or []})))
    freeze(EXP/'candidates.json',specs)
    result=dict(candidate_specs=len(specs),selected_accessions=len({r['uniprot_id'] for r in specs}),
        allowed_CATH=len(allowed_cath),allowed_Pfam=len(allowed_pf),test_families_never_reassigned=True)
    dump(OUT/'selection.json',result);print(json.dumps(result),flush=True)


def screen():
    family.EXP=geometry.EXP=EXP;family.OUT=geometry.OUT=OUT
    family.family_audit();geometry.qualify()
    specs=load(EXP/'qualified_candidates.json');reg=load(EXP/'exclusion_registry.json')
    mappings=ecod.official_chain_mapper({r[k] for r in specs for k in ['apo','holo']}|set(reg['ECOD_excluded_PDB']))
    excluded={tuple(k) for k in reg['ECOD_excluded_keys']}
    for (p,ch),v in mappings.items():
        if p in reg['ECOD_excluded_PDB']:excluded.update(tuple(k) for k in v['domain_keys'])
    audit=[];queue=[]
    for r in specs:
        sets=[{tuple(k) for k in mappings.get((r[p],r[c]),{}).get('domain_keys',[])} for p,c in [('apo','apo_chain'),('holo','holo_chain')]]
        reason='pass'
        if not all(sets) or sets[0]!=sets[1]:reason='official_ECOD_missing_or_discordant'
        elif set.union(*sets)&excluded:reason='official_ECOD_prohibited_family_overlap'
        audit.append(dict(candidate_id=r['physical_sampling_sha256'],reason=reason,ECOD_by_state=[sorted(s) for s in sets]))
        if reason=='pass':queue.append(dict(source='PDB_direct',source_group=r['uniprot_id'],sequence_group_id=original.digest(r['sequence']),
            candidate_id=r['physical_sampling_sha256'],pdb_A=r['apo'],pdb_B=r['holo'],
            reference_A=dict(kind='auth',chain=r['apo_chain']),reference_B=dict(kind='auth',chain=r['holo_chain']),
            CATH=r['conservative_family'][5:].split(','),Pfam=r['source_pfams'],ECOD_H=sorted(sets[0])))
    write_jsonl(OUT/'official_ECOD_audit.jsonl',audit)
    queue.sort(key=lambda r:(original.digest(r['source_group']),r['candidate_id']))
    path=DATA/'source.jsonl'
    if path.exists():assert read_jsonl(path)==queue
    else:write_jsonl(path,queue)
    dump(OUT/'qualification.json',dict(cath_qualified=len(specs),ecod_qualified=len(queue),
        reasons=dict(Counter(r['reason'] for r in audit))))
    subprocess.run([sys.executable,'-m','conformation_grounding.release_contact_expansion','--network','--target','37',
        '--direct-candidates',str(path),'--output-root',str(DATA),'--pair-prefix','dev18scoped','--prefetch','6'],check=True)
    print(json.dumps(load(DATA/'summary.json')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['select','screen']);a=p.parse_args()
    {'select':select,'screen':screen}[a.step]()
