"""License-clear CryptoBench expansion with unchanged geometry/quality rules.

Only the MIT-distributed CryptoBench source is used to select new pairs. Existing
coordinates may be reused by content hash; historical pairs/roles are immutable.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,math,re,shutil
from pathlib import Path
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from .io import ROOT,dump,load,read_jsonl,write_jsonl,sha256,stamp,fetch
from .geometry import read_chain,sample_questions,Reject
from .publication_contact import compare_parsers,known_preparation_reasons,assess_endpoint,deposited_chemistry
from .week2_contact_gate import read_primary,read_verifier,primary_distance,verifier_distance,primary_contact,verifier_contact,control_cases
from .week1_quality_followup import read_atoms,b_statistics,unique_atom,peptide_measurement

OUT=ROOT/'datasets/release_expansion_20261025'
SOURCE=ROOT/'data_manifest/upstream/cryptobench.json'
SEED=20261025


def candidates(body,excluded_groups):
    groups=defaultdict(dict)
    for apo,rows in body.items():
        for row in rows:
            if row['uniprot_id'] in excluded_groups:continue
            r={'source':'CryptoBench','source_group':row['uniprot_id'],
                'pdb_A':apo.upper(),'pdb_B':row['holo_pdb_id'].upper(),
                'reference_A':{'kind':'auth','chain':row['apo_chain']},
                'reference_B':{'kind':'auth','chain':row['holo_chain']},
                'upstream_site_A':row['apo_pocket_selection'],'upstream_site_B':row['holo_pocket_selection']}
            key=json.dumps(r,sort_keys=True)
            r['candidate_id']=hashlib.sha256(key.encode()).hexdigest()
            groups[r['source_group']][key]=r
    ordered={g:sorted(rows.values(),key=lambda r:r['candidate_id']) for g,rows in groups.items()}
    order=sorted(ordered,key=lambda g:hashlib.sha256((str(SEED)+g).encode()).hexdigest())
    return [ordered[g][level] for level in range(max(map(len,ordered.values()),default=0)) for g in order if len(ordered[g])>level]

def exclude_candidate_pool(queue,excluded):
    """Separate acquisition shards conservatively by either cluster or sequence."""
    groups={r['source_group'] for r in excluded}
    sequences={r['sequence_group_id'] for r in excluded if r.get('sequence_group_id')}
    kept=[];decisions=[]
    for row in queue:
        reasons=[]
        if row['source_group'] in groups:reasons.append('source_group_in_excluded_candidate_pool')
        if row.get('sequence_group_id') in sequences:reasons.append('exact_sequence_in_excluded_candidate_pool')
        if reasons:decisions.append({'candidate_id':row['candidate_id'],'source_group':row['source_group'],'sequence_group_id':row.get('sequence_group_id'),'reasons':reasons})
        else:kept.append(row)
    return kept,decisions

def pair_prefix(value,direct):
    prefix=value if value is not None else ('r4' if direct else 'r3')
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',prefix):raise ValueError('invalid_pair_prefix')
    return prefix


def cache_paths():
    result={}
    for directory in (ROOT/'structures/raw',ROOT/'datasets/expanded_v2/structures/raw',OUT/'structures/raw'):
        for p in directory.glob('*.cif'):
            if p.with_suffix('.cif.source.json').exists():result.setdefault(p.stem.upper(),p)
    return result


def get_structure(pdb,cached,network):
    target=OUT/'structures/raw'/f'{pdb}.cif'
    if pdb in cached:
        source=cached[pdb]
        meta=load(source.with_suffix('.cif.source.json'))
        if sha256(source)!=meta['sha256']:raise ValueError('cached_source_hash_mismatch')
        if source.resolve()!=target.resolve():
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                shutil.copy2(source,target);shutil.copy2(source.with_suffix('.cif.source.json'),target.with_suffix('.cif.source.json'))
        return target
    if not network:raise FileNotFoundError('not_in_local_cache')
    return fetch(f'https://files.rcsb.org/download/{pdb}.cif',target)


def independently_validate(paths,chains,queries,pid):
    parsed={};pair_reasons=known_preparation_reasons(paths[0].stem,paths[1].stem)
    for s,path,chain in zip(('A','B'),paths,chains):
        m=chain['metadata'];p=read_primary(path,m['auth_chain'],m['label_chain']);v=read_verifier(path,m['auth_chain'],m['label_chain'])
        compare_parsers(p,v)
        doc=MMCIF2Dict(str(path));atoms=read_atoms(doc,m['label_chain'])
        bs=[a['B'] for res in atoms.values() if (a:=unique_atom(res,'CA')) is not None and math.isfinite(a['B'])]
        stats=b_statistics(bs) if bs else {'median':0.,'MAD':0.,'p90':0.,'n':0,'fraction_above_80':None}
        bonds={pos:peptide_measurement(atoms[pos],atoms[pos+1]) for pos in atoms if pos+1 in atoms}
        chemistry=deposited_chemistry(doc,m['auth_chain'],m['label_chain'])
        pair_reasons.extend(s+':'+r for r in chemistry['quarantine_reasons'])
        parsed[s]=(p,v,atoms,bonds,stats,chemistry)
    if parsed['A'][0]['chemical_sequence']!=parsed['B'][0]['chemical_sequence']:raise Reject('chemical_sequence_mismatch')
    if parsed['A'][5]['disulfide_topology']!=parsed['B'][5]['disulfide_topology']:pair_reasons.append('disulfide_topology_mismatch')
    evidence=[];controls=[]
    for i,q in enumerate(queries,1):
        qid=f'{pid}_q{i:02d}';positions=q['residues'];groups=[[p] for p in positions]
        reasons=list(pair_reasons);flags={};witness={};d={};dv={}
        for s in ('A','B'):
            p,v,atoms,bonds,stats,_=parsed[s]
            flags[s],local=assess_endpoint(positions,p,atoms,bonds,stats)
            reasons.extend(s+':'+x for x in local)
            witness[s]=[{'position':n,'primary':p['mapping'][n],'independent':v['mapping'][n],
                         'xyz':p['coords'][n],'independent_xyz':v['coords'][n]} for n in positions]
            d[s]=primary_distance(p['coords'],groups);dv[s]=verifier_distance(v['coords'],groups)
        label=primary_contact(d['A'],d['B']);other=verifier_contact(dv['A'],dv['B'])
        error=max(abs(d[s]-dv[s]) for s in ('A','B'))
        if error>1e-8 or label['change']!=other['change'] or label['change']!=q['change']:raise Reject('independent_truth_disagreement')
        if max(abs(d[s]-q[f'distance_{s}_angstrom']) for s in ('A','B'))>1e-8:raise Reject('generator_distance_disagreement')
        query_coords={s:{pos:parsed[s][0]['coords'][pos] for pos in positions} for s in ('A','B')}
        controls.extend(control_cases(qid,'contact',query_coords['A'],query_coords['B'],groups))
        evidence.append({'question_id':qid,'pair_id':pid,'positions':positions,'label':label,'independent_label':other,
            'distances':d,'independent_distances':dv,'max_independent_error_angstrom':error,
            'quality_qualified':not reasons,'quarantine_reasons':sorted(set(reasons)),
            'endpoint_flags':flags,'atom_witnesses':witness,'evaluator_only':True,'formal_test_authorized':False})
    if not all(r['passed'] for r in controls):raise Reject('deterministic_control_failed')
    labels={r['label']['change'] for r in evidence if r['quality_qualified']}
    if not(labels&{'gained','lost'} and labels&{'retained','absent'}):raise Reject('no_quality_qualified_change_and_stable_pair')
    return evidence,controls


def main():
    global OUT,SOURCE
    parser=argparse.ArgumentParser();parser.add_argument('--network',action='store_true');parser.add_argument('--target',type=int,default=200)
    parser.add_argument('--direct-candidates',type=Path);parser.add_argument('--output-root',type=Path)
    parser.add_argument('--pair-prefix');parser.add_argument('--exclude-source-queue',type=Path)
    parser.add_argument('--prefetch',type=int,default=0,help='Bounded look-ahead candidate downloads; never changes label/quality rules')
    args=parser.parse_args();prefix=pair_prefix(args.pair_prefix,bool(args.direct_candidates))
    if args.prefetch<0 or args.prefetch>32:raise ValueError('prefetch_outside_0_to_32')
    if args.direct_candidates:
        SOURCE=args.direct_candidates.resolve()
        if not SOURCE.is_relative_to(ROOT):raise ValueError('candidate_input_outside_workspace')
        OUT=ROOT/'datasets/rcsb_release_20261025'
    if args.output_root:
        destination=args.output_root.resolve()
        if not destination.is_relative_to(ROOT/'datasets') and not destination.is_relative_to(ROOT/'review'):
            raise ValueError('output_outside_dataset_or_review_workspace')
        OUT=destination
    if (OUT/'dataset.lock.json').exists():raise SystemExit('Dataset frozen; use new version')
    old=[r for root in (ROOT,ROOT/'datasets/expanded_v2') for r in read_jsonl(root/'data_manifest/pilot_manifest.jsonl')]
    if args.direct_candidates and (ROOT/'datasets/release_expansion_20261025/data_manifest/pilot_manifest.jsonl').is_file():
        old+=read_jsonl(ROOT/'datasets/release_expansion_20261025/data_manifest/pilot_manifest.jsonl')
    old_sequences={r['sequence_group_id'] for r in old};old_groups={r['source_group'] for r in old if r['source']=='CryptoBench'}
    config=load(ROOT/'configs/pilot.json')
    if args.direct_candidates:
        queue=read_jsonl(SOURCE)
        for row in queue:
            assert row['source']=='PDB_direct'
            row.setdefault('candidate_id',hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest())
        assert len({r['candidate_id'] for r in queue})==len(queue),'duplicate_candidate_ids'
    else:queue=candidates(load(SOURCE),old_groups)
    exclusion_decisions=[]
    if args.exclude_source_queue:
        excluded_source=args.exclude_source_queue.resolve()
        if not excluded_source.is_relative_to(ROOT):raise ValueError('excluded_queue_outside_workspace')
        queue,exclusion_decisions=exclude_candidate_pool(queue,read_jsonl(excluded_source))
    OUT.mkdir(parents=True,exist_ok=True)
    protocol={'source':'RCSB direct frozen search' if args.direct_candidates else 'CryptoBench MIT dataset v1','source_sha256':sha256(SOURCE),'seed':SEED,
        'target_new_pairs':args.target,'scope':'new geometry-only curation; no models or reassignment of exposed samples',
        'configuration':config,'candidate_order':'seeded group round-robin, cached candidates first as declared acquisition stratum',
        'old_pairs':len(old),'unused_source_groups':len({r['source_group'] for r in queue}),
        'license_scope':'PDB direct query and raw PDB CC0; owner new labels CC BY 4.0' if args.direct_candidates else 'CryptoBench selection MIT; underlying PDB CC0; new labels subject to owner CC BY 4.0 grant'}
    # Keep all legacy protocol fields exactly unchanged when new options are absent.
    if args.pair_prefix is not None:protocol['pair_prefix']=prefix
    if args.exclude_source_queue:
        protocol['excluded_source_queue']={'path':excluded_source.relative_to(ROOT).as_posix(),'sha256':sha256(excluded_source),
            'rule':'exclude same source_group OR same canonical entity sequence hash before geometry selection','excluded_candidates':len(exclusion_decisions)}
    if args.prefetch:protocol['download_prefetch_candidates']=args.prefetch
    if (OUT/'protocol.json').exists():assert load(OUT/'protocol.json')==protocol,'Protocol drift'
    else:
        dump(OUT/'protocol.json',protocol);write_jsonl(OUT/'data_manifest/candidates.jsonl',queue)
        if args.exclude_source_queue:write_jsonl(OUT/'data_manifest/source_pool_exclusions.jsonl',exclusion_decisions)
    def prior(name):return read_jsonl(OUT/name) if (OUT/name).exists() else []
    audit=prior('data_manifest/audit.jsonl');accepted=prior('data_manifest/pilot_manifest.jsonl');labels=prior('labels_private/pilot_labels.jsonl')
    evidence=prior('review/independent_evidence.jsonl');controls=prior('review/deterministic_controls.jsonl')
    seen={r['sequence_group_id'] for r in accepted}|old_sequences;seen_groups={r['source_group'] for r in accepted}
    done={r['candidate_id'] for r in audit if r['status']!='deferred_missing_cache' and r.get('exception_type') not in ('KeyError','AssertionError','TypeError')}
    cache=cache_paths();queue.sort(key=lambda r:not all(r['pdb_'+s] in cache for s in ('A','B')))
    downloads={}
    with ThreadPoolExecutor(max_workers=4 if args.prefetch else 2) as pool:
        for queue_index,c in enumerate(queue):
            if len(accepted)>=args.target:break
            if c['candidate_id'] in done or c['source_group'] in seen_groups:continue
            if not args.network and not all(c['pdb_'+s] in cache for s in ('A','B')):continue
            record={'candidate_id':c['candidate_id'],'source_group':c['source_group'],'pdb_A':c['pdb_A'],'pdb_B':c['pdb_B'],
                'acquisition_stratum':'cached' if all(c['pdb_'+s] in cache for s in ('A','B')) else 'new_download'}
            try:
                if args.prefetch:
                    for upcoming in queue[queue_index:queue_index+args.prefetch]:
                        if upcoming['candidate_id'] in done or upcoming['source_group'] in seen_groups:continue
                        for state in ('A','B'):
                            pdb=upcoming['pdb_'+state]
                            if pdb not in downloads:downloads[pdb]=pool.submit(get_structure,pdb,cache,args.network)
                    paths=[downloads[c['pdb_'+s]].result() for s in ('A','B')]
                else:paths=list(pool.map(lambda pdb:get_structure(pdb,cache,args.network),(c['pdb_A'],c['pdb_B'])))
                chains=[read_chain(p,c['reference_'+s]) for p,s in zip(paths,('A','B'))]
                a,b=chains
                if a['chemical_sequence']!=b['chemical_sequence']:raise Reject('full_construct_sequence_mismatch')
                if a['metadata']['disulfide_topology']!=b['metadata']['disulfide_topology']:raise Reject('disulfide_topology_mismatch')
                if any(r['metadata']['n_models']!=1 for r in chains):raise Reject('multimodel_structure')
                length=len(a['sequence']);group=hashlib.sha256(a['sequence'].encode()).hexdigest()
                if group in seen:raise Reject('previously_used_exact_sequence')
                if not config['min_length']<=length<=config['max_length']:raise Reject('length_outside_protocol')
                if len(set(a['coords'])&set(b['coords']))/length<config['min_common_ca_fraction']:raise Reject('insufficient_common_CA')
                swapped=int(c['candidate_id'][:8],16)%2==1
                if swapped:chains.reverse();paths.reverse();a,b=chains
                rng=np.random.default_rng(SEED+int(c['candidate_id'][:8],16))
                common,queries,pools=sample_questions(a,b,config,rng)
                pid=f"{prefix}_pair_{len(accepted)+1:04d}"
                new_evidence,new_controls=independently_validate(paths,chains,queries,pid)
                normalized={'pair_id':pid,'sequence':a['sequence'],'chain':'chain_1','positions':common,
                    'coordinates_A':{str(p):a['coords'][p].tolist() for p in common},'coordinates_B':{str(p):b['coords'][p].tolist() for p in common}}
                dump(OUT/'structures/normalized'/f'{pid}.json',normalized);dump(OUT/'mapping'/f'{pid}.json',{'A':a['mapping'],'B':b['mapping']})
                entry={'pair_id':pid,'sequence_group_id':group,'source':c['source'],'source_group':c['source_group'],'source_candidate':c,
                    'display_states_swapped':swapped,'sequence_length':length,'sequence':a['sequence'],'common_ca_count':len(common),
                    'chemical_sequence_identical':True,'scope':'intrachain_CA_only','raw_A':paths[0].relative_to(OUT).as_posix(),
                    'raw_B':paths[1].relative_to(OUT).as_posix(),'raw_sha256_A':sha256(paths[0]),'raw_sha256_B':sha256(paths[1]),
                    'metadata_A':a['metadata'],'metadata_B':b['metadata'],'question_count':len(queries),'available_label_pools':pools,
                    'normalized_sha256':sha256(OUT/'structures/normalized'/f'{pid}.json'),'review_scope':'all_questions_independent_geometry_and_endpoint_quality',
                    'human_approved':False,'model_exposed':False,'formal_test_authorized':False}
                accepted.append(entry);evidence.extend(new_evidence);controls.extend(new_controls)
                labels.extend({'question_id':f'{pid}_q{i:02d}','pair_id':pid,'sequence_group_id':group,**q,
                    'contact_A':q['distance_A_angstrom']<8,'contact_B':q['distance_B_angstrom']<8,
                    'delta_distance_angstrom':q['distance_B_angstrom']-q['distance_A_angstrom']} for i,q in enumerate(queries,1))
                seen.add(group);seen_groups.add(c['source_group']);record.update(status='accepted',pair_id=pid)
                print('ACCEPT',pid,c['pdb_A'],c['pdb_B'],flush=True)
            except Exception as error:
                status='rejected' if isinstance(error,(Reject,ValueError,FileNotFoundError)) else 'pipeline_error'
                record.update(status=status,reason=str(error),exception_type=type(error).__name__)
            audit.append(record)
            for name,rows in [('data_manifest/audit',audit),('data_manifest/pilot_manifest',accepted),('labels_private/pilot_labels',labels),
                ('review/independent_evidence',evidence),('review/deterministic_controls',controls)]:write_jsonl(OUT/(name+'.jsonl'),rows)
            if len(audit)%25==0:print('PROGRESS',len(audit),'accepted',len(accepted),flush=True)
            if record['status']=='pipeline_error':raise RuntimeError('Unexpected implementation/runtime error retained; repair before continuing: '+str(record))
    summary={'created_at_utc':stamp(),'accepted_pairs':len(accepted),'questions':len(labels),'quality_qualified_questions':sum(r['quality_qualified'] for r in evidence),
        'audited_candidates':len(audit),'rejections':dict(Counter(r.get('reason') for r in audit if r['status']=='rejected')),
        'controls_passed':len(controls),'max_independent_error_angstrom':max((r['max_independent_error_angstrom'] for r in evidence),default=0),
        'family_split':'pending_independent_official_domain_audit','model_runs':0,'formal_test_authorized':False}
    dump(OUT/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
