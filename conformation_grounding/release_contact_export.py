"""Create clean, licensed contact artifacts; never copy historical mixed manifests."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import shutil
from .io import ROOT,dump,load,read_jsonl,write_jsonl,sha256,stamp


def verify_hashes(base,files):
    for relative,digest in files.items():
        path=(base/relative).resolve()
        if not path.is_relative_to(base.resolve()):raise ValueError('Unsafe locked path')
        if not path.is_file() or sha256(path)!=digest:raise ValueError('Frozen source changed: '+relative)


def copy_raw(source,output,expected_digest=None):
    digest=sha256(source)
    if expected_digest is not None and digest!=expected_digest:raise ValueError('Raw source changed before copying')
    relative=Path('contact/raw')/(source.stem+'_'+digest[:12]+'.cif')
    target=output/relative;target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():shutil.copyfile(source,target)
    if sha256(target)!=digest:raise ValueError('Copied raw file hash mismatch')
    upstream=load(source.with_suffix('.cif.source.json'))
    assert upstream['sha256']==digest
    sanitized={k:upstream[k] for k in ('url','resolved_url','retrieved_at_utc','sha256','bytes') if k in upstream}
    dump(target.with_suffix('.cif.source.json'),sanitized)
    return relative.as_posix(),digest


def export(output,expansions,joint=None):
    if not __debug__:raise RuntimeError('Artifact export requires Python without -O')
    output=Path(output).resolve()
    if not output.is_relative_to(ROOT/'review'):raise ValueError('Output outside review workspace')
    if output.exists() and any(output.iterdir()):raise ValueError('Use a new export destination')
    output.mkdir(parents=True)
    members={r['member_id']:r for r in read_jsonl(joint/'members.jsonl')} if joint else {}
    old=ROOT/'review/publication_candidate_20261025/contact_v2'
    verify_hashes(old,load(old/'manifest.lock.json')['files'])
    verify_hashes(ROOT,load(old/'input_files.sha256.json'))
    if joint:verify_hashes(joint,load(joint/'joint.lock.json')['files'])
    audit={r['question_id']:r for r in read_jsonl(old/'questions_evaluator_only.jsonl')}
    oldpairs={r['pair_id']:r for r in read_jsonl(old/'pair_inventory.jsonl')}
    pairs=[];labels=[];quarantine=[];provenance=[];exclusions=Counter()
    sources=[(ROOT,True),(ROOT/'datasets/expanded_v2',True)]+[(Path(x).resolve(),False) for x in expansions]
    for dataset,historical in sources:
        if not historical:
            lock=load(dataset/'dataset.lock.json')
            verify_hashes(dataset,lock['files'])
            # Locks may also pin rejected candidate caches. Every accepted source is
            # verified below; core curation records must additionally match the lock.
            for rel in ('data_manifest/pilot_manifest.jsonl','labels_private/pilot_labels.jsonl','review/independent_evidence.jsonl','protocol.json'):
                assert sha256(dataset/rel)==lock['files'][rel]
        root=dataset.relative_to(ROOT).as_posix()
        qtable=defaultdict(list)
        for q in read_jsonl(dataset/'labels_private/pilot_labels.jsonl'):qtable[q['pair_id']].append(q)
        if not historical:
            audit_new={r['question_id']:r for r in read_jsonl(dataset/'review/independent_evidence.jsonl')}
        for p in read_jsonl(dataset/'data_manifest/pilot_manifest.jsonl'):
            if p['source'] not in {'CryptoBench','PDB_direct'}:
                exclusions['unlicensed_inherited_pair_compilation']+=1;continue
            pid=root+'::'+p['pair_id'];member_id=root+':'+p['pair_id']
            eligible=[];excluded=[]
            for q in qtable[p['pair_id']]:
                evidence=audit[root+'::'+q['question_id']] if historical else audit_new[q['question_id']]
                record={'question_id':root+'::'+q['question_id'],'pair_id':pid,'positions':q['residues'],
                    'distances':{s:q['distance_'+s+'_angstrom'] for s in ('A','B')},
                    'change':q['change'],'contact_A':q['contact_A'],'contact_B':q['contact_B'],
                    'quality_qualified':evidence['quality_qualified'],'quarantine_reasons':evidence['quarantine_reasons'],
                    'atom_witnesses':evidence['atom_witnesses'],
                    'max_independent_error_angstrom':evidence['max_independent_error_angstrom'],
                    'human_approved':False,'formal_test_authorized':False}
                (eligible if evidence['quality_qualified'] else excluded).append(record)
            if not eligible:
                exclusions['no_quality_qualified_questions']+=1;continue
            raw={}
            for s in ('A','B'):
                source=dataset/p['raw_'+s]
                assert sha256(source)==p['raw_sha256_'+s]
                path,digest=copy_raw(source,output,p['raw_sha256_'+s])
                meta=p['metadata_'+s]
                raw[s]={'path':path,'sha256':digest,'pdb_id':source.stem,
                        'auth_chain':meta['auth_chain'],'label_chain':meta['label_chain']}
            if historical:
                sequence=oldpairs[pid]['sequence'];original_role=oldpairs[pid]['frozen_split']
            else:sequence=p['sequence'];original_role='unscored_new_candidate'
            entry={'pair_id':pid,'member_id':member_id,'source':p['source'],'source_group':p['source_group'],
                'sequence':sequence,'sequence_group_id':p['sequence_group_id'],
                'raw_states':raw,'original_role':original_role,'scope':'deposited_intrachain_CA_geometry',
                'questions':len(eligible),'quality_quarantined_questions':len(excluded),
                'has_changed_and_stable':bool({q['change'] for q in eligible}&{'gained','lost'} and {q['change'] for q in eligible}&{'absent','retained'}),
                'human_approved':False,'formal_test_authorized':False,
                'same_PDB':raw['A']['pdb_id']==raw['B']['pdb_id']}
            if joint:
                member=members[member_id]
                entry.update({k:member[k] for k in ('homology_component_id','dependency_group_id','recommended_partition','partition_exposed','evaluation_authorized')})
            else:entry['recommended_partition']='pending_joint_split'
            pairs.append(entry);labels.extend(eligible);quarantine.extend(excluded)
            provenance.append({'pair_id':pid,'source':p['source'],'source_group':p['source_group'],
                'candidate_id':p.get('source_candidate',{}).get('candidate_id'),
                'source_manifest_sha256':sha256(dataset/'data_manifest/pilot_manifest.jsonl'),
                'curation_protocol_sha256':sha256(old/'protocol.json' if historical else dataset/'protocol.json'),
                'independent_acquisition_protocol_sha256':p.get('source_candidate',{}).get('protocol_sha256'),
                'selection_license':'MIT' if p['source']=='CryptoBench' else 'CC-BY-4.0',
                'coordinates_license':'CC0-1.0','new_labels_license':'CC-BY-4.0',
                'selection_provenance':'CryptoBench version 1; retain original MIT notice' if p['source']=='CryptoBench' else 'Frozen direct RCSB search and seeded entity selection; no third-party pair list'})
    assert len({r['pair_id'] for r in pairs})==len(pairs)
    for name,rows in [('manifest',pairs),('labels',labels),('quarantined_labels',quarantine),('provenance',provenance)]:
        write_jsonl(output/'contact'/f'{name}.jsonl',rows)
    shutil.copyfile(old/'protocol.json',output/'contact/quality_protocol.json')
    summary={'created_at_utc':stamp(),'pairs':len(pairs),'qualified_questions':len(labels),'quarantined_questions':len(quarantine),
        'closed_loop_pairs':sum(r['has_changed_and_stable'] for r in pairs),'sources':dict(Counter(r['source'] for r in pairs)),
        'partitions':dict(Counter(r['recommended_partition'] for r in pairs)),
        'label_counts':dict(Counter(r['change'] for r in labels)),'excluded_original_pairs':dict(exclusions),
        'same_PDB_pairs':sum(r['same_PDB'] for r in pairs),'model_runs':0,'human_approvals':0,
        'license_scope':'Coordinate files CC0; CryptoBench selection MIT with retained notice; new labels and independent compilation CC-BY-4.0',
        'formal_test_authorized':False}
    dump(output/'contact/summary.json',summary)
    dump(output/'contact/export.lock.json',{'source_code_sha256':sha256(Path(__file__)),
        'files':{p.relative_to(output/'contact').as_posix():sha256(p) for p in sorted((output/'contact').rglob('*')) if p.is_file()}})
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--expansion',type=Path,action='append',default=[]);p.add_argument('--joint',type=Path)
    a=p.parse_args();print(export(a.output,a.expansion,a.joint))
