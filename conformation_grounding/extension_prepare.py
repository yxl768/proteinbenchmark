"""Prepare human review and matched-fact E6 arms without sending mail or training a model."""
from __future__ import annotations
import json
import argparse
import re
import zipfile
from collections import Counter
from .io import ROOT,dump,load,read_jsonl,sha256,stamp,write_jsonl
from .prompts import parse_payload
from .probe_controls import validate_split

def training():
    directory=ROOT/'experiments/training_ablation_dev_v1'
    if directory.exists(): raise ValueError('Training preparation already exists')
    split=validate_split(); chosen={r['pair_id']:r for r in split if r['split']=='train'}
    if any(r['dataset_root']!='datasets/expanded_v2' for r in chosen.values()): raise ValueError('Unexpected training dataset')
    root=ROOT/'datasets/expanded_v2'; requests={}
    for path,digest in load(root/'runs/pilot_v1/dataset.lock.json')['files'].items():
        if sha256(root/path)!=digest: raise ValueError('Training dataset changed')
    source=root/'questions/pilot_requests.jsonl'; lock=load(root/'questions/requests.lock.json')
    if sha256(source)!=lock['sha256']: raise ValueError('Training source request checksum changed')
    with source.open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['pair_id'] in chosen and row['variant'] in ('coordinates','se3'):
                requests[(row['question_id'].split(':')[-1],row['variant'],row['state'])]=row
    truths=[r for r in read_jsonl(root/'labels_private/pilot_labels.jsonl') if r['pair_id'] in chosen]
    arms={a:[] for a in ('single_state','paired','paired_invariance','paired_evidence')}
    instruction='Return exactly JSON with answer_A and answer_B, each contact iff the specified CA Euclidean distance is strictly less than 8 angstrom; otherwise no_contact. Use supplied coordinates only.\nInput:\n'
    for truth in truths:
        q=truth['question_id']; answers={s:'contact' if truth['contact_'+s] else 'no_contact' for s in ('A','B')}
        metadata={'unit_id':q,'pair_id':truth['pair_id'],'family_component_id':chosen[truth['pair_id']]['family_component_id'],
                  'independent_facts_per_unit':2,'split':'train'}
        single=[]
        for s in ('A','B'):
            row=requests[(q,'coordinates',s)]; payload=parse_payload(row['prompt'])
            prompt='Return exactly JSON with answer, contact iff CA distance is strictly less than 8 angstrom, otherwise no_contact.\nInput:\n'+json.dumps(payload,separators=(',',':'))
            single.append({'prompt':prompt,'target':{'answer':answers[s]},'state':s})
        arms['single_state'].append({**metadata,'examples':single,'training_objective':'mean two independent single-state token losses'})
        for arm,variant in (('paired','coordinates'),('paired_invariance','se3'),('paired_evidence','coordinates')):
            payloads={s:parse_payload(requests[(q,variant,s)]['prompt']) for s in ('A','B')}
            base={k:v for k,v in payloads['A'].items() if k!='coordinates'}
            payload={**base,'coordinates_A':payloads['A']['coordinates'],'coordinates_B':payloads['B']['coordinates']}
            target={'answer_A':answers['A'],'answer_B':answers['B']}; prefix=instruction
            if arm=='paired_evidence':
                target['evidence']={'atom_pair':base['query_atoms'],'distance_A_angstrom':round(truth['distance_A_angstrom'],4),
                    'distance_B_angstrom':round(truth['distance_B_angstrom'],4),'delta_distance_angstrom':round(truth['delta_distance_angstrom'],4)}
                prefix=prefix.replace('Use supplied coordinates only.','Also return evidence with atom_pair, distance_A_angstrom, distance_B_angstrom and delta_distance_angstrom=B-A. Use supplied coordinates only.')
            row={**metadata,'examples':[{'prompt':prefix+json.dumps(payload,separators=(',',':')),'target':target}],
                 'training_objective':'paired supervised token loss'}
            if arm=='paired_invariance':
                # Includes original and transformed views, average their losses per unit, same underlying facts.
                row['examples'].insert(0,arms['paired'][-1]['examples'][0])
                row['training_objective']='mean original/SE3-view supervised losses; invariance augmentation, NOT explicit representation consistency penalty'
            arms[arm].append(row)
    for arm,rows in arms.items(): write_jsonl(directory/(arm+'_private.jsonl'),rows)
    assert all({r['unit_id'] for r in rows}=={r['question_id'] for r in truths} for rows in arms.values())
    dump(directory/'protocol.json',{'created_at_utc':stamp(),'status':'data prepared; LLM training NOT_RUN; token/memory/profile gate remains',
        'source_split_lock_sha256':sha256(ROOT/'splits/family_holdout_v2/split.lock.json'),
        'source_requests_sha256':sha256(source),'source_truth_sha256':sha256(root/'labels_private/pilot_labels.jsonl'),
        'training_pairs':len(chosen),'training_family_components':len({r['family_component_id'] for r in chosen.values()}),
        'paired_units':len(truths),'unique_geometry_facts':2*len(truths),'arms':list(arms),'seeds':[7,17,27],
        'suggested_steps':200,'suggested_units_per_step':2,'suggested_total_output_token_budget_per_unit':512,
        'budgets_status':'Same protein/fact IDs frozen across arms. Actual tokenizer input/output counts, packing and optimizer memory must be profiled and matched before training; NOT claimed token-matched yet.',
        'evaluation':'expanded development families only for tuning, original pilot separately; test_candidate closed until release audit',
        'baseline':'original checkpoint, no adaptation, mandatory fifth comparison',
        'invariance_scope':'SE3 augmentation only; explicit consistency-loss variant requires separate implementation/version',
        'GPU_cap_remaining_hours':4.628055555555555,'GPU_training_submitted':False})
    dump(directory/'preparation.lock.json',{'files':{p.name:sha256(p) for p in directory.iterdir() if p.is_file()}})
    return {'train_pairs':len(chosen),'paired_units':len(truths),'arms':4,'seeds':3,'status':'NOT_RUN'}

def expert_packet(version='v1'):
    if not re.fullmatch(r'v[0-9]+',version): raise ValueError('Invalid packet version')
    directory=ROOT/('review/expert_packet_'+version); archive=ROOT/('deliverables/expert_review_'+version+'.zip')
    if directory.exists() or archive.exists(): raise ValueError('Expert packet already exists')
    selection=load(ROOT/'datasets/expanded_v2/review/stratified_candidate_selection.lock.json'); chosen=set(selection['selected_pairs'])
    records=[]; files={}; form=[]
    for dataset in ('.','datasets/expanded_v2'):
        root=ROOT/dataset; prefix='pilot' if dataset=='.' else 'test_candidate'
        truths=read_jsonl(root/'labels_private/pilot_labels.jsonl')
        reference_queries=[{'review_id':prefix+':'+t['pair_id'],**t} for t in truths
                           if dataset=='.' or t['pair_id'] in chosen]
        independent_queries=[{k:t[k] for k in ('review_id','question_id','residues')} | {'atom':'CA','contact_cutoff_angstrom':8.}
                             for t in reference_queries]
        write_jsonl(directory/('phase1_'+prefix+'_queries.jsonl'),independent_queries)
        write_jsonl(directory/('phase2_'+prefix+'_reference_private.jsonl'),reference_queries)
        for entry in read_jsonl(root/'data_manifest/pilot_manifest.jsonl'):
            if dataset!='.' and entry['pair_id'] not in chosen: continue
            identity=prefix+':'+entry['pair_id']; folder=prefix+'/'+entry['pair_id']
            panel=root/'review/panels'/f"{entry['pair_id']}.png"
            if not panel.exists(): raise ValueError('Missing review panel '+identity)
            for s in ('A','B'):
                path=root/entry['raw_'+s]
                if sha256(path)!=entry['raw_sha256_'+s]: raise ValueError('Source changed')
                files[folder+'/'+s+'.cif']=path
            files[folder+'/mapping.json']=root/'mapping'/f"{entry['pair_id']}.json"
            # Existing panels show reference contact labels, so separate from phase-1 independent review.
            files['phase2_reference_panels/'+folder+'.png']=panel
            records.append({'review_id':identity,'source':entry['source'],'source_candidate':entry['source_candidate'],
                'display_states_swapped':entry['display_states_swapped'],'raw_files':{s:folder+'/'+s+'.cif' for s in ('A','B')},
                'metadata_A':entry['metadata_A'],'metadata_B':entry['metadata_B'],'mapping':folder+'/mapping.json',
                'source_sha256':{s:entry['raw_sha256_'+s] for s in ('A','B')},'sequence_length':entry['sequence_length'],
                'chemical_sequence_identical_automated':entry['chemical_sequence_identical']})
            form.append({'review_id':identity,'reviewer_name':None,'reviewer_affiliation':None,'reviewed_at_utc':None,
                'sequence_and_chemistry_verified':None,'residue_mapping_verified':None,'local_atom_completeness_verified':None,
                'biological_states_supported':None,'assembly_and_partner_mapping_verified':None,
                'independent_gate_residue_sets':None,'gate_annotation_source':None,'pocket_ROI_and_seed_annotation':None,
                'status':'pending','exclude_reason':None,'notes':None,'human_signature_or_confirmation':None})
    write_jsonl(directory/'source_manifest.jsonl',records)
    for reviewer in (1,2): write_jsonl(directory/f'reviewer_{reviewer}_form.jsonl',form)
    dump(directory/'review_protocol.json',{'created_at_utc':stamp(),'pilot_pairs':30,'test_candidate_stratified_pairs':len(chosen),
        'status':'prepared only, no invitations sent, no appointments booked, no human approvals',
        'proposed_reviewers':2,'reviewer_identities':None,'deadline':None,
        'blinding':'model-output blind, independent reviewers. Phase 1 raw coordinates/mapping before phase 2 reference-labelled panels; panels are NOT reference-blind.',
        'workflow':['independent raw-coordinate and source audit','record phase-1 decision and independent site definitions',
                    'open phase-2 panels and audit reference measurements','adjudicate every disagreement with third expert or project lead',
                    'all numerical disagreements and missing-atom warnings must be reviewed; sign before release'],
        'release_requirements':'30-pair pilot audit and formal stratified/all-warning audit are separate. This packet alone does not approve all 155 test candidates or complete structural-domain isolation.',
        'minimum_fields':'real reviewer identity, timestamp, decision, source, notes and signature/confirmation; AI must never populate approvals'})
    files.update({p.name:p for p in directory.iterdir() if p.is_file()})
    dump(directory/'packet_manifest.json',{'files':{name:{'sha256':sha256(path),'bytes':path.stat().st_size} for name,path in files.items()},
        'excluded':'model responses, model metrics, AI decisions, API keys, HPC credentials; unselected test-candidate question labels not included'})
    files['packet_manifest.json']=directory/'packet_manifest.json'
    archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for name,path in sorted(files.items()): z.write(path,name)
    dump(directory/'delivery.json',{'archive':archive.relative_to(ROOT).as_posix(),'sha256':sha256(archive),
        'bytes':archive.stat().st_size,'review_items':len(form),'external_delivery_status':'NOT_SENT'})
    return {'review_items':len(form),'archive_bytes':archive.stat().st_size,'status':'NOT_SENT'}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--section',choices=('both','training','expert'),default='both')
    parser.add_argument('--packet-version',default='v1'); args=parser.parse_args()
    if args.section in ('both','training'): print('Training',training())
    if args.section in ('both','expert'): print('Expert packet',expert_packet(args.packet_version))

if __name__=='__main__': main()
