"""Offline raw-response replay for the consolidated research release.

Run: python reproduce.py --output reproduced
The package is read-only; all new outputs go under --output.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import re
from pathlib import Path
import sys
import zipfile
if sys.version_info < (3,10):
    raise SystemExit('Python 3.10 or newer is required; tested with Python 3.13.5.')
import numpy as np

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'evaluation'))
from frozen.contact import score as contact_score
from frozen.parse import extract_json
from frozen.pairs import pair_rows,metric
from frozen.distance_metrics import assessed,summarize
from frozen.e6 import score_row
from frozen.bsa import grade
from frozen.pocket import score as score_pocket
from frozen.composition import assess as assess_composition, reconstruct, equivalent
from frozen.metrics import strict_object
from frozen.native_contact import score_row as score_native_contact
from frozen.native_choice import score_choice
from frozen.legacy_qa import score_row as score_legacy_qa
from paired_label_metrics import score as score_paired_labels
from visual_choice_metrics import score as score_visual_choice


def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def rows(path):return [json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def write_csv(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in data for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)


def verify_manifest():
    p=BASE/'data_manifest/MANIFEST.json'
    if not p.exists():raise FileNotFoundError(p)
    manifest=load(p)
    for name,entry in manifest['files'].items():
        path=BASE/name
        if not path.is_file() or sha(path)!=entry['sha256']:raise ValueError('File hash mismatch: '+name)
    return {'status':'passed','files':len(manifest['files'])}


def verify_response_archives():
    provenance=load(BASE/'data_manifest/public_evidence_20261209.json')
    total=0
    for entry in provenance['response_archives']:
        path=BASE/entry['path'];assert sha(path)==entry['sha256'],path
        original={}
        with zipfile.ZipFile(path) as archive:
            if entry['format']=='jsonl':
                for name,digest in entry['members_sha256'].items():
                    raw=archive.read(name);assert hashlib.sha256(raw).hexdigest()==digest,name
                    for line in raw.decode('utf-8-sig').splitlines():
                        if line.strip():
                            r=json.loads(line);assert r['request_id'] not in original
                            original[r['request_id']]=r
            else:
                for name in archive.namelist():
                    if '/responses/' in name and name.endswith('.json'):
                        r=json.loads(archive.read(name));assert r['request_id'] not in original
                        original[r['request_id']]=r
        exported={}
        for dataset in entry['datasets']:
            for r in rows(BASE/f'results/responses/{dataset}.jsonl'):
                response=r['response'];rid=response['request_id'];assert rid not in exported
                exported[rid]=response
        assert original==exported,entry['path']
        total+=len(original)
    assert total==provenance['archived_response_rows']
    return dict(archives=len(provenance['response_archives']),responses=total,original_fields_exact=True)


def parsed_response(response):
    r=dict(response)
    if not r.get('transport_error'):
        try:r['prediction']=extract_json(r.get('raw_response'));r['error']=None
        except (TypeError,ValueError) as e:r['prediction']=None;r['error']='original_protocol_parse_error: '+str(e)
    return r


def fail_type(raw,valid,label,evidence,complete,missing=False):
    if missing:return 'missing_response'
    if not isinstance(raw,str) or not raw.strip():return 'blank_final_text'
    if not valid:return 'invalid_schema'
    if not label:return 'wrong_label_or_inappropriate_refusal'
    if not evidence:return 'wrong_or_missing_evidence'
    return 'complete' if complete else 'other_failure'


def joined_rows(item):
    targets = {}
    for row in rows(BASE/item['labels_path']):
        key = row['label_key']
        if key in targets:
            raise ValueError(f"Duplicate evaluator label: {key}")
        targets[key] = row
    result = []
    for response in rows(BASE/item['response_path']):
        label = targets[response.pop('label_key')]
        record = dict(request=label['request'], **response)
        if 'target' in label:
            record['target'] = label['target']
        if 'expected_scores' in label:
            record['expected_score'] = label['expected_scores'][response['model']]
        result.append(record)
    return result


def check_geometry(registry):
    checked=Counter(); errors=[]
    for item in registry:
        name=item['id'];qpath=BASE/'questions'/f'{name}.jsonl'
        if not qpath.exists() or not (name in ('contact','distance','gpt_distance_controls','atlas') or name.startswith(('functional','composition'))):continue
        targets={r['request']['request_id']:r['request'] for r in joined_rows(item)}
        for r in rows(qpath):
            t=targets[r['request_id']]
            assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']==t['prompt_sha256']
            if name.startswith('composition'):
                assert equivalent(reconstruct(r|{'task':t['task']}),t['expected'],1e-5),r['request_id']
                checked['composition_targets']+=1
            elif name=='contact':
                p=json.loads(r['prompt'].split('\nInput:\n',1)[1])
                d=math.dist(*(p['coordinates'][a] for a in p['query_atoms']))
                error=abs(d-t['distance_angstrom']);errors.append(error)
                assert error<.001 and ('contact' if d<8 else 'no_contact')==t['answer']
                checked['contact_distances']+=1
            elif 'Data: ' in r['prompt']:
                p=json.loads(r['prompt'].rsplit('Data: ',1)[1]);truth=t['target']
                # Coordinate, swapped, SE(3), repeated, renumbered and missing controls.
                for side in ('A','B'):
                    v=p.get(side)
                    if not isinstance(v,dict) or not isinstance(v.get('coordinates'),dict):continue
                    patches=v['query_patches']
                    means=[[math.fsum(v['coordinates'][a][j] for a in patch)/len(patch) for j in range(3)] for patch in patches]
                    d=math.dist(*means);error=abs(d-truth['distance_'+side]);errors.append(error)
                    assert error<.001,(name,r['request_id'],side,error)
                    checked[name+'_state_distances']+=1
    # Check the exact native PDB inputs against the archived single-state targets.
    native=next((item for item in registry if item['id']=='prot2chat'),None)
    if native:
        native_targets={r['request']['request_id']:r['request'] for r in joined_rows(native)}
        pdb_cache={};native_rounding_error=0.
        for q in rows(BASE/'questions/prot2chat.jsonl'):
            t=native_targets[q['request_id']]
            assert hashlib.sha256(q['prompt'].encode()).hexdigest()==q['prompt_sha256']==t['prompt_sha256']
            transport=q.get('transport')
            if not transport:
                assert t['expected_abstain'];continue
            path=BASE/transport['pdb_path'];digest=transport['pdb_sha256']
            if digest not in pdb_cache:
                assert sha(path)==digest
                pdb_cache[digest]={int(line[22:26]):[float(line[a:b]) for a,b in ((30,38),(38,46),(46,54))]
                    for line in path.read_text().splitlines() if line.startswith('ATOM') and line[12:16].strip()=='CA'}
            points=[pdb_cache[digest][int(atom.split(':')[1])] for atom in t['atom_pair']]
            d=math.dist(*points);error=abs(d-t['distance_angstrom'])
            native_rounding_error=max(native_rounding_error,error)
            # Each PDB coordinate is rounded to 3 decimals: two-point distance
            # error is bounded by sqrt(3)*0.001 angstrom.
            assert error<=math.sqrt(3)*.001+1e-10,q['request_id']
            assert ('contact' if d<8 else 'no_contact')==t['answer']
            checked['prot2chat_pdb_distances']+=1
        checked['prot2chat_pdb_files']=len(pdb_cache)
    split=load(BASE/'splits/contact_members.json')
    for key in split['main_heldout']:
        assert not set(split['main_heldout'][key])&set(split['main_development'][key]),key
    return dict(counts=dict(checked),max_distance_error=max(errors),train_test_group_overlap=0,
                native_pdb_rounding_max_error=native_rounding_error if native else None)


def replay_raw_structures(raw_dir):
    """Parse the deposited mmCIF twice, independently of the prompt generator."""
    import gemmi
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    index=load(BASE/'mapping/contact_states.json')
    targets={r['request']['request_id']:r['request'] for r in joined_rows(next(item for item in load(BASE/'data_manifest/dataset_registry.json') if item['id']=='contact'))}
    needed=defaultdict(set)
    for pair in index:
        for state in pair['states'].values():
            for atom in state['atom_mapping'].values():
                needed[state['file']].add((atom['label_chain'],str(atom.get('label_seq_id'))))
    coordinates={};chemistry={};parser_error=0.
    keys=['label_atom_id','label_asym_id','label_seq_id','label_alt_id','occupancy','Cartn_x','Cartn_y','Cartn_z','pdbx_PDB_model_num']
    for count,(filename,queries) in enumerate(sorted(needed.items()),1):
        path=raw_dir/filename
        if sha(path) != path.stem:
            raise ValueError(f"Raw structure hash mismatch: {path}")
        block=gemmi.cif.read(str(path)).sole_block()
        gd={'_atom_site.'+k:list(block.find_values('_atom_site.'+k)) for k in keys}
        for k in ('entity_id','num','mon_id'):gd['_entity_poly_seq.'+k]=list(block.find_values('_entity_poly_seq.'+k))
        bd=MMCIF2Dict(str(path))
        def extract(data):
            cols=[data['_atom_site.'+k] for k in keys]
            candidates=defaultdict(list)
            models=[str(v) for v in cols[-1]];first_model=min(models,key=lambda x:int(x))
            for row in zip(*cols):
                atom,chain,pos,alt,occ,x,y,z,model=row
                if atom!='CA' or (chain,pos) not in queries or str(model)!=first_model:continue
                candidates[(chain,pos)].append((alt not in ('.','?',''),-float(occ),alt,[float(x),float(y),float(z)]))
            result={k:sorted(v,key=lambda r:r[:3])[0][3] for k,v in candidates.items()}
            entities=defaultdict(list)
            for entity,num,mon in zip(*(data['_entity_poly_seq.'+k] for k in ('entity_id','num','mon_id'))):
                entities[entity].append((int(num),mon))
            return result,{k:sorted(v) for k,v in entities.items()}
        ga,gc=extract(gd);ba,bc=extract(bd)
        assert ga.keys()==ba.keys() and gc==bc,filename
        for k in ga:parser_error=max(parser_error,math.dist(ga[k],ba[k]));assert math.dist(ga[k],ba[k])<1e-10
        assert queries<=ga.keys(),(filename,queries-ga.keys())
        coordinates[filename]=ga;chemistry[filename]=gc
        if count%50==0:print('RAW_CIF',count,'/',len(needed),flush=True)
    pairs={p['pair_id']:p for p in index};max_error=0.
    for pair in index:
        a,b=(pair['states'][s] for s in 'AB')
        assert chemistry[a['file']][a['metadata']['entity_id']]==chemistry[b['file']][b['metadata']['entity_id']],pair['pair_id']
    for target in targets.values():
        state=pairs[target['pair_id']]['states'][target['state']];points=[]
        for atom in target['atom_pair']:
            mapped=state['atom_mapping'][atom.split(':')[1]]
            points.append(coordinates[state['file']][(mapped['label_chain'],str(mapped['label_seq_id']))])
        distance=math.dist(*points);error=abs(distance-target['distance_angstrom']);max_error=max(error,max_error)
        assert error<.001,(target['request_id'],error)
        assert ('contact' if distance<8 else 'no_contact')==target['answer']
    return dict(files=len(needed),pairs=len(index),state_labels=len(targets),parsers=['Gemmi','Bio.PDB.MMCIF2Dict'],
                parser_coordinate_max_error=parser_error,label_distance_max_error=max_error,full_chemical_sequences_equal=True)


def replay_answers(registry):
    tables=[]; failures=[];verifications={};all_scores={}
    for item in registry:
        if 'rows' not in item:continue
        name=item['id'];rs=joined_rows(item);assert len(rs)==item['rows']
        recomputed=[];buckets=defaultdict(list)
        for r in rs:
            t=r['request'];a=r['response'];raw=a.get('raw_response',a.get('text'))
            assert a['request_id']==t['request_id']
            if 'prompt_sha256' in a and 'prompt_sha256' in t:assert a['prompt_sha256']==t['prompt_sha256']
            if r['scorer']=='contact':
                a=parsed_response(a);s=contact_score(a['prediction'] if not a.get('error') else None,t,.5)
                valid=not s['technical_failure'];label=s['correct'];evidence=s['evidence_correct'];complete=label and evidence
            elif r['scorer']=='distance':
                s=assessed(t['target'],a);valid=s['schema_valid'];label=s['change_correct'];evidence=s['evidence_correct'];complete=s['complete_correct']
            elif r['scorer']=='paired_labels':
                s=score_paired_labels(raw,r['target']);valid=s['schema_valid'];label=s['triplet_correct'];evidence=True;complete=label
            elif r['scorer']=='visual_choice':
                s=score_visual_choice(a,r['target'],t['options']);valid=s['free_valid'];label=s['free_correct'];evidence=True;complete=label
            elif r['scorer']=='e6':
                s=score_row(t,r['target'],a);valid=s['schema_valid'];label=s['labels_correct'];evidence=s['distances_correct'] and s['witnesses_correct'];complete=s['complete_answer_correct']
            elif r['scorer']=='native_contact':
                s=score_native_contact(t,r['target'],a)
                s['at_token_limit']=a['output_tokens']==t['max_new_tokens']
                valid=s['schema_valid'];label=s['labels_correct'];evidence=s['distances_correct'] and s['witnesses_correct'];complete=s['complete_answer_correct']
            elif r['scorer']=='legacy_qa':
                s=score_legacy_qa(t,r['target'],a)
                s['at_token_limit']=a['output_tokens']==t.get('max_new_tokens',256)
                valid=s['schema_valid'];label=s['labels_correct'] if s['labels_correct'] is not None else s['change_correct'] if s['change_correct'] is not None else s['distances_correct']
                evidence=s['distances_correct'] and s['witnesses_correct'];complete=s['complete_answer_correct']
            elif r['scorer']=='native_choice':
                s=score_choice(t,r['target'],a)
                valid=s['greedy_valid'];label=s['greedy_correct'];evidence=True;complete=label
            elif r['scorer']=='bsa':
                s=grade(raw,t['target']);valid=s['schema_valid'];label=s['answer_correct'];evidence=all(s['numeric_correct'].values());complete=s['complete_correct']
            elif r['scorer']=='pocket':
                s=score_pocket(t,r['target'],a);valid=s['schema_valid'];label=s['label_correct'];evidence=s['apertures_correct'] and s['volumes_correct'] and s['reachable_counts_correct'];complete=s['complete_answer_correct']
            elif r['scorer']=='composition':
                try:pred=strict_object(raw)
                except (ValueError,TypeError):pred=None
                s=assess_composition(pred,r['target']['expected'],t['task'])
                valid=s['schema_valid'];label=s['labels_correct'];evidence=s['evidence_correct'];complete=s['complete_correct']
            elif r['scorer']=='atlas':
                # Same free-answer parser as the frozen ATLAS scorer, lines 118-121.
                pred=re.fullmatch(r'\s*([A-E])\s*[.]?\s*',raw)
                s=dict(free_valid=bool(pred),free_correct=bool(pred and pred[1]==r['target']['correct_letter']))
                valid=s['free_valid'];label=s['free_correct'];evidence=True;complete=label
            else:raise ValueError(r['scorer'])
            expected=r.get('expected_score')
            if expected is not None:
                for k,v in s.items():
                    if k in expected:
                        matches=math.isclose(expected[k],v,rel_tol=1e-12,abs_tol=1e-12) if k=='option_mass' else expected[k]==v
                        assert matches,(name,r['model'],t['request_id'],k)
            row=dict(r,score=s,response=a)
            recomputed.append(row)
            condition=t.get('scope',t['condition']) if name=='fullchain' else t['condition']
            if name.startswith('composition'):condition=t['task']+':'+condition
            buckets[(r['model'],condition)].append(row)
            failures.append(dict(dataset=name,model=r['model'],condition=condition,request_id=t['request_id'],
                question_id=t['question_id'],group=t.get('group',t.get('block_id','')),
                failure_type=fail_type(raw,valid,label,evidence,complete),
                schema_valid=int(valid),label_correct=int(label),evidence_required=int(r['scorer'] not in ('atlas','native_choice','paired_labels','visual_choice')),
                evidence_correct=int(evidence) if r['scorer'] not in ('atlas','native_choice','paired_labels','visual_choice') else None,complete_correct=int(complete),
                tool_calls=len(a['tool_trace']) if 'tool_trace' in a else None,
                output_tokens=a.get('output_tokens',(a.get('usage') or {}).get('completion_tokens'))))
        all_scores[name]=recomputed
        for (model,condition),selected in buckets.items():
            if item.get('unit')=='paired_question' and selected[0]['scorer']=='contact':
                pp=pair_rows([r['request'] for r in selected],[r['response'] for r in selected])
                for subset,part in [('all',pp),('changed',[p for p in pp if p['changed']]),('stable',[p for p in pp if not p['changed']])]:
                    if not part:continue
                    for field in ('pair_correct','evidence_pair_correct'):
                        v=metric(part,field)
                        tables.append(dict(dataset=name,model=model,condition=condition,subset=subset,metric=field,unit='paired_question',
                            n=v['n'],groups=v['blocks'],correct=v['sum'],micro=v['sum']/v['n'],macro=v['group_macro'],ci_low=v['CI95'][0],ci_high=v['CI95'][1]))
                if name=='contact':
                    aliases={'Qwen3.5-9B BF16':'qwen35_9b_archived','Qwen3.5-27B BF16':'qwen35_27b_bf16_full','GPT-OSS-20B MXFP4':'gpt_oss_20b_sycl_full'}
                    old=rows(BASE/'results/evidence/scale_extension_20261129/strong'/(aliases[model]+'.pair_scores.jsonl'))
                    assert {p['question_id']:p for p in pp}=={p['question_id']:p for p in old},model
                elif name=='fullchain':
                    old=[v for v in rows(BASE/'results/evidence/fullchain_contact_20261202/pair_scores.jsonl') if v['scope']==condition]
                    assert {p['question_id']:dict(p,scope=condition) for p in pp}=={p['question_id']:p for p in old}
            elif selected[0]['scorer']=='distance':
                selectors={'all':lambda r:True}
                if name=='distance':selectors.update(primary_quality=lambda r:r['request']['cohort']=='family_isolated' and r['request']['quality_qualified'])
                if name.startswith('functional'):selectors.update(external=lambda r:r['request']['cohort']=='external_functional_diagnostic',overlap=lambda r:r['request']['cohort']=='E6_family_overlap')
                if name=='gpt_distance_controls':selectors.update(functional=lambda r:r['request']['scope']=='functional',distance=lambda r:r['request']['scope']=='distance_representative')
                for subset,select in selectors.items():
                    part=[dict(r['request'],score=r['score']) for r in selected if select(r)]
                    if not part:continue
                    v=summarize(part)
                    for field in ('schema_valid','strict_change_correct','evidence_correct','complete_correct'):
                        m=v['metrics'][field];ci=m['family']['ci95']
                        tables.append(dict(dataset=name,model=model,condition=condition,subset=subset,metric=field,unit='paired_question',
                            n=len(part),groups=v['groups'],correct=m['correct'],micro=m['correct']/len(part),macro=m['family']['mean'],ci_low=ci[0] if ci else None,ci_high=ci[1] if ci else None))
            else:
                if selected[0]['scorer']=='paired_labels':fields=('schema_valid','pair_correct','triplet_correct','abstention_correct')
                elif selected[0]['scorer']=='visual_choice':fields=('free_valid','free_correct','restricted_correct')
                elif name=='training':fields=('labels_correct','complete_answer_correct')
                elif name.startswith('pocket_'):fields=('label_correct','complete_answer_correct')
                elif name.startswith('composition') or name=='native_regional_count':fields=('schema_valid','labels_correct','evidence_correct','complete_correct')
                elif name=='native_interface_json':fields=('schema_valid','labels_correct','change_correct','distances_correct','witnesses_correct','complete_answer_correct')
                elif name.startswith('legacy_') or name=='guide_gate_controls':fields=('schema_valid','labels_correct','change_correct','distances_correct','witnesses_correct','complete_answer_correct')
                elif name=='native_interface_choice':fields=('greedy_valid','greedy_correct','restricted_correct')
                elif name=='atlas':fields=('free_valid','free_correct')
                else:fields=('answer_correct','complete_correct')
                subsets=[('all',selected)]
                if name.startswith('native_'):
                    subsets.extend((system,[r for r in selected if r['request']['system']==system])
                                   for system in sorted({r['request']['system'] for r in selected}))
                for subset,part in subsets:
                    for field in fields:
                        measured=[r for r in part if r['score'][field] is not None]
                        if not measured:continue
                        correct=sum(bool(r['score'][field]) for r in measured)
                        tables.append(dict(dataset=name,model=model,condition=condition,subset=subset,metric=field,unit='request',n=len(measured),correct=correct,micro=correct/len(measured)))
        verifications[name]=dict(answer_records=len(rs),models=len(item['models']),raw_scores_recomputed=True)
        print('REPLAY',name,len(rs),flush=True)
    return tables,failures,verifications,all_scores


def replay_probes():
    p=BASE
    x=np.load(p/'labels_private/probes/features_private.npz');support=np.load(p/'results/probes/support.npz');expected=np.load(p/'results/probes/predictions.npz')
    rr=rows(p/'labels_private/probes/evaluation_rows_private.jsonl');table=[]
    for name in expected.files:
        head=dict(np.load(p/'baselines/probes/heads'/(name+'.npz')));track=name.rsplit('_h',1)[0]
        feature='esm3' if track=='esm3_shuffled_labels' else track
        valid=support[feature];features=(x[feature][valid]-head['mean'])/head['scale']
        hidden=np.tanh(features@head['w1']+head['b1']) if 'w1' in head else features
        pred=np.full(len(rr),-1,dtype=np.int64);pred[valid]=(hidden@head['w2']+head['b2']>=0).astype(int)
        assert np.array_equal(pred,expected[name]),name
        grouped=defaultdict(list)
        for r,v in zip(rr,pred):grouped[r['question_id']].append((r,int(v)==r['target']))
        ps=[]
        for qid,parts in grouped.items():
            r=parts[0][0];assert len(parts)==2
            ps.append(dict(question_id=qid,pair_id=r['pair_id'],block_id=r['block_id'],correct=all(s for _,s in parts),changed=r['change'] in ('gained','lost')))
        for subset,part in [('all',ps),('changed',[r for r in ps if r['changed']])]:
            # Model point estimates use the same pair -> group hierarchy; archived
            # probe CIs use their original 20261106 seed and remain in evidence.
            m=metric(part,'correct')
            table.append(dict(model=name,subset=subset,n=m['n'],groups=m['blocks'],correct=m['sum'],macro=m['group_macro']))
    return dict(heads=len(expected.files),states_per_head=len(rr),predictions_exact=True),table


def verify_training(all_scores):
    expected=load(BASE/'results/evidence/gap_closure_20261127/e6/e6_fp32_equal_flops.summary.json')
    scores=all_scores['training'];result=[]
    for arm,metrics in expected['paired_metrics'].items():
        part=[r for r in scores if r['model'].startswith(arm+'/') and r['request']['condition']=='paired']
        assert len(part)==192,(arm,len(part))
        for field in ('labels_correct','complete_answer_correct'):
            count=sum(bool(r['score'][field]) for r in part);assert count==metrics[field]['success'],(arm,field,count)
            result.append(dict(arm=arm,metric=field,n=192,questions=64,seeds=3,groups=32,correct=count,macro=metrics[field]['group_macro'],ci95=metrics[field]['group_bootstrap_ci95']))
    return result


def native_control_summary(all_scores):
    matched=defaultdict(dict)
    for row in all_scores['native_interface_choice']:
        request=row['request']
        key=(request['system'],request['question_id'],request['permutation'])
        condition=request['condition']
        assert condition not in matched[key],(key,condition)
        matched[key][condition]=row
    systems=defaultdict(list)
    reverse={'gained':'lost','lost':'gained','retained':'retained','absent':'absent'}
    for (system,question,menu),conditions in matched.items():
        assert set(conditions)=={'native_AB','swapped','sequence','text_facts'}
        native=conditions['native_AB']
        assert all(row['request']['options']==native['request']['options'] for row in conditions.values())
        assert all(conditions[c]['request']['sequence_sha256']==native['request']['sequence_sha256'] for c in ('swapped','sequence'))
        truth=native['target']['expected']
        assert conditions['swapped']['target']['expected']==reverse[truth]
        systems[system].append(dict(
            question=question,menu=menu,truth=truth,
            native_correct=native['score']['restricted_correct'],
            facts_correct=conditions['text_facts']['score']['restricted_correct'],
            sequence_abstained=conditions['sequence']['score']['restricted_correct'],
            swapped_correct=conditions['swapped']['score']['restricted_correct'],
            same_after_swap=native['score']['restricted_category']==conditions['swapped']['score']['restricted_category']))
    summary={}
    for system,records in sorted(systems.items()):
        changed=[r for r in records if r['truth'] in ('gained','lost')]
        assert len(records)==18 and len(changed)==6
        summary[system]=dict(
            questions=len({r['question'] for r in records}),menu_presentations=len(records),
            native_correct=sum(r['native_correct'] for r in records),
            facts_correct=sum(r['facts_correct'] for r in records),
            sequence_correct_abstentions=sum(r['sequence_abstained'] for r in records),
            changed_native_and_swap_correct=sum(r['native_correct'] and r['swapped_correct'] for r in changed),
            changed_same_answer_after_swap=sum(r['same_after_swap'] for r in changed))
    native_ids=('native_interface_json','native_interface_choice','native_regional_count')
    counts={name:len(all_scores[name]) for name in native_ids}
    assert counts==dict(native_interface_json=207,native_interface_choice=216,native_regional_count=27)
    return dict(responses=sum(counts.values()),history_responses=423,regional_responses=27,
                systems=summary,answer_counts=counts,total_presentations=len(matched))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',default='reproduced');parser.add_argument('--verify-only',action='store_true');parser.add_argument('--raw-structures',type=Path,metavar='CIF_DIRECTORY');args=parser.parse_args()
    integrity=verify_manifest()
    if args.verify_only:print(json.dumps(integrity));return
    output=Path(args.output).resolve()
    protected=['data_manifest', 'splits', 'structures', 'mapping', 'labels_private', 'questions', 'baselines', 'evaluation', 'configs', 'results', 'docs']
    if (BASE/'data_manifest/MANIFEST.json').exists():protected.append('results')
    if output==BASE or any(output.is_relative_to(BASE/n) for n in protected):
        raise ValueError('Use a separate output directory; bundled evidence and results are read-only')
    output.mkdir(parents=True,exist_ok=True)
    registry=load(BASE/'data_manifest/dataset_registry.json')
    geometry=check_geometry(registry)
    archives=verify_response_archives()
    tables,failures,verified,scores=replay_answers(registry)
    probes,probe_table=replay_probes();training=verify_training(scores)
    native=native_control_summary(scores);save(output/'native_results.json',native)
    from extended_metrics import compute
    extended=compute(scores,BASE,output)
    from family_extension_metrics import compute as compute_family_extension
    family_extension=compute_family_extension(scores,BASE,output)
    from evidence_audit import compute as compute_audit
    evidence_audit=compute_audit(scores,BASE,output)
    from completion_metrics import compute as compute_completion
    completion=compute_completion(scores,BASE,output)
    from delivery_metrics import compute as compute_delivery
    delivery=compute_delivery(scores,BASE,output)
    from review_delivery import compute as compute_review_delivery
    delivery_review=compute_review_delivery(BASE,output)
    from common_panel_metrics import compute as compute_common_panels
    common_panels=compute_common_panels(scores,BASE,output)
    from confirmation_precision import compute as compute_confirmation_precision
    confirmation_precision=compute_confirmation_precision(scores,BASE,output)
    from sequence_controls_results import compute as compute_sequence_controls
    sequence_controls=compute_sequence_controls(BASE,output)
    from answer_disposition import compute as compute_disposition
    disposition=compute_disposition(scores,BASE,output,sequence_controls)
    from probe_family_audit import compute as compute_probe_family_audit
    probe_family_audit=compute_probe_family_audit(BASE,output)
    from visual_information_audit import compute as compute_visual_information_audit
    visual_information_audit=compute_visual_information_audit(BASE,output)
    from reference_baselines import compute as compute_reference_baselines
    reference_baselines=compute_reference_baselines(BASE,output)
    from experiment_inventory import compute as compute_experiment_inventory
    experiment_inventory=compute_experiment_inventory(BASE,output)
    family_sources=None
    if family_extension['status']=='passed':
        from verify_family_sources import verify_sources
        family_sources=verify_sources();save(output/'family_source_verification.json',family_sources)
    write_csv(output/'results.csv',tables);save(output/'results.json',tables)
    write_csv(output/'failure_records.csv',failures)
    fs=Counter((r['dataset'],r['model'],r['condition'],r['failure_type']) for r in failures)
    write_csv(output/'failure_summary.csv',[dict(dataset=a,model=b,condition=c,failure_type=d,count=n) for (a,b,c,d),n in sorted(fs.items())])
    write_csv(output/'probe_results.csv',probe_table);save(output/'training_results.json',training)
    report=dict(success=True,manifest=integrity,geometry=geometry,answers=verified,answer_records=len(failures),
                combined_answer_records=sequence_controls['combined_completed_response_records'],probes=probes,
                training_verified=True,native_verified=True,original_response_archives=archives,
                extended_metrics=extended,family_extension=family_extension,family_sources=family_sources,evidence_audit=evidence_audit,completion=completion,delivery=delivery,delivery_review=delivery_review,
                common_panels=common_panels,answer_disposition=disposition,confirmation_precision=confirmation_precision,
                probe_family_audit=probe_family_audit,visual_information_audit=visual_information_audit,
                reference_baselines=reference_baselines,experiment_inventory=experiment_inventory,
                sequence_controls=dict(status=sequence_controls['status'],completed=sequence_controls['completed'],
                    observed_response_records=sequence_controls['observed_response_records'],
                    completed_response_records=sequence_controls['completed_response_records'],
                    combined_completed_response_records=sequence_controls['combined_completed_response_records']),
                python=sys.version.split()[0],numpy=np.__version__)
    if args.raw_structures:report['raw_structures']=replay_raw_structures(args.raw_structures)
    save(output/'verification.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
