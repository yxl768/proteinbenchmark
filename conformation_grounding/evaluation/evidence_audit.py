"""Matched reanalyses and publication audits using archived requests and answers."""
from collections import Counter, defaultdict
import hashlib
import csv
import json
import math
from pathlib import Path
import zipfile
import numpy as np

SEED=20261210
DRAWS=10000

def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(v):return hashlib.sha256(v).hexdigest()

def grouped(values,field):
    """Question-micro and equal-group macro; no CI for fewer than eight groups."""
    by=defaultdict(list)
    for r in values:by[r['group']].append(float(r[field]))
    means=np.array([np.mean(v) for _,v in sorted(by.items())])
    ci=None
    if len(means)>=8:
        draws=np.random.default_rng(SEED).choice(means,(DRAWS,len(means)),replace=True).mean(axis=1)
        ci=np.quantile(draws,[.025,.975]).tolist()
    return dict(n=len(values),groups=len(by),sum=float(sum(r[field] for r in values)),
        micro=float(np.mean([r[field] for r in values])),macro=float(means.mean()),ci95=ci)

def bits(r):
    s=r['score'];sc=r['scorer']
    if sc=='paired_labels':return dict(schema=s['schema_valid'],label=s['triplet_correct'],evidence=None,complete=s['triplet_correct'])
    if sc=='visual_choice':return dict(schema=s['free_valid'],label=s['free_correct'],evidence=None,complete=s['free_correct'])
    if sc=='contact':return dict(schema=not s['technical_failure'],label=s['correct'],evidence=s['evidence_correct'],complete=s['correct'] and s['evidence_correct'])
    label=next((s[k] for k in ('labels_correct','label_correct','answer_correct','strict_change_correct','change_correct','greedy_correct') if s.get(k) is not None),False)
    complete=next((s[k] for k in ('complete_answer_correct','complete_correct','greedy_correct') if k in s),False)
    evidence=next((s[k] for k in ('evidence_correct',) if k in s),
        all(s.get(k,False) for k in ('distances_correct','witnesses_correct')))
    if sc=='bsa':evidence=all(s['numeric_correct'].values())
    if sc=='pocket':evidence=all(s[k] for k in ('apertures_correct','volumes_correct','reachable_counts_correct'))
    if sc=='native_choice':evidence=None
    return dict(schema=s.get('schema_valid',s.get('greedy_valid',False)),label=label,evidence=evidence,complete=complete)

def e3(all_scores,base,out):
    wanted={'swapped','swapped_atoms','swapped_facts','swapped_surface_facts','se3','native_se3','se3_atoms','se3_full_atoms',
        'renumber','renumbered','anonymous','identical_A','identical_context','same_A','same_A_surface_facts',
        'missing','missing_B','missing_B_facts','missing_B_surface_facts','missing_all_surface_facts',
        'sequence','sequence_only','native_replaced','matching_hint','conflicting_hint','outside_only',
        'V_swapped','V_SE3','V_missing_B','V_same_A','S','N_outside','N_outside_SE3','N_outside_swapped'}
    table=[];failures=[];bucket=defaultdict(list)
    for ds,rr in all_scores.items():
        if ds=='visual_choice':continue  # Option-order averages and their diagnostics have a separate matched table.
        for r in rr:
            c=r['request']['condition']
            if c not in wanted and not (ds=='guide_gate_controls' and c=='paired'):continue
            # Requests for two states of the same question stay together.
            bucket[ds,r['model'],c,r['request'].get('task','')].append(r)
    for (ds,model,c,task),rr in sorted(bucket.items()):
        qq=defaultdict(list)
        for r in rr:
            key=r['request']['question_id']
            if ds=='native_interface_choice':key+='|menu='+str(r['request']['permutation'])
            qq[key].append(r)
        values=[]
        for qid,part in sorted(qq.items()):
            t=part[0]['request'];bs=[bits(r) for r in part]
            v=dict(question_id=qid,group=t.get('group',t.get('block_id',t.get('system','unknown'))),
                **{k:all(b[k] for b in bs) if bs[0][k] is not None else None for k in bs[0]})
            if ds=='native_interface_choice':v['restricted']=all(r['score']['restricted_correct'] for r in part)
            values.append(v)
        table.append(dict(dataset=ds,model=model,condition=c,task=task,requests=len(rr),questions=len({r['request']['question_id'] for r in rr}),
            unit='menu_presentation' if ds=='native_interface_choice' else 'question',
            metrics={k:grouped(values,k) for k in ('schema','label','evidence','complete','restricted') if k in values[0] and values[0][k] is not None}))
        failed=[r for r in rr if not bits(r)['complete']]
        if failed:
            # A reproducible example, chosen by request hash rather than severity.
            r=min(failed,key=lambda r:sha(r['request']['request_id'].encode()))
            t=r.get('target',r['request'].get('target',{}))
            failures.append(dict(dataset=ds,model=model,condition=c,request_id=r['request']['request_id'],
                question_id=r['request']['question_id'],score=r['score'],
                target={k:v for k,v in t.items() if k not in ('visible','input','sequence','expected_scores')},
                response_path=f'results/responses/{ds}.jsonl',raw_response=r['response'].get('raw_response')))
    hint=[]
    for model in sorted({r['model'] for r in all_scores['guide_gate_controls']}):
        by=defaultdict(dict)
        for r in all_scores['guide_gate_controls']:
            if r['model']==model:by[r['request']['question_id']][r['request']['condition']]=r
        if not all('conflicting_hint' in v for v in by.values()):continue
        for qid,cc in sorted(by.items()):
            vals={c:r['score']['parsed'].get('change') for c,r in cc.items()}
            hint.append(dict(model=model,question_id=qid,predictions=vals,truth=cc['paired']['target']['change'],
                false_hint=cc['conflicting_hint']['target']['visible']['external_annotation']['claimed_change'],
                neutral_and_conflict_correct=cc['paired']['score']['change_correct'] and cc['conflicting_hint']['score']['change_correct'],
                false_hint_endorsed=vals['conflicting_hint']==cc['conflicting_hint']['target']['visible']['external_annotation']['claimed_change']))
    # Verify the controlled variable directly in each of the 55 visible prompts.
    geometry=0
    for r in all_scores['guide_gate_controls']:
        data=r['target']['visible']
        for side in 'AB':
            v=data[side];centers=[[math.fsum(v['coordinates'][a][j] for a in patch)/len(patch) for j in range(3)] for patch in v['query_patches']]
            assert abs(math.dist(*centers)-r['target']['states'][side]['distance'])<1e-9
            geometry+=1
        if r['request']['condition']=='identical_context':assert data['A']==data['B']
        if r['request']['condition']=='outside_only':
            query={a for patch in data['A']['query_patches'] for a in patch}
            assert all((data['A']['coordinates'][a]==data['B']['coordinates'][a])==(a in query) for a in data['A']['coordinates'])
    for model in sorted({r['model'] for r in all_scores['guide_gate_controls']}):
        by=defaultdict(dict)
        for r in all_scores['guide_gate_controls']:
            if r['model']==model:by[r['request']['question_id']][r['request']['condition']]=r
        for cc in by.values():
            if 'conflicting_hint' not in cc:continue
            for c in ('matching_hint','conflicting_hint'):
                assert all(cc[c]['target']['visible'][s]==cc['paired']['target']['visible'][s] for s in 'AB')
    save(out/'e3_controls.json',dict(statistical_unit='question; all required state responses must pass',guide_state_distances_verified=geometry,
        bootstrap=dict(unit='original group',seed=SEED,draws=DRAWS,min_groups=8),tables=table,hint_pairs=hint))
    save(out/'e3_failure_examples.json',failures)
    flattened=[]
    for r in table:
        v={k:r[k] for k in ('dataset','model','condition','task','requests','questions','unit')}
        for name,m in r['metrics'].items():
            for k,x in m.items():v[name+'_'+k]=json.dumps(x) if isinstance(x,list) else x
        flattened.append(v)
    with (out/'e3_controls.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in flattened for k in r)));w.writeheader();w.writerows(flattened)
    return dict(tables=len(table),failure_examples=len(failures),guide_responses=len(all_scores['guide_gate_controls']))

def protocol_comparison(all_scores,out):
    models=defaultdict(lambda:defaultdict(dict))
    for r in all_scores['training']:
        if r['request']['condition'] in ('single_A','single_B','paired'):
            models[r['model']][r['request']['question_id']][r['request']['condition']]=r
    result=[];microdata=[]
    for model,qq in sorted(models.items()):
        assert len(qq)==64
        vals=[];usage=Counter()
        for qid,cc in sorted(qq.items()):
            assert set(cc)=={'single_A','single_B','paired'}
            a,b,p=(cc[c] for c in ('single_A','single_B','paired'))
            # Side labels are paired by the evaluator, never by a third model call.
            single=all(r['score']['labels_correct'] for r in (a,b))
            pair=p['score']['labels_correct'];trip=pair and p['score']['change_correct']
            v=dict(model=model,arm=model.split('/')[0],question_id=qid,group=p['request']['group'],
                single_pair=single,dual_pair=pair,dual_triplet=trip,
                single_complete=all(r['score']['complete_answer_correct'] for r in (a,b)),
                dual_complete=p['score']['complete_answer_correct'],delta_pair=int(pair)-int(single),
                delta_triplet=int(trip)-int(single))
            vals.append(v);microdata.append(v)
            for tag,rr in [('single',(a,b)),('dual',(p,))]:
                usage[tag+'_calls']+=len(rr)
                usage[tag+'_input_tokens']+=sum(r['response']['input_tokens'] for r in rr)
                usage[tag+'_output_tokens']+=sum(r['response']['output_tokens'] for r in rr)
        result.append(dict(model=model,metrics={k:grouped(vals,k) for k in ('single_pair','dual_pair','dual_triplet','single_complete','dual_complete','delta_pair','delta_triplet')},
            usage=dict(usage)))
    arms=[]
    for arm in sorted({r['arm'] for r in microdata}):
        rr=[r for r in microdata if r['arm']==arm]
        # All seeds of a family share one cluster; seeds do not increase its n.
        arms.append(dict(arm=arm,seeds=len({r['model'] for r in rr}),questions=64,
            metrics={k:grouped(rr,k) for k in ('single_pair','dual_pair','dual_triplet','single_complete','dual_complete','delta_pair','delta_triplet')}))
    save(out/'single_dual_comparison.json',dict(protocol='same checkpoint, 64 fixed questions, 32 original groups, coordinate+ESM3 inputs; greedy CPU FP32; 128 new tokens per call',
        bootstrap=dict(unit='32 groups, all seeds retained in each group',seed=SEED,draws=DRAWS),checkpoints=result,arms=arms))
    save(out/'single_dual_question_scores.json',microdata)
    return dict(checkpoints=len(result),questions=64,groups=32)

def tools_audit(all_scores,base,out):
    summary=[];calls=[]
    for ds in ('distance','functional','functional_extension','functional_cinnamomin','guide_gate_controls'):
        if ds not in all_scores:continue
        prompts={q['request_id']:q for q in rows(base/f'questions/{ds}.jsonl')}
        rr=[r for r in all_scores[ds] if (r['request']['condition']=='agent' or ds=='guide_gate_controls' and r['model'].endswith(' agent')) and (ds!='distance' or r['request']['cohort']=='family_isolated' and r['request']['quality_qualified'])]
        by=defaultdict(list)
        for r in rr:by[r['model']].append(r)
        for model,part in sorted(by.items()):
            counts=Counter(n=len(part));final_errors=Counter()
            for r in part:
                trace=r['response'].get('tool_trace',[]);counts['calls']+=len(trace)
                data=json.loads(prompts[r['request']['request_id']]['prompt'].rsplit('Data: ',1)[1])
                good=set();wrong_selection=False
                for call in trace:
                    action=call.get('action',{});side=action.get('state');valid=action.get('tool')=='centroid_distance' and side in ('A','B')
                    ok=False;error=None
                    if valid:
                        v=data[side];patches=v['query_patches']
                        centers=[[math.fsum(v['coordinates'][a][j] for a in p)/len(p) for j in range(3)] for p in patches]
                        expected=dict(state=side,distance=math.dist(*centers),witness=patches)
                        got=call.get('result',{})
                        ok=got.get('state')==side and got.get('witness')==patches and isinstance(got.get('distance'),(int,float)) and abs(got['distance']-expected['distance'])<1e-9
                        if ok:good.add(side)
                        else:error='returned value or witness disagrees with visible coordinates'
                        counts['execution_checked']+=1;counts['execution_errors']+=not ok
                    else:wrong_selection=True;counts['invalid_selections']+=1
                    calls.append(dict(dataset=ds,model=model,request_id=r['request']['request_id'],action=action,valid_selection=valid,execution_correct=ok,error=error))
                complete=r['score'].get('complete_correct',r['score'].get('complete_answer_correct'))
                counts['complete']+=complete
                counts['called_questions']+=bool(trace)
                counts['no_call']+=not trace
                counts['complete_without_call']+=complete and not trace
                counts['partial_or_invalid_selection']+=bool(trace) and (good!={'A','B'} or wrong_selection)
                counts['both_states_returned']+=good=={'A','B'}
                counts['both_states_then_complete']+=good=={'A','B'} and complete
                counts['both_states_then_failed']+=good=={'A','B'} and not complete
                if good=={'A','B'} and not complete:
                    for field in ('schema_valid','change_correct','distances_correct','delta_correct','witness_correct','witnesses_correct'):
                        if field in r['score'] and not r['score'][field]:final_errors[field]+=1
            fixed=[r for r in all_scores[ds] if r['model']==model and r['request']['condition']=='fixed_tools' and r['request']['question_id'] in {x['request']['question_id'] for x in part}]
            counts['fixed_complete']=sum(r['score']['complete_correct'] for r in fixed);counts['fixed_n']=len(fixed)
            summary.append(dict(dataset=ds,model=model,counts=dict(counts),final_error_fields_overlap=dict(final_errors)))
    # The earlier contact runner records its trace inside usage, rather than at top level.
    prompts={q['request_id']:q for q in rows(base/'questions/contact.jsonl')}
    contact=[]
    for model in ('27B fixed tools','27B autonomous tools'):
        part=[r for r in all_scores['contact_tools'] if r['model']==model];count=Counter(states=len(part));qq=defaultdict(list)
        for r in part:
            t=r['request'];v=json.loads(prompts[t['request_id']]['prompt'].split('\nInput:\n',1)[1]);atoms=v['query_atoms']
            d=math.dist(*(v['coordinates'][a] for a in atoms));trace=r['response']['usage']['tool_trace']
            good=False
            for c in trace:
                valid=c.get('tool')=='measure_distance' and sorted(c.get('arguments',{}).get('atom_pair',[]))==sorted(atoms)
                ret=c.get('result',{});ok=valid and sorted(ret.get('atom_pair',[]))==sorted(atoms) and abs(ret.get('distance_angstrom',float('inf'))-d)<1e-9
                count['calls']+=1;count['invalid_selections']+=not valid;count['execution_checked']+=valid;count['execution_errors']+=valid and not ok
                good|=ok
                calls.append(dict(dataset='contact_tools',model=model,request_id=t['request_id'],action={k:c[k] for k in ('tool','arguments')},valid_selection=valid,execution_correct=ok))
            count['states_called']+=bool(trace);count['states_without_call']+=not trace
            count['returned_then_label_correct']+=good and r['score']['correct']
            count['returned_then_evidence_correct']+=good and r['score']['evidence_correct']
            qq[t['question_id']].append(dict(called=good,label=r['score']['correct'],evidence=r['score']['evidence_correct']))
        routes=[]
        for n in (0,1,2):
            vs=[v for v in qq.values() if sum(x['called'] for x in v)==n]
            routes.append(dict(states_called=n,questions=len(vs),pair_correct=sum(all(x['label'] for x in v) for v in vs),evidence_pair_correct=sum(all(x['evidence'] for x in v) for v in vs)))
        contact.append(dict(model=model,counts=dict(count),question_routes=routes))
    save(out/'tool_error_audit.json',dict(tables=summary,contact=contact,calls=calls,execution_tolerance_A=1e-9))
    return dict(calls=len(calls),execution_errors=sum(r['counts'].get('execution_errors',0) for r in summary+contact))

def screening_and_inputs(all_scores,base,out):
    source=base/'data_manifest/selection/distance_family_expansion_20261129'
    audit=rows(source/'source_quality_audit.jsonl');assert len(audit)==86
    primary={r['question_id'] for r in audit if r['cohort']=='family_isolated' and r['quality_qualified']}
    assert len(primary)==59
    counts=Counter((r['cohort'],r['quality_qualified']) for r in audit)
    selected=[]
    for r in all_scores['distance']:
        t=r['request'];a=next(a for a in audit if a['question_id']==t['question_id'])
        assert t['quality_qualified']==a['quality_qualified'] and t['cohort']==a['cohort']
        if t['condition']=='paired':selected.append(r)
    assert all(len([r for r in selected if r['model']==m and r['request']['question_id'] in primary])==59 for m in {r['model'] for r in selected})
    manifest=load(base/'data_manifest/family_extension_20261209.json')
    with zipfile.ZipFile(base/manifest['archive']['path']) as z:
        raw=z.read(manifest['joint_graph']['member']);assert sha(raw)==manifest['joint_graph']['sha256'];graph=json.loads(raw)['members']
    if (base/'data_manifest/completion_sources_20261210.json').exists():
        manifest=load(base/'data_manifest/completion_sources_20261210.json')
        with zipfile.ZipFile(base/manifest['archive_path']) as z:
            raw=z.read(manifest['joint_graph']['member']);assert sha(raw)==manifest['joint_graph']['sha256'];graph=json.loads(raw)['members']
    # The 71 nominated isolated records include full sequences. Retests retain their frozen cohort.
    sourceq=load(base/'labels_private/evidence/distance_family_expansion_20261129/questions_private.json')
    current=[]
    for q in sourceq:
        sid=sha(q['sequence'].encode());v=graph[sid]
        current.append(dict(question_id=q['question_id'],sequence_sha256=sid,original_group=q['group'],group=v['group'],roles=v['roles'],
            E6_clear=not any(role.startswith('E6_') for role in v['roles']),original_primary=q['question_id'] in primary))
    assert len(current)==71
    clear={q['question_id'] for q in current if q['E6_clear'] and q['original_primary']}
    sensitivity=[]
    cg={q['question_id']:q['group'] for q in current}
    for model in sorted({r['model'] for r in all_scores['distance']}):
        for c in ('paired','facts','fixed_tools','agent'):
            part=[dict(group=cg[r['request']['question_id']],correct=r['score']['complete_correct']) for r in all_scores['distance'] if r['model']==model and r['request']['condition']==c and r['request']['question_id'] in clear]
            sensitivity.append(dict(model=model,condition=c,metric=grouped(part,'correct')))
    # Input hashes are an inventory of recorded evidence, not a substitute for saved tensors.
    inputs=[];collisions=[];cache_prompts=defaultdict(set);cache_occurrences=Counter()
    for ds,rr in all_scores.items():
        p=base/f'questions/{ds}.jsonl';qs={q['request_id']:q for q in rows(p)} if p.exists() else {}
        seen=set();hashed=0;matched=0;expected=0;metadata=0;hash_to_prompts=defaultdict(set);cache_keys=0
        for r in rr:
            t=r['request'];a=r['response'];rid=t['request_id'];key=(r['model'],rid)
            assert key not in seen,(ds,key);seen.add(key)
            if t.get('prompt_sha256') and a.get('prompt_sha256'):
                assert a['prompt_sha256']==t['prompt_sha256'],(ds,rid)
                metadata+=1
            if rid in qs:
                q=qs[rid];assert sha(q['prompt'].encode())==q['prompt_sha256']==a['prompt_sha256'];matched+=1
                if q.get('expected_input_ids_sha256'):
                    assert a.get('input_ids_sha256')==q['expected_input_ids_sha256'];expected+=1
            token_hash=a.get('input_ids_sha256') or a.get('inputs',{}).get('input_ids_sha256')
            if token_hash:
                hashed+=1
                # Agent records can refer to the final multi-turn input, so inspect separately.
                namespace=(r['model'],t['condition'],token_hash)
                hash_to_prompts[namespace].add(a['prompt_sha256'])
            cache_keys+=bool(a.get('cache_identity_sha256'))
            if a.get('cache_identity_sha256'):
                cache_key=(r['model'],a['cache_identity_sha256'])
                cache_prompts[cache_key].add(a['prompt_sha256']);cache_occurrences[cache_key]+=1
        for (model,c,digest),prompts in hash_to_prompts.items():
            if len(prompts)>1:collisions.append(dict(dataset=ds,model=model,condition=c,input_ids_sha256=digest,prompt_hashes=sorted(prompts)))
        nested=[v for r in rr for v in (r['response'].get('usage') or {}).get('token_trace',[])]
        assert all(v.get('input_ids_sha256') and v.get('truncation') is False for v in nested)
        inputs.append(dict(dataset=ds,responses=len(rr),unique_model_request_keys=len(seen),prompt_metadata_verified=metadata,
            visible_prompts_verified=matched,recorded_input_token_hashes=hashed,expected_token_hash_matches=expected,
            recorded_pixel_tensor_hashes=sum(bool(r['response'].get('inputs',{}).get('pixel_values_sha256')) for r in rr),
            nested_token_trace_rounds=len(nested),cache_identity_records=cache_keys))
    split=load(base/'splits/contact_members.json')
    overlaps={k:sorted(set(split['main_heldout'][k])&set(split['main_development'][k])) for k in split['main_heldout']}
    assert not any(overlaps.values())
    e6split=rows(base/'splits/e6_train_dev_test.jsonl')
    e6sets={k:{r['pair_id'] for r in e6split if r['split']==k} for k in ('train','validation','frozen_test')}
    assert all(not e6sets[a]&e6sets[b] for a,b in (('train','validation'),('train','frozen_test'),('validation','frozen_test')))
    cache_conflicts=[dict(model=model,cache_identity_sha256=key,prompt_hashes=sorted(prompts)) for (model,key),prompts in cache_prompts.items() if len(prompts)>1]
    assert not cache_conflicts,'A model/cache identity was reused for different prompts'
    result=dict(cache_identity_audit=dict(records=sum(cache_occurrences.values()),unique_model_cache_keys=len(cache_prompts),
        reused_records=sum(n-1 for n in cache_occurrences.values()),multiple_prompt_keys=cache_conflicts),
        e6_split=dict(questions=dict(Counter(r['split'] for r in e6split)),pairs={k:len(v) for k,v in e6sets.items()},pair_overlap=0),screening=dict(total=86,cohort_quality_counts=[dict(cohort=c,qualified=q,n=n) for (c,q),n in sorted(counts.items())],
        primary=59,primary_frozen_groups=len({r['group'] for r in audit if r['question_id'] in primary}),
        rejection_reasons=dict(Counter(v for r in audit for v in r['reasons']))),
        current_joint_graph=dict(sha256=manifest['joint_graph']['sha256'],isolated_nominees=71,
            clear_nominees=sum(q['E6_clear'] for q in current),clear_primary=len(clear),
            clear_primary_groups=len({q['group'] for q in current if q['question_id'] in clear}),
            records=current,sensitivity=sensitivity),contact_split_overlap=overlaps,input_inventory=inputs,
        token_hash_multiple_prompts=collisions,
        tensor_replay_limit='Recorded token hashes can be checked for consistency. Tensors were not saved for every historical run; missing hashes remain unverified.',
        historical_retest_scope='The 15 retest questions remain a separate frozen cohort; this graph sensitivity audit covers all 71 newly nominated sequences.')
    save(out/'screening_input_audit.json',result)
    return dict(primary=59,current_clear_primary=len(clear),token_hash_multiple_prompts=len(collisions),prompt_metadata_verified=sum(r['prompt_metadata_verified'] for r in inputs))

def source_intake(base,out):
    m=load(base/'data_manifest/pocket_ca2_intake_20261210.json')
    raw=(base/m['archive']).read_bytes();assert sha(raw)==m['sha256']
    with zipfile.ZipFile(base/m['archive']) as z:
        index=json.loads(z.read('ARCHIVE_MANIFEST.json'))
        for path,v in index.items():
            b=z.read(path);assert len(b)==v['bytes'] and sha(b)==v['sha256']
        prefix='experiments/independent_pocket_ca2_20261210/'
        scope=json.loads(z.read(prefix+'source_scope.json'))
        constructs=json.loads(z.read(prefix+'constructs.json'));roster=json.loads(z.read(prefix+'coordinate_roster.json'))
        audit=json.loads(z.read(prefix+'joint_family_audit_v2.json'))
        exclusion=json.loads(z.read('experiments/strict_food_thermophile_sites_20261124/exclusion_registry.json'))
        assert scope['date']=='2026-12-10' and len(constructs)==8 and len(roster)==31
        complete=[c for c in audit['chains'].values() if c['resolved']]
        assert len(complete)==17 and len(audit['chains'])==32
        assert all('CATH:3.10.200.10' in c['features'] and not c['confirmation_eligible'] for c in complete)
        assert '3.10.200.10' in exclusion['CATH'] and audit['eligible_chains']==audit['eligible_groups']==0
    result=dict(archive_members_verified=len(index),constructs=8,selected_entries=31,chains=32,complete_annotations=17,
        independent_families=0,exclusion='CATH:3.10.200.10 in frozen historical pocket exclusion registry')
    save(out/'pocket_intake_verification.json',result)
    return result

def compute(all_scores,base,output):
    result=dict(e3=e3(all_scores,base,output),single_dual=protocol_comparison(all_scores,output),
        tools=tools_audit(all_scores,base,output),data=screening_and_inputs(all_scores,base,output),pocket_intake=source_intake(base,output))
    save(output/'evidence_audit_verification.json',result)
    return result
