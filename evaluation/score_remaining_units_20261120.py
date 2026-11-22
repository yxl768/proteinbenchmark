"""Grade only recovered model generations, matching every row to its frozen study."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile
from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation.fixed_roi_tool_20261120 import frozen_criterion
from evaluation.score_e6_20261113 import score_row
from evaluation.score_remaining_qa_20261113 import score_row as score_native_free

ROI='roi_agent_20261120';NATIVE='native_contact_readout_20261120';E6='e6_development100_20261120'
STABLE='native_stable_qa_20261120'
OUT=ROOT/'review/remaining_units_20261120'


def indexed(path,key='request_id'):
    rows=read_jsonl(path)
    result={r[key]:r for r in rows};assert len(rows)==len(result)
    return result


def counts(rows,cols,measures):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[c] for c in cols)].append(r)
    return [dict(zip(cols,key),n=len(rs),**{k:sum(bool(r[k]) for r in rs) for k in measures}) for key,rs in sorted(groups.items())]


def lse(values):
    peak=max(values)
    return peak+math.log(sum(math.exp(v-peak) for v in values))


def score(path,expected):
    assert sha256(path)==expected
    with ZipFile(path) as z:
        names=set(z.namelist())
        assert len(names)==len(z.namelist()) and z.testzip() is None
        def read(n):return json.loads(z.read(n))
        def maybe(n):return read(n) if n in names else None
        status=read('status.json');fields={}
        rows={s:[] for s in (ROI,NATIVE,E6)}
        tok_q=Tokenizer.from_file(str(ROOT/'resources/qwen35_27b_20261027/tokenizer.json'))
        tok_n=Tokenizer.from_file(str(ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json'))
        source=ROOT/'experiments/fixed_roi_blind_qa_20261119'
        req_roi=indexed(source/'requests.jsonl');gold_roi=indexed(source/'targets_private.jsonl')
        native_exp=ROOT/'experiments'/NATIVE;req_n=indexed(native_exp/'requests.jsonl');gold_n=indexed(native_exp/'targets_private.jsonl')
        original=ROOT/'experiments/e6_adapter_20261111'
        req_e=indexed(original/'evaluation_requests.jsonl');gold_e=indexed(original/'evaluation_targets_private.jsonl','question_id')
        tool=load(ROOT/'review/roi_agent_20261120/tool_validation.json')
        obs={r['request_id']:r['states'] for r in tool['checks']}
        grade,ast_sha=frozen_criterion(load(ROOT/'experiments/fixed_roi_tool_20261120/protocol.json'))
        assert ast_sha==tool['grading_ast_sha256']
        sched=load(ROOT/'experiments'/E6/'schedules.json');training=[];initials=defaultdict(set)
        for s in rows:
            exp=ROOT/'experiments'/s
            for f in ('packet.lock.json','units.json','plan.json'):assert read(s+'/'+f)==load(exp/f)
            plan=read(s+'/plan.json');lock=read(s+'/packet.lock.json')['files']
            request_file={ROI:source/'requests.jsonl',NATIVE:native_exp/'requests.jsonl',E6:original/'evaluation_requests.jsonl'}[s]
            assert sha256(request_file)==lock['evaluation_requests.jsonl' if s==E6 else 'requests.jsonl']
            if s==ROI:
                assert sha256(source/'targets_private.jsonl')==plan['private_gold_sha256']
                assert sha256(ROOT/'resources/qwen35_27b_20261027/tokenizer.json')==load(source/'scoring_plan.json')['tokenizer_sha256']
            if s==NATIVE:
                assert sha256(native_exp/'targets_private.jsonl')==plan['private_labels_sha256']
                assert sha256(ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json')==plan['tokenizer_sha256']
            sent=maybe(s+'/submitted.json') or {};units=read(s+'/units.json')
            for u in units:
                name=u['unit'];entry=sent.get(u['name'])
                if not entry:continue
                j=entry['job'];assert entry['unit']==name and j.isdigit()
                prefix=s+'/results/'+name+'/' if s!=E6 else s+'/units/'+name+'/results/'+u['arm']+'/'
                rt=maybe(prefix+'runtime.json')
                if not rt:continue
                assert rt['job']==j and rt['dtype']=='float32' and rt['device']=='cpu'
                if s in (ROI,NATIVE):assert rt['runner_sha256']==lock['worker.py']
                else:assert rt['runner_sha256']==lock['runner.py'] and rt['trainable_parameters']==630784
                if s==ROI:
                    val=maybe(prefix+'prefill_validation.json')
                    if val:assert val['passed'] and len(val['checks'])==2
                if s==NATIVE:
                    option_ids=rt['candidate_token_ids']
                    assert all(option_ids[c]==[tok_n.encode(t,add_special_tokens=False).ids[0] for t in (c,' '+c)] for c in 'ABCDE')
                    assert len(rt['complete_native_states'])==2 and all(v['no_missing_backbone'] for v in rt['complete_native_states'].values())
                for n in sorted(x for x in names if x.startswith(prefix) and '/responses/' in x):
                    row=read(n);rid=row['request_id']
                    assert n.endswith('/'+rid+'.json') and row['job']==j
                    q={ROI:req_roi,NATIVE:req_n,E6:req_e}[s][rid]
                    assert hashlib.sha256(q['prompt'].encode()).hexdigest()==q['prompt_sha256']==row['prompt_sha256']
                    ident={k:q[k] for k in ('request_id','question_id','group','pair_id','condition')}
                    if s==ROI:
                        assert val and q['shard']==u['shard'] and row['runner_sha256']==lock['worker.py']
                        trace=row['trace'];gens=row['generations']
                        assert 1<=len(gens)<=4 and len(trace)==len(gens)-1
                        for i,g in enumerate(gens):
                            assert g['turn']==i+1 and 0<g['input_tokens']<=plan['max_input_tokens'] and 0<len(g['output_ids'])<=256
                            assert tok_q.decode(g['output_ids'],skip_special_tokens=True)==g['raw_response']
                            if i<len(trace):
                                a=trace[i];act=json.loads(g['raw_response'])
                                assert a['turn']==i+1 and a['action']==act and act==dict(tool='measure_state',state=act['state'])
                                assert a['observation']==obs[rid][act['state']]
                        assert gens[-1]['raw_response']==row['raw_response']
                        data=grade(row['raw_response'],gold_roi[rid]['expected'])
                        data.update(tool_actions=len(trace),generations=len(gens),stop=row['stop_reason'],tool_states=[a['action']['state'] for a in trace])
                    elif s==NATIVE:
                        assert q['unit']==name and row['runner_sha256']==lock['worker.py']
                        assert row['native_structure_blocks']==len(q['pdb_files']) and 0<row['input_tokens']<4096
                        token,=row['output_ids'];raw=tok_n.decode([token],skip_special_tokens=False)
                        assert row['raw_response']==raw and all(len(sc)==2 and all(math.isfinite(v) for v in sc) for sc in row['option_scores'].values())
                        scores={k:lse(v) for k,v in row['option_scores'].items()}
                        assert set(scores)==set('ABCDE') and max(max(v) for v in row['option_scores'].values())<=row['greedy_score']+1e-5
                        free=next((k for k,ids in option_ids.items() if token in ids),None)
                        category=q['options'].get(free);top=q['options'][max(scores,key=scores.get)];truth=gold_n[rid]['expected']
                        mass=math.exp(lse(list(scores.values()))-row['vocabulary_logsumexp']);assert 0<=mass<=1.0001
                        data=dict(permutation=q['permutation'],raw_greedy=raw,valid=free is not None,greedy_category=category,greedy_correct=category==truth,
                            restricted_category=top,restricted_correct=top==truth,option_mass=mass,expected=truth)
                    else:
                        assert row['arm']==u['arm'] and n.startswith(prefix+row['checkpoint']+'/responses/')
                        assert row['checkpoint'] in ({'base','seed_7'} if name=='a0s7' else {'seed_'+str(u['seed'])})
                        assert tok_q.decode(row['output_ids'],skip_special_tokens=True)==row['raw_response']
                        assert row['output_tokens']==len(row['output_ids'])<=128
                        data=score_row(q,gold_e[q['question_id']],row)
                        data.update(run='base' if row['checkpoint']=='base' else u['arm']+'/'+row['checkpoint'])
                    rows[s].append(dict(ident,**{'job':j,'unit':name})|data)
                if s==E6:
                    sd=prefix+'seed_'+str(u['seed'])+'/'
                    tr=maybe(sd+'training.json');done=maybe(sd+'trained.json')
                    if tr:
                        assert tr['seed']==u['seed'] and tr['arm']==u['arm']
                        assert tr['protocol_sha256']==read(s+'/units/'+name+'/packet.lock.json')['files']['protocol.json']
                        initials[u['seed']].add(tr['initial_adapter_sha256'])
                        for i,step in enumerate(tr['updates']):
                            assert i+1==step['update'] and set(sched[str(u['seed'])][i])=={e['question_id'] for e in step['examples']}
                            assert math.isfinite(step['gradient_norm']) and step['gradient_norm']>0
                    if done:
                        assert len(tr['updates'])==done['updates']==64 and done['independent_training_questions']==128
                        assert done['final_adapter_sha256']!=done['initial_adapter_sha256'] and hashlib.sha256(z.read(sd+'adapter.pt')).hexdigest()==done['checkpoint_sha256']
                    finish=maybe(s+'/units/'+name+'/verified_completion.json')
                    if finish:
                        assert finish['job']==j and finish['trained']==done and finish['completion']['evaluation_requests']==224
                    training.append(dict(unit=name,job=j,updates=len(tr['updates']) if tr else 0,adapter_verified=bool(done),complete=bool(finish)))
        for s,rs in rows.items():
            ids={(r.get('run'),r['request_id']) for r in rs}
            assert len(ids)==len(rs)
        assert all(len(v)==1 for v in initials.values())
        nrs=rows[NATIVE];paired=defaultdict(list)
        for r in nrs:paired[r['question_id'],r['condition']].append(r)
        pairs=[dict(question_id=k[0],condition=k[1],group=v[0]['group'],greedy_both=all(r['greedy_correct'] for r in v),
            restricted_both=all(r['restricted_correct'] for r in v),restricted_agrees=len({r['restricted_category'] for r in v})==1) for k,v in paired.items() if len(v)==2]
        fields[ROI]=dict(actual=len(rows[ROI]),expected=36,completed=len(rows[ROI])==36,by_condition=counts(rows[ROI],['condition'],['json_valid','schema_valid','complete_correct']),
            executed_tool_actions=sum(r['tool_actions'] for r in rows[ROI]),actual_generations=sum(r['generations'] for r in rows[ROI]),criterion_ast_sha256=ast_sha)
        fields[NATIVE]=dict(actual=len(nrs),expected=208,completed=len(nrs)==208,
            by_condition=counts(nrs,['condition'],['valid','greedy_correct','restricted_correct']),by_family_condition=counts(nrs,['group','condition'],['valid','greedy_correct','restricted_correct']),
            by_question_both_permutations=counts(pairs,['condition'],['greedy_both','restricted_both','restricted_agrees']),
            option_mass_means={c:sum(r['option_mass'] for r in nrs if r['condition']==c)/sum(r['condition']==c for r in nrs) for c in {r['condition'] for r in nrs}})
        fields[E6]=dict(actual=len(rows[E6]),expected=2912,completed=len(rows[E6])==2912 and sum(x['complete'] for x in training)==12,
            verified_updates=sum(x['updates'] for x in training),units=training,by_run_condition=counts(rows[E6],['run','condition'],['json_valid','schema_valid','complete_answer_correct','labels_correct','distances_correct','witnesses_correct']))
        for study,jobname in ((STABLE,'pb_stable20_yeast'),('native_distinct_stable_qa_20261120','pb_stable20_data')):
            if study not in status['by_study']:continue
            from transformers import PreTrainedTokenizerBase
            exp=ROOT/'experiments'/study
            plan=load(exp/'protocol.json');assert read(study+'/plan.json')==plan
            lock=load(exp/'packet.lock.json')['files'];assert read(study+'/packet.lock.json')['files']==lock
            assert sha256(exp/'requests.jsonl')==plan['request_sha256'] and sha256(exp/'targets_private.jsonl')==plan['private_target_sha256']
            assert sha256(ROOT/'evaluation/score_remaining_qa_20261113.py')==plan['reference_scorer_sha256']
            reqs=indexed(exp/'requests.jsonl');gold=indexed(exp/'targets_private.jsonl')
            pre=study+'/results/0/';stable=[]
            for n in sorted(x for x in names if x.startswith(pre+'responses/')):
                rt=read(pre+'runtime.json');audit=read(pre+'input_audit.json')
                assert rt['dtype']=='float32' and rt['device']=='cpu' and rt['runner_sha256']==lock['engine.py'] and audit['passed']
                assert audit['pairs'][0]['all_backbone_rows_present'] and audit['pairs'][0]['residues']==plan['full_backbone_residues_each_state']
                r=read(n);q=reqs[r['request_id']]
                assert read(study+'/submitted.json')[jobname]['job']==rt['job']==r['job']
                assert audit['pairs'][0]['chains']==q['chain_count'] and audit['pairs'][0]['truncated_residues']==0
                assert r['runner_sha256']==lock['engine.py'] and all(r[k]==v for k,v in q.items() if k not in ('prompt','sequences'))
                assert r['native_structure_blocks']==len(q['pdb_files']) and len(r['output_ids'])==r['output_tokens']<=256
                raw=PreTrainedTokenizerBase.clean_up_tokenization(tok_n.decode(r['output_ids'],skip_special_tokens=True))
                assert raw==r['raw_response']
                stable.append(score_native_free(q,gold[q['request_id']],r)|dict(job=rt['job'],output_tokens=r['output_tokens']))
            assert len(stable)==len({r['request_id'] for r in stable})
            fields[study]=dict(actual=len(stable),expected=66,completed=len(stable)==66,original_case=plan['original_case'],
                by_condition=counts(stable,['condition'],['json_valid','schema_valid','complete_answer_correct']))
            rows[study]=stable
        dest=OUT/'scored'/path.stem
        for s,rs in rows.items():write_jsonl(dest/(s+'.jsonl'),rs)
        summary=dict(archive=path.relative_to(ROOT).as_posix(),sha256=expected,bytes=path.stat().st_size,slurm=status,studies=fields)
        dump(dest/'summary.json',summary)
        print(json.dumps({k:{key:f[key] for key in ['actual','expected','completed']} for k,f in fields.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('sha256');a=p.parse_args();score(a.archive.resolve(),a.sha256)
