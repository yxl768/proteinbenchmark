"""Verify the remote four-chain request, output, model, accounting and geometry identities."""
import argparse
from collections import defaultdict
from hashlib import sha256 as bytes_digest
import json
from math import exp,isfinite
from pathlib import Path
import re
import shutil
from zipfile import ZipFile

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerBase
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation.native_glycine_provenance_20261122 import EXP,OUT
from evaluation.native_idh_choice_20261122 import logsum
from evaluation.score_remaining_qa_20261113 import score_row


def verify(name,size,digest):
    assert re.fullmatch(r'native_glycine_results_[0-9_]+\.zip',name) and re.fullmatch(r'[0-9a-f]{64}',digest)
    path=OUT/'received'/name;path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        src=next(p for p in (Path.home()/'Downloads').iterdir() if p.is_file() and p.stat().st_size==size and sha256(p)==digest)
        shutil.copyfile(src,path)
    assert path.stat().st_size==size and sha256(path)==digest
    plan=load(EXP/'protocol.json');lock=load(EXP/'packet.lock.json')
    for key,file in [('requests',EXP/'requests.jsonl'),('gold',EXP/'targets_private.jsonl'),('geometry',OUT/'geometry_validation.json'),
        ('coordinate_support',OUT/'coordinate_support.json'),('provenance',OUT/'provenance.json'),('scorer',ROOT/'evaluation/score_remaining_qa_20261113.py')]:
        assert sha256(file)==plan[key],file
    req={r['request_id']:r for r in read_jsonl(EXP/'requests.jsonl')}
    gold={r['request_id']:r for r in read_jsonl(EXP/'targets_private.jsonl')};assert req.keys()==gold.keys()
    manifest=load(ROOT/'experiments/evolllama_native_20261115/model_manifest.json')
    tokpath=ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json'
    assert sha256(tokpath)==next(f['sha256'] for f in manifest['files'] if f['path']=='llm/tokenizer.json')
    tok=Tokenizer.from_file(str(tokpath))
    letters={k:[tok.encode(v,add_special_tokens=False).ids[0] for v in (k,' '+k)] for k in 'ABCDE'}
    free=[];choices=[];jobs={};seen=set();proofs=[];usage={}
    with ZipFile(path) as z:
        members=z.namelist();assert len(members)==len(set(members)) and z.testzip() is None
        read=lambda n:json.loads(z.read(n))
        assert read('protocol.json')==plan and read('packet.lock.json')==lock
        sacct=read('results/accounting/sacct-final.json')
        for k,n in plan['per_shard'].items():
            job=read('submitted.json')['pb_gly22_'+k]['job'];jobs[k]=job
            prefix='results/'+k+'/'
            rt=read(prefix+'runtime.json');proof=read(prefix+'input_audit.json');done=read(prefix+'completion.json')
            assert rt['job']==done['job']==job and rt['shard']==done['shard']==k
            assert rt['runner']==lock['files']['worker.py'] and rt['parser']==lock['files']['input_parser.py'] and rt['audit']==bytes_digest(z.read(prefix+'input_audit.json')).hexdigest()
            assert rt['protocol']==sha256(EXP/'protocol.json') and rt['model']==plan['model'] and rt['option_tokens']==letters
            assert rt['dtype']=='float32' and not rt['do_sample'] and proof['passed'] and proof['untruncated_ESM2'] and proof['masked_structure_zero']
            assert proof['positions']==plan['positions']==1824 and proof['common']==plan['common'] and proof['full_chains']==4
            assert proof['native_A']!=proof['native_B'] and set(proof['errors'])=={'swapped','renumber','anonymous'} and max(proof['errors'].values())<=.002
            assert len(proof['states'])==6 and all(r['different_partner_edges']>0 and r['mask']==plan['mask_bits_sha256'] for r in proof['states'].values())
            proofs.append(proof)
            jr,=[s.rstrip('|').split('|') for s in sacct['rows'] if s.split('|')[0].strip()==job]
            assert jr[1]=='COMPLETED' and jr[5]=='0:0' and int(jr[3])==24 and jr[4]=='freecpuQ'
            usage[job]=dict(seconds=int(jr[2]),cores=int(jr[3]),state=jr[1],exit=jr[5])
            resp=[m for m in members if m.startswith(prefix+'responses/') and m.endswith('.json')]
            assert len(resp)==done['requests']==done['responses']==n
            for member in sorted(resp):
                v=read(member);ident=v['request_id'];r=req[ident];g=gold[ident]
                assert ident not in seen and member==prefix+'responses/'+ident+'.json';seen.add(ident)
                assert r['shard']==int(k) and v['job']==job and r['mode']==v['mode'] and r['condition']==v['condition']
                assert v['runner']==rt['runner'] and v['parser']==rt['parser']
                assert v['prompt_sha256']==r['prompt_sha256']==bytes_digest(r['prompt'].encode()).hexdigest()
                assert v['native_blocks']==len(r['pdb_files']) and re.fullmatch(r'[0-9a-f]{64}',v['embeddings_sha256'])
                assert .0<v['output_tokens']==len(v['output_ids'])<=r['max_new_tokens'] and v['input_tokens']+r['max_new_tokens']<=4096 and v['seconds']>0
                meta=dict(row_sha256=bytes_digest(z.read(member)).hexdigest(),job=job,seconds=v['seconds'],input_tokens=v['input_tokens'],output_tokens=v['output_tokens'],native_blocks=v['native_blocks'])
                if r['mode']=='json':
                    assert v['raw_response']==PreTrainedTokenizerBase.clean_up_tokenization(tok.decode(v['output_ids'],skip_special_tokens=True))
                    sc=score_row(r,g,v);sc['at_token_limit']=v['output_tokens']==r['max_new_tokens'];free.append(dict(sc,**meta))
                    continue
                assert v['raw_response']==tok.decode(v['output_ids'],skip_special_tokens=False) and v['output_tokens']==1
                opt=v['option_scores'];assert set(opt)==set('ABCDE') and all(len(h)==2 and all(map(isfinite,h)) for h in opt.values())
                literal=v['raw_response'];kopt=literal.strip() if literal in [t for ch in 'ABCDE' for t in (ch,' '+ch)] else None
                logs={kk:logsum(vv) for kk,vv in opt.items()};restricted=r['options'][max(logs,key=logs.get)]
                mass=exp(logsum(list(logs.values()))-v['vocabulary_logsumexp']);assert 0<=mass<=1.0001
                choices.append(dict(request_id=ident,question_id=r['question_id'],condition=r['condition'],permutation=r['permutation'],expected=g['expected'],
                    raw=literal,greedy_valid=kopt is not None,greedy_correct=r['options'].get(kopt)==g['expected'],restricted_category=restricted,
                    restricted_correct=restricted==g['expected'],option_mass=mass,**meta))
    assert set(req)==seen and len(free)==plan['json']==54 and len(choices)==plan['choice']==72
    fields=('json_valid','schema_valid','labels_correct','change_correct','distances_correct','witnesses_correct','complete_answer_correct')
    fs={};cs={};match=defaultdict(dict)
    for cond in plan['free_conditions']:
        rs=[r for r in free if r['condition']==cond];assert len({r['question_id'] for r in rs})==len(rs)==9
        fs[cond]=dict(n=len(rs),**{f:sum(r[f] is True for r in rs) for f in fields})
    for r in choices:match[r['question_id'],r['permutation']][r['condition']]=r
    assert len(match)==18 and all(len(v)==4 and all(req[x['request_id']]['options']==req[v['native_AB']['request_id']]['options'] for x in v.values()) for v in match.values())
    for cond in plan['choice_conditions']:
        rs=[r for r in choices if r['condition']==cond];pairs=defaultdict(list)
        for r in rs:pairs[r['question_id']].append(r)
        assert len(pairs)==9 and all({v['permutation'] for v in g}=={0,1} for g in pairs.values())
        cs[cond]=dict(n=len(rs),greedy=sum(r['greedy_correct'] for r in rs),restricted=sum(r['restricted_correct'] for r in rs),
            both_greedy=sum(all(r['greedy_correct'] for r in g) for g in pairs.values()),both_restricted=sum(all(r['restricted_correct'] for r in g) for g in pairs.values()),
            mean_option_mass=sum(r['option_mass'] for r in rs)/len(rs))
    for file,values in [('free_scores.jsonl',free),('choice_scores.jsonl',choices)]:write_jsonl(OUT/file,values)
    result=dict(complete=True,requests=len(seen),questions=9,systems=1,full_positions=plan['positions'],observed_positions=plan['common'],four_chains=True,
        free=len(free),choices=len(choices),json_by_condition=fs,choice_by_condition=cs,jobs=jobs,slurm=usage,
        max_invariance_error=max(max(p['errors'].values()) for p in proofs),min_cross_partner_edges=min(v['different_partner_edges'] for p in proofs for v in p['states'].values()),
        fixed_order_native_swap_sequence_same=sum(len({d[c]['restricted_category'] for c in ('native_AB','swapped','sequence')})==1 for d in match.values()),
        allocated_cpu_core_hours=sum(v['seconds']*v['cores'] for v in usage.values())/3600,source_archive=path.relative_to(ROOT).as_posix(),archive_sha256=digest,
        scores={f:sha256(OUT/f) for f in ('free_scores.jsonl','choice_scores.jsonl')},provenance=plan['provenance'])
    dump(OUT/'latest_verified.json',result);print('VERIFIED_GLYCINE',len(seen),fs['paired'],cs,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('size',type=int);p.add_argument('digest');a=p.parse_args();verify(a.name,a.size,a.digest)
