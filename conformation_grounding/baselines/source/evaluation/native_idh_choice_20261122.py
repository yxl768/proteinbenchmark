"""Apply the same five-category native readout to all nine independently measured IDH3 questions."""
import argparse
from collections import Counter,defaultdict
import hashlib
import inspect
import json
from math import exp,isfinite,log
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED,ZipFile

from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation import package_native_contact_readout_20261120 as original
from evaluation.native_family_packet_20261115 import freeze

NAME='native_idh_choice_20261122'
PARENT='native_idh_core_qa_20261121'
EXP,OUT=(ROOT/d/NAME for d in ('experiments','review'))


def build():
    parent=ROOT/'experiments'/PARENT
    freeze(EXP/'eligibility.json',dict(source=sha256(parent/'requests.jsonl'),source_targets=sha256(parent/'targets_private.jsonl'),
        code_sha256=sha256(__file__),original_protocol=sha256(original.EXP/'plan.json'),
        scope='All nine IDH3 observed-segment questions. Run the historical two-option-order, five-category protocol under all four information conditions. Freeze independently of the new models answers. Only the provided segments are visible. Report raw and option-restricted paired results separately from free JSON and from full-assembly inference.'))
    body=inspect.getsource(original.build)
    inner=body[body.index('    parsed={}'):body.index('    assert len(requests)==208')]
    inner+="    return requests,gold,checks,files\n"
    env=dict(original.__dict__,NAME=NAME,EXP=EXP,OUT=OUT,PARENTS=[PARENT],
        TEXT=original.TEXT.replace('the complete protein blocks','the supplied two-chain protein blocks'))
    exec(compile('def prepare():\n'+inner,'<historical five-option generator>','exec'),env)
    requests,gold,checks,files=env['prepare']()
    assert len(requests)==72==len({r['request_id'] for r in requests}) and len(checks)==9
    assert all(sum(r['condition']==c for r in requests)==18 for c in ('native_AB','swapped','sequence','text_facts'))
    freeze(EXP/'requests.jsonl',requests,True);freeze(EXP/'targets_private.jsonl',gold,True)
    freeze(OUT/'coordinate_validation.json',checks)
    plan=dict(questions=9,requests=72,conditions=['native_AB','swapped','sequence','text_facts'],permutations=2,parent=PARENT,
        requests_sha256=sha256(EXP/'requests.jsonl'),private_labels_sha256=sha256(EXP/'targets_private.jsonl'),
        coordinates_sha256=sha256(OUT/'coordinate_validation.json'),complete_assembly=False,native_rows_per_state=571,
        scope='Supplementary native inference for the same two resolved segments of both experimental IDH3 states. One independent system.',
        options=original.LABELS,contract='One official greedy output token; separately evaluate the summed first-token probabilities of two spellings per option.')
    freeze(EXP/'plan.json',plan)
    freeze(EXP/'units.json',[dict(unit='g0',group=requests[0]['group'],requests=72,name='pb_idhread22',runner='worker.py',
        python='native_evolllama_20261115/env/bin/python',cpus=24,memory='48G',wall='03:00:00')])
    files.update({n:EXP/n for n in ('plan.json','units.json','requests.jsonl')})
    files.update({'worker.py':ROOT/'cluster/native_contact_readout_20261120.py','shared_loader.py':ROOT/'cluster/evolllama_native_cpu_v2_20261115.py',
        'dispatch.py':ROOT/'cluster/followup_dispatch_20261120.py','model_manifest.json':ROOT/'experiments/evolllama_native_20261115/model_manifest.json'})
    freeze(EXP/'packet.lock.json',dict(files={n:sha256(p) for n,p in files.items()},no_private_targets=True))
    files['packet.lock.json']=EXP/'packet.lock.json'
    path=ROOT/'deliverables'/(NAME+'.zip')
    if not path.exists():
        with ZipFile(path,'x',ZIP_DEFLATED) as z:
            for n,p in sorted(files.items()):z.write(p,n)
    with ZipFile(path) as z:
        assert z.testzip() is None and set(z.namelist())==set(files) and all(hashlib.sha256(z.read(n)).hexdigest()==sha256(p) for n,p in files.items())
    info=dict(archive=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,sha256=sha256(path),questions=9,requests=72)
    freeze(OUT/'packet_receipt.json',info);print('CHOICE_PACKET',info,flush=True)


def logsum(values):
    peak=max(values)
    return peak+log(sum(exp(v-peak) for v in values))


def score(name,size,digest):
    assert name==Path(name).name and name.startswith('native_idh_choice_results_') and name.endswith('.zip')
    path=OUT/'received'/name
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.is_file():
        source=next(p for p in (Path.home()/'Downloads').iterdir() if p.is_file() and p.stat().st_size==size and sha256(p)==digest)
        shutil.copyfile(source,path)
    assert sha256(path)==digest and path.stat().st_size==size
    plan=load(EXP/'plan.json');lock=load(EXP/'packet.lock.json')
    assert plan['requests_sha256']==sha256(EXP/'requests.jsonl') and plan['private_labels_sha256']==sha256(EXP/'targets_private.jsonl')
    targets={r['request_id']:r['expected'] for r in read_jsonl(EXP/'targets_private.jsonl')}
    req={r['request_id']:r for r in read_jsonl(EXP/'requests.jsonl')}
    tok=Tokenizer.from_file(str(ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json'))
    tokens={k:[tok.encode(s,add_special_tokens=False).ids[0] for s in (k,' '+k)] for k in 'ABCDE'}
    seen=set();rows=[]
    with ZipFile(path) as z:
        names=z.namelist();assert len(set(names))==len(names) and z.testzip() is None
        get=lambda n:json.loads(z.read(n))
        assert get('plan.json')==plan and get('packet.lock.json')==lock
        job=get('submitted.json')['pb_idhread22']['job'];prefix='results/g0/'
        rt=get(prefix+'runtime.json');assert rt['job']==job and rt['dtype']=='float32' and rt['candidate_token_ids']==tokens
        assert rt['runner_sha256']==lock['files']['worker.py'] and rt['model_manifest_sha256']==lock['files']['model_manifest.json']
        assert len(rt['complete_native_states'])==2 and all(s['no_missing_backbone'] and s['residues']==571 and len(s['chains'])==2 for s in rt['complete_native_states'].values())
        for n in sorted(x for x in names if x.startswith(prefix+'responses/') and x.endswith('.json')):
            ans=get(n);rid=ans['request_id'];q=req[rid]
            assert rid not in seen and n==prefix+'responses/'+rid+'.json' and ans['job']==job and ans['runner_sha256']==rt['runner_sha256']
            seen.add(rid)
            assert q['prompt_sha256']==ans['prompt_sha256']==original.digest(q['prompt']) and ans['native_structure_blocks']==len(q['pdb_files'])
            assert len(ans['output_ids'])==1 and ans['raw_response']==tok.decode(ans['output_ids'],skip_special_tokens=False)
            opts=ans['option_scores'];assert set(opts)==set('ABCDE') and all(len(v)==2 and all(map(isfinite,v)) for v in opts.values())
            raw=ans['raw_response'];letter=raw.strip() if raw in [v for k in 'ABCDE' for v in (k,' '+k)] else None
            logs={k:logsum(v) for k,v in opts.items()}
            category=q['options'][max(logs,key=logs.get)];mass=exp(logsum(list(logs.values()))-ans['vocabulary_logsumexp'])
            assert 0<=mass<=1.0001
            rows.append(dict(request_id=rid,question_id=q['question_id'],condition=q['condition'],permutation=q['permutation'],raw=raw,
                greedy_correct=q['options'].get(letter)==targets[rid],greedy_valid=letter is not None,restricted_category=category,
                restricted_correct=category==targets[rid],expected=targets[rid],option_mass=mass,input_tokens=ans['input_tokens'],
                row_sha256=hashlib.sha256(z.read(n)).hexdigest()))
        done=get(prefix+'completion.json');assert done['job']==job and done['requests']==done['responses']==len(rows)==72 and set(req)==seen
    pairs=defaultdict(list)
    for r in rows:pairs[r['condition'],r['question_id']].append(r)
    assert len(pairs)==36 and all({r['permutation'] for r in rs}=={0,1} for rs in pairs.values())
    summary={}
    for c in plan['conditions']:
        vals=[r for r in rows if r['condition']==c]
        groups=[rs for (cond,k),rs in pairs.items() if cond==c]
        summary[c]=dict(n=len(vals),greedy=sum(r['greedy_correct'] for r in vals),restricted=sum(r['restricted_correct'] for r in vals),
            both_orders_greedy=sum(all(r['greedy_correct'] for r in rs) for rs in groups),
            both_orders_restricted=sum(all(r['restricted_correct'] for r in rs) for rs in groups),questions=len(groups),
            mean_option_mass=sum(r['option_mass'] for r in vals)/len(vals))
    write_jsonl(OUT/'scores.jsonl',rows)
    result=dict(job=job,complete=True,responses=len(rows),questions=9,conditions=summary,
        archive=path.relative_to(ROOT).as_posix(),archive_sha256=digest,scores_sha256=sha256(OUT/'scores.jsonl'))
    dump(OUT/'latest_verified.json',result);print('VERIFIED_CHOICE',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['build','score']);p.add_argument('args',nargs='*');a=p.parse_args()
    if a.action=='build':build()
    else:score(a.args[0],int(a.args[1]),a.args[2])
