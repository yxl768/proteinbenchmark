"""Run outcome-blind native extension inputs after verified offline staging."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from .io import ROOT, dump, read_jsonl, sha256, stamp
from .extension_runner_20261027 import verify, cache_key, export
from .stage_prot2chat_local import file_hash
from .run import extract_json


def execute(root, name, assets, wall_seconds):
    spec, mapping=verify(root); run=spec['runs'][name]
    rows=[mapping[rid] for rid in run['request_ids']]
    begin=time.monotonic(); deadline=begin+wall_seconds
    expected=json.loads((root/'native_assets_expected.json').read_text())
    for rel, record in expected['files'].items():
        p=(assets/rel).resolve()
        if not p.is_relative_to(assets.resolve()) or p.stat().st_size!=record['bytes'] or file_hash(p)!=record['sha256']:
            raise ValueError('Native asset differs: '+rel)
    config={'schema':'native_extension_run_v1','pool':run['pool'],'conditions':run['conditions'],
        'cohort':run['cohort'],'selected_request_ids':run['request_ids'], 'backend':'prot2chat',
        'input_track':'native_full_backbone','packet_sha256':sha256(root/'packet.lock.json'),
        'assets_manifest_sha256':sha256(root/'native_assets_expected.json'),
        'max_new_tokens':512,'max_input_tokens':4096,'do_sample':False,'dtype':'float32',
        'feature_seed':20261008, 'human_signatures':0}
    d=root/'runs'/name; d.mkdir(parents=True,exist_ok=True); cp=d/'run_config.json'
    if cp.exists() and json.loads(cp.read_text())!=config:raise ValueError('Resume configuration differs')
    dump(cp,config)
    path=d/'responses.jsonl'; old=read_jsonl(path) if path.exists() else []; done={r['request_id']:r for r in old}
    if len(done)!=len(old) or set(done)-set(run['request_ids']):raise ValueError('Bad resume IDs')
    for rid,response in done.items():
        if response['cache_identity_sha256']!=cache_key(mapping[rid],config):raise ValueError('Bad cache identity')
    from .prot2chat_backend_20261027 import Prot2ChatBackend
    args=SimpleNamespace(prot2chat_root=str(assets),max_input_tokens=4096,max_new_tokens=512)
    backend=Prot2ChatBackend(args)
    lengths=[]
    for row in rows:
        ids=backend.tokenizer(f"Human: {row['prompt']}\nAssistant: ",return_tensors=None)['input_ids']
        count=len(ids)+(256 if row.get('transport') else 0)
        lengths.append({'request_id':row['request_id'],'total_input_tokens':count})
    dump(d/'preflight.json',{'tokens':lengths,'max_observed':max(x['total_input_tokens'] for x in lengths),'no_truncation':True,'all_assets_verified':True})
    if any(x['total_input_tokens']>4096 for x in lengths):raise ValueError('Native context overflow; no input truncated')
    dump(d/'runtime.json',{'backend':backend.metadata,'job_id':os.environ.get('SLURM_JOB_ID'),
         'device_map':{str(k):str(v) for k,v in backend.model.hf_device_map.items()},'started_at':stamp()})
    with path.open('a',encoding='utf8') as stream:
        for row in rows:
            if row['request_id'] in done:continue
            if time.monotonic()>=deadline:break
            start=time.monotonic(); raw=None;usage={};prediction=None;error=None
            try:
                raw,usage=backend(row['prompt'],row.get('transport')); prediction=extract_json(raw)
            except Exception as exc:
                prediction=None;error={'type':type(exc).__name__,'message':str(exc)}
            response={'request_id':row['request_id'],'prompt_sha256':row['prompt_sha256'],
                'cache_identity_sha256':cache_key(row,config),'prediction':prediction,'raw_response':raw,
                'usage':usage,'error':error,'elapsed_seconds':time.monotonic()-start,'completed_at_utc':stamp()}
            stream.write(json.dumps(response,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
            done[row['request_id']]=response
            print(name,len(done),'/',len(rows),flush=True)
            if error and error['type'] not in ('JSONDecodeError','ValueError'):break
    completed=len(done)==len(rows)
    dump(d/('completion.json' if completed else 'progress.json'),{'completed':completed,'selected_requests':len(rows),
        'attempt_records':len(done),'responses_sha256':sha256(path),'config_sha256':sha256(cp),'completed_at_utc':stamp()})


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--name',required=True)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--wall-seconds',type=int,required=True)
    args=p.parse_args()
    try:execute(args.root.resolve(),args.name,args.assets.resolve(),args.wall_seconds)
    finally:export(args.root)


if __name__=='__main__':main()
