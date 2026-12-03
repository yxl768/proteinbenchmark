"""Generate locked prompts with a localhost llama.cpp server and archive every attempt."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request

ROOT=Path(__file__).resolve().parents[2]
EXP=Path(__file__).resolve().parent
RES=ROOT/'resources/gap_closure_20261127'
REV=ROOT/'review/gap_closure_20261127'
SERVER=RES/'llama_b11535_verified/llama-server.exe'
GPT_NAME='gpt-oss-20b-MXFP4.gguf'
GPT_SHA='27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901'
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def lines(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]

def save(path,data):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False)+'\n',encoding='utf8')
    tmp.replace(path)

def fetch(url, body=None, timeout=1200):
    headers={'Content-Type':'application/json'}
    req=urllib.request.Request(url,data=json.dumps(body).encode() if body is not None else None,headers=headers)
    with OPENER.open(req,timeout=timeout) as response:
        return json.load(response)

def runtime_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        return s.getsockname()[1]

def approved_checkpoint(model):
    if model=='gpt_oss_20b':
        path=Path(os.environ['PB_LOCAL_GPT_MODEL']) if 'PB_LOCAL_GPT_MODEL' in os.environ else RES/GPT_NAME
        expected=GPT_SHA
        revision='ggml-org/gpt-oss-20b-GGUF@41e8a94d15d62070b36cf4553a0250717ecf46b8'
        return path,expected,revision
    provenance=load(REV/'strong/qwen27_model_provenance.json')
    return (Path(provenance.get('converted_path', RES/provenance['converted_model'])),provenance['converted_sha256'],
            provenance['repository']+'@'+provenance['original_hf_revision']+' + local text-only Q4_K_M')

def inputs(panel):
    if panel in ('strong','strong_128'):
        path=EXP/(panel+'_requests.jsonl');lock=load(EXP/(panel+'_protocol.json'));expected=lock['public_requests_sha256']
    elif panel in ('bsa','bsa_extra','bsa_local'):
        path=EXP/(panel+'_requests.jsonl');lock=load(EXP/(panel+'_protocol.json'));expected=lock['requests_sha256']
    else:
        path=EXP/(panel+'_requests.jsonl');lock=load(EXP/(panel+'_protocol.json'));expected=lock['requests_sha256']
    assert sha(path)==expected
    rows=lines(path)
    assert len({r['request_id'] for r in rows})==len(rows)
    for r in rows:
        assert r['prompt_sha256']==hashlib.sha256(r['prompt'].encode()).hexdigest()
    return rows,expected

def generate_request(prompt_root, row, attempts, locked):
    model = locked['model']
    max_new = locked['max_new']
    effective_ctx = locked['context_per_slot']
    rid=row['request_id']
    assert rid.replace('_','').isalnum()
    dest=attempts/(rid+'.json')
    if dest.exists():
        prior=load(dest)
        assert prior['prompt_sha256']==row['prompt_sha256']
        if not prior.get('transport_error'):
            return prior
    metadata={k:v for k,v in row.items() if k!='prompt'}
    args_chat=dict(model=model,messages=[dict(role='user',content=row['prompt'])],
        cache_prompt=False,temperature=0,top_k=1,top_p=1,seed=20261127,
        reasoning_effort=locked['reasoning_effort'])
    if model!='gpt_oss_20b':
        args_chat['chat_template_kwargs']={'enable_thinking':False}
    tic=time.monotonic()
    try:
        render=fetch(prompt_root+'/apply-template',args_chat,timeout=45)['prompt']
        ids=fetch(prompt_root+'/tokenize',dict(content=render,add_special=True,parse_special=True),timeout=60)['tokens']
        if len(ids)+max_new>effective_ctx:
            result=metadata|dict(raw_response=None,prediction=None,error='unsupported_context',
                transport_error=False,prompt_tokens_preflight=len(ids),elapsed_seconds=time.monotonic()-tic)
        else:
            reply=fetch(prompt_root+'/v1/chat/completions',
                        args_chat|dict(max_tokens=max_new,stream=False,return_tokens=True),
                        timeout=5400 if len(ids)>4096 else 1200)
            choice,=reply['choices']
            text=choice['message'].get('content')
            obj=None
            if text:
                try:
                    obj=json.loads(text)
                except ValueError:
                    pass
            used=reply.get('usage',{}).get('prompt_tokens')
            mismatch=used is None or used+max_new>effective_ctx or abs(len(ids)-used)>1
            error=f'Prompt token mismatch {len(ids)} vs {used}' if mismatch else None
            result=metadata|dict(raw_response=text,prediction=obj,error=error or (None if text else 'missing_final_text'),
                transport_error=False,usage=reply.get('usage',{}),finish_reason=choice['finish_reason'],
                timings=reply.get('timings',{}),prompt_tokens_preflight=len(ids),native_response=reply,
                input_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                elapsed_seconds=time.monotonic()-tic)
    except urllib.error.HTTPError as exc:
        result=metadata|dict(raw_response=None,prediction=None,error=f'HTTP {exc.code}: '+exc.read().decode(errors='replace')[:450],
            transport_error=exc.code>=500,elapsed_seconds=time.monotonic()-tic)
    except (OSError,urllib.error.URLError,ValueError) as exc:
        result=metadata|dict(raw_response=None,prediction=None,error=f'{type(exc).__name__}: {exc}',
            transport_error=isinstance(exc,OSError),elapsed_seconds=time.monotonic()-tic)
    save(dest,result)
    return result



@contextmanager
def loaded_server(command, directory, log, url):
    # A Windows DLL or device can still be releasing immediately after a prior run.
    for attempt in range(3):
        with subprocess.Popen(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
            try:
                for _ in range(240):
                    if process.poll() is not None:
                        break
                    try:
                        ready = fetch(url + '/health', timeout=2).get('status') == 'ok'
                    except (OSError, urllib.error.URLError):
                        ready = False
                    if ready:
                        yield process
                        return
                    time.sleep(1)
                else:
                    raise RuntimeError('Timed out loading weights')
                status = process.returncode
                log.write(f'\nServer startup attempt {attempt + 1} exited {status}\n'.encode())
                log.flush()
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=30)
        if attempt < 2:
            time.sleep(5)
    raise RuntimeError(f'llama.cpp exited {status} during startup. Inspect server.log.')


def run(args):
    model=args.model
    panel=args.panel
    rows,request_hash=inputs(panel)
    checkpoint,expected,revision=approved_checkpoint(model)
    if sha(checkpoint)!=expected:
        raise ValueError('Model digest differs from frozen source')
    max_new=512 if panel in ('strong','strong_128') else 256
    parallel={'strong': 8, 'strong_128': 4}.get(panel, 1)
    ctx={'strong': 32768, 'strong_128': 8192, 'bsa_local': 32768, 'pocket_local': 32768}.get(panel, 131072)
    effective_ctx=ctx//parallel
    if args.backend == 'vulkan':
        server, suffix = SERVER, ''
    elif args.backend == 'sycl':
        server = Path(os.environ['PB_SYCL_SERVER'])
        suffix = '_sycl_b12757'
    else:
        server = Path(os.environ['PB_VULKAN_SERVER'])
        suffix = '_vulkan_b12757'
    run_dir=REV/panel/('generated_'+model+suffix)
    attempts=run_dir/'attempts'
    attempts.mkdir(parents=True,exist_ok=True)
    assert server.is_file()
    runtime_version=subprocess.check_output([str(server),'--version'],text=True,stderr=subprocess.STDOUT).strip()
    locked=dict(panel=panel,model=model,revision=revision,checkpoint_sha256=expected,requests_sha256=request_hash,
        total=len(rows),server_version=runtime_version,server_sha256=sha(server),max_new=max_new,seed=20261127,
        temperature=0,reasoning_effort='low' if model=='gpt_oss_20b' else 'none',
        context_per_slot=effective_ctx,parallel=parallel,gpu_layers=args.gpu_layers,
        no_gold_sent=True,no_tools=True,no_truncation=True)
    lockfile=run_dir/'configuration.json'
    if lockfile.exists() and load(lockfile)!=locked:
        raise ValueError('Different local run configuration. Use a new run directory.')
    save(lockfile,locked)
    port=runtime_port()
    prompt_root=f'http://127.0.0.1:{port}'
    cmd=[str(server),'--model',str(checkpoint),'--alias',model,'--host','127.0.0.1','--port',str(port),
         '--ctx-size',str(ctx),'--parallel',str(parallel),'--n-gpu-layers',str(args.gpu_layers),
         '--no-context-shift','--jinja','--flash-attn','on','--cont-batching','--threads','8',
         '--batch-size','512','--ubatch-size','256','--no-webui']
    status=run_dir/'runtime.json'
    output_path=run_dir/'responses.jsonl'
    started=time.monotonic()
    with (run_dir/'server.log').open('ab') as log:
        with loaded_server(cmd,server.parent,log,prompt_root) as process:
            props=fetch(prompt_root+'/props',timeout=15)
            # Freeze the actual server-side native chat template identity.
            live={'process_id':process.pid,'port':port,'argv':cmd,'props':props,
                  'loaded_at':datetime.now().astimezone().isoformat()}
            save(status,live)
            print('READY',model,panel,len(rows),effective_ctx,flush=True)
            probe=dict(model=model,messages=[dict(role='user',content='Return just the number 1.')],
                       reasoning_effort=locked['reasoning_effort'],cache_prompt=False,max_tokens=128,temperature=0)
            if model!='gpt_oss_20b':
                probe['chat_template_kwargs']={'enable_thinking':False}
            probe_render=fetch(prompt_root+'/apply-template',probe,timeout=45)['prompt']
            probe_tokens=fetch(prompt_root+'/tokenize',dict(content=probe_render,add_special=True,parse_special=True),
                               timeout=45)['tokens']
            probe_reply=fetch(prompt_root+'/v1/chat/completions',probe,timeout=180)
            probe_used=probe_reply['usage']['prompt_tokens']
            if abs(len(probe_tokens)-probe_used)>1:
                raise ValueError(f'Development fixture token count mismatch {len(probe_tokens)} vs {probe_used}')
            save(run_dir/'development_preflight.json',dict(passed=True,request=probe,response=probe_reply,
                input_ids_sha256=hashlib.sha256(json.dumps(probe_tokens).encode()).hexdigest(),model_outputs_used_for_selection=False))
            if panel not in ('strong','strong_128'):
                ordering={'sequence':0,'sequence_only':0,'facts':1,'surface_facts':1,'swapped_facts':2,'missing_B_facts':3,'missing_B':3,'full_atoms':4,'se3_full_atoms':5,'swapped_atoms':5,'se3_atoms':6,'local_atoms':4,'local_atoms_se3':5}
                rows.sort(key=lambda r: (ordering[r['condition']], r['question_id']))
            selected = [row for row in rows if not args.condition or row.get('condition') in args.condition]
            if not selected or (args.condition and set(args.condition) != {row['condition'] for row in selected}):
                raise ValueError('Unknown condition for the selected panel')
            with ThreadPoolExecutor(max_workers=parallel) as pool:
                jobs=[pool.submit(generate_request, prompt_root, row, attempts, locked) for row in selected]
                for i,job in enumerate(as_completed(jobs),1):
                    row=job.result()
                    if i==1 or i%16==0 or i==len(selected):
                        print('ATTEMPTS',i,'/',len(selected),row['request_id'],
                              row.get('usage',{}).get('completion_tokens'),row.get('error'),flush=True)
            archived = [attempts/(r['request_id']+'.json') for r in rows]
            generated = [load(path) for path in archived if path.exists()]
            # Preserve every native response in its per-request receipt. The
            # scoring exchange also retains the final model text and usage.
            output_path.write_text(''.join(json.dumps({k:v for k,v in item.items() if k!='native_response'},allow_nan=False)+'\n'
                                           for item in generated),encoding='utf8')
            save(run_dir/'completion.json',dict(expected=len(rows),recorded=len(generated),
                generated_outputs=sum(isinstance(g.get('raw_response'),str) and bool(g['raw_response']) for g in generated),
                complete=len(rows)==len(generated) and not any(g.get('transport_error',False) for g in generated),
                request_transport_failures=sum(g.get('transport_error',False) for g in generated),
                context_unsupported=sum(g.get('error')=='unsupported_context' for g in generated),
                response_sha256=sha(output_path),configuration_sha256=sha(lockfile),elapsed_seconds=time.monotonic()-started))
            print('LOCAL GENERATION FINISHED',output_path,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('panel',choices=('strong','strong_128','bsa','bsa_extra','bsa_local','pocket','pocket_local'))
    cli.add_argument('model',choices=('gpt_oss_20b','qwen27_q4'))
    cli.add_argument('--backend', choices=('vulkan','sycl','vulkan_b12757'), default='vulkan')
    cli.add_argument('--condition', action='append', help='Run only the named condition. May be repeated.')
    cli.add_argument('--gpu-layers',type=int,default=99)
    run(cli.parse_args())