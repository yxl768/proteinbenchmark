"""Independent CPU replication with a matched direct arm and the two frozen tool adapters."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


TAG = 'heldout_cpu_20261109'
NAME = 'pb_contact_cpu_20261109'
BATCH = 8


class NeedGeneration(BaseException):
    """Yield control when the next real model response has not yet been generated."""
    def __init__(self, prompt, system):
        self.prompt = prompt
        self.system = system


def resume_adapter(old, mode, state):
    class Model:
        metadata = {}
        system_instruction = None
        cursor = 0

        def __call__(self, prompt):
            if self.cursor == len(state['history']):
                raise NeedGeneration(prompt,self.system_instruction)
            text,usage = state['history'][self.cursor]
            self.cursor += 1
            audit = usage['token_audit']
            if (hashlib.sha256(prompt.encode()).hexdigest()!=audit['prompt_sha256'] or
                    hashlib.sha256((self.system_instruction or '').encode()).hexdigest()!=audit['system_instruction_sha256']):
                raise AssertionError('Generated history no longer matches the frozen adapter')
            return text,usage

    model = Model()
    backend = model if mode=='hf' else old.ToolBackend(model,old.extract_json,
                'fixed' if mode=='hf_fixed_tools' else 'agent',protocol='strict_json_v2' if mode=='hf_agent' else 'legacy')
    raw = None
    usage = {}
    error = None
    try:
        raw,usage = backend(state['row']['prompt'])
        pred = old.extract_json(raw)
    except (ValueError,TypeError) as exc:
        raw = getattr(exc,'raw_response',raw)
        usage = getattr(exc,'usage',usage)
        error = dict(type=type(exc).__name__,message=str(exc))
        pred = None
    if model.cursor != len(state['history']):
        raise AssertionError('Unconsumed actual generations')
    usage = {**usage,'token_trace':[u['token_audit'] for _,u in state['history']]}
    if 'tool_trace' in usage:
        usage['tool_calls'] = len(usage['tool_trace'])
    return dict(raw_response=raw,usage=usage,prediction=pred,error=error)


def inference(prompts,processor,model,old,torch):
    encodings,audits = [],[]
    for item in prompts:
        messages = []
        if item.system:
            messages.append({'role':'system','content':[{'type':'text','text':item.system}]})
        messages.append({'role':'user','content':[{'type':'text','text':item.prompt}]})
        packet = processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,return_dict=True,
                                              return_tensors='pt',enable_thinking=False)
        audit = old.encode_audit(processor,item.prompt,True,item.system)
        ids = packet['input_ids'][0].tolist()
        if old.digest(ids)!=audit['input_ids_sha256'] or len(ids)>4096:
            raise ValueError('Input alignment or length check failed')
        encodings.append(packet)
        audits.append(audit)
    width = max(v['input_tokens'] for v in audits)
    pad = processor.tokenizer.pad_token_id
    kwargs = {}
    for key in encodings[0]:
        values = [p[key] for p in encodings]
        if not all(x.ndim==2 and x.shape[-1]==a['input_tokens'] for x,a in zip(values,audits)):
            raise ValueError('Unexpected processor field '+key)
        kwargs[key] = torch.cat([torch.nn.functional.pad(x,(width-x.shape[-1],0),value=pad if key=='input_ids' else 0)
                                 for x in values],dim=0)
    with torch.inference_mode():
        result = model.generate(**kwargs,max_new_tokens=512,do_sample=False)
    ends = model.generation_config.eos_token_id
    ends = set(ends if isinstance(ends,list) else [ends])
    answers = []
    for row,audit in zip(result[:,width:].tolist(),audits):
        stop = next((i+1 for i,t in enumerate(row) if t in ends),len(row))
        suffix = row[:stop]
        answers.append((processor.tokenizer.decode(suffix,skip_special_tokens=True),
                        dict(input_tokens=audit['input_tokens'],output_tokens=len(suffix),
                             output_ids_sha256=old.digest(suffix),gpu_peak_allocated_bytes=0,token_audit=audit)))
    return answers


def execute(root,runner,limit):
    import heldout_gpu as frozen
    old,spec,rows = frozen.inventory(root)
    out = root/TAG
    date = old.stamp()
    frozen.require(os.getenv('SLURM_JOB_NAME')==NAME and os.getenv('SLURM_JOB_PARTITION')=='freecpuQ',
                   'Only the free CPU allocation is eligible')
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS=os.environ['SLURM_CPUS_PER_TASK'])
    import torch
    import transformers
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    torch.set_num_interop_threads(1)
    weights = root/'qwen35_27b_20261027'
    checkpoint = old.verify_checkpoint(weights,old.load(root/frozen.DIRECT/'checkpoint_expected.json'))
    frozen.require(checkpoint['checkpoint_identity_sha256']==frozen.REV,'Checkpoint identity differs')
    processor = transformers.AutoProcessor.from_pretrained(weights,local_files_only=True,trust_remote_code=False)
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(weights,dtype=torch.float32,
                device_map={'':'cpu'},local_files_only=True,trust_remote_code=False).eval()
    frozen.require({p.device.type for p in model.parameters()}=={'cpu'},'Unexpected parameter device')
    modes = ('hf','hf_fixed_tools','hf_agent')
    cfg = dict(launcher_sha256=frozen.sha(runner),pool='main_heldout',revision=frozen.REV,request_packet=frozen.LOCKS[frozen.DIRECT],
               adapter_packet=frozen.LOCKS[frozen.DEV],selected_request_ids=[r['request_id'] for r in rows],
               precision='unquantized FP32 using released weights',batch_size=BATCH,max_input_tokens=4096,max_new_tokens=512,
               thinking=False,do_sample=False,model_class=type(model).__name__,torch=torch.__version__,transformers=transformers.__version__)
    cp = out/'config.json'
    if cp.exists() and old.load(cp)!=cfg:
        raise ValueError('Configuration has changed')
    old.dump(cp,cfg)
    job = os.environ['SLURM_JOB_ID']
    old.dump(out/('runtime_'+job+'.json'),dict(started_at_utc=date,job_id=job,host=platform.node(),threads=torch.get_num_threads(),
                model=str(weights),devices=['cpu'],checkpoint_verified=True,config_sha256=frozen.sha(cp)))
    done = {}
    for mode in modes:
        directory = out/'runs'/mode
        directory.mkdir(parents=True,exist_ok=True)
        file = directory/'responses.jsonl'
        records = old.read_jsonl(file) if file.exists() else []
        done[mode] = {r['request_id'] for r in records}
        frozen.require(len(done[mode])==len(records) and done[mode] <= set(cfg['selected_request_ids']) and
                       all(r['config_sha256']==frozen.sha(cp) for r in records),'Invalid resume inventory')
    for offset in range(0,len(rows),BATCH):
        for mode in modes:
            active = [dict(row=r,history=[]) for r in rows[offset:offset+BATCH] if r['request_id'] not in done[mode]]
            while active:
                jobs,needs = [],[]
                for state in active:
                    try:
                        result = resume_adapter(old,mode,state)
                    except NeedGeneration as request:
                        jobs.append(state)
                        needs.append(request)
                        continue
                    row = state['row']
                    record = dict(request_id=row['request_id'],prompt_sha256=row['prompt_sha256'],config_sha256=frozen.sha(cp),
                                  job_id=job,completed_at_utc=old.stamp(),**result)
                    with (out/'runs'/mode/'responses.jsonl').open('a') as stream:
                        stream.write(json.dumps(record,ensure_ascii=True,allow_nan=False)+'\n')
                        stream.flush()
                        os.fsync(stream.fileno())
                    done[mode].add(row['request_id'])
                if not needs:
                    break
                if time.monotonic()>limit:
                    return
                answers = inference(needs,processor,model,old,torch)
                for state,ans in zip(jobs,answers):
                    state['history'].append(ans)
                active = jobs
            print('progress',offset,mode,len(done[mode]),flush=True)
        export(out)
    frozen.require(all(len(done[m])==128 for m in modes),'Incomplete final inventory')
    old.dump(out/'completion.json',dict(per_mode={m:len(done[m]) for m in modes},sha256={m:frozen.sha(out/'runs'/m/'responses.jsonl') for m in modes}))
    export(out)


def export(out):
    archive = out.parent/(TAG+'_results.zip')
    temp = archive.with_suffix('.tmp')
    with ZipFile(temp,'w',ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix in ('.json','.jsonl'):
                z.write(p,p.relative_to(out).as_posix())
    temp.replace(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['pack','submit','run','export'])
    arg = parser.parse_args().action
    file = Path(sys.argv[0]).resolve()
    if arg=='pack':
        dest = file.parent.parent/'deliverables'/(TAG+'.pyz')
        with ZipFile(dest,'w') as z:
            for src,name in [(file,'__main__.py'),(file.with_name('heldout_tools_20261109.py'),'heldout_gpu.py')]:
                z.writestr(ZipInfo(name,(2026,11,9,0,0,0)),src.read_bytes(),compress_type=ZIP_DEFLATED)
        print(dest,dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())
        return
    root = Path.home()
    out = root/TAG
    out.mkdir(exist_ok=True)
    if arg=='export':
        export(out)
    elif arg=='run':
        try:
            execute(root,file,time.monotonic()+6*3600-240)
        finally:
            export(out)
    else:
        py = root/'proteinvlm_smoke/.venv/bin/python'
        with (out/'submission.json').open('x') as handle:
            args = ['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1',
                    '--cpus-per-task=32','--mem=148G','--time=06:00:00','--job-name='+NAME,'--chdir='+str(out),
                    '--output='+str(out/'slurm.%j.out'),'--error='+str(out/'slurm.%j.err'),
                    '--wrap='+shlex.join([str(py),'-B',str(file),'run'])]
            reply = subprocess.check_output(args,text=True).strip()
            json.dump(dict(reply=reply,launcher_sha256=hashlib.sha256(file.read_bytes()).hexdigest()),handle)
        print('CPU_SUBMITTED',reply,flush=True)


if __name__=='__main__':
    main()
