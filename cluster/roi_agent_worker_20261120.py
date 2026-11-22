"""Qwen3.5 agent over the frozen pocket prompts. Only model-issued actions invoke geometry."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from dispatch import ROOT, read, save, sha, verify
from geometry_tool import measure_state

INSTRUCTION = (
    'You may inspect the same evidence using a geometry tool. On any turn respond with exactly one JSON object. '
    'To request the three primary measurements for one state, respond with {"tool":"measure_state","state":"A"} '
    'or {"tool":"measure_state","state":"B"}. You choose whether and when to call. '
    'The tool sees only the data in this question. It returns null for unavailable measurements. '
    'It does not compute differences. You have at most three calls and four generations, with at most 256 new tokens per turn. '
    'When ready, return the eight-field answer requested below.\n\n'
)


def user(text):
    return dict(role='user',content=[dict(type='text',text=text)])


def run(unit):
    lock=verify()
    plan=read(ROOT/'plan.json')
    item=next(r for r in read(ROOT/'units.json') if r['unit']==unit)
    job=os.environ['SLURM_JOB_ID']
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ' and os.environ['SLURM_JOB_NAME']==item['name']
    out=ROOT/'results'/unit
    out.mkdir(parents=True,exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    model_path=Path.home()/'proteinvlm_smoke/models/qwen35_9b'
    for name,spec in read(ROOT/'base.lock.json')['files'].items():
        assert (model_path/name).stat().st_size==spec['bytes'] and sha(model_path/name)==spec['sha256']
    import torch
    import transformers
    from parent import validate_prefill
    assert transformers.__version__=='5.19.0'
    detect=torch.accelerator.current_accelerator
    def cpu_detect(*args,**kwargs):
        try:return detect(*args,**kwargs)
        except RuntimeError as e:
            if str(e)!='Cannot access accelerator device when none is available.':raise
            return None
    torch.accelerator.current_accelerator=cpu_detect
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    torch.set_num_interop_threads(1)
    processor=transformers.AutoProcessor.from_pretrained(model_path,local_files_only=True)
    model=transformers.Qwen3_5ForConditionalGeneration.from_pretrained(model_path,dtype=torch.float32,device_map={'':'cpu'},
        trust_remote_code=False,local_files_only=True,attn_implementation='sdpa').eval()
    rows=[json.loads(line) for line in (ROOT/'requests.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r['shard']==item['shard']]
    assert len(rows)==6 and [r['condition'] for r in rows]==plan['conditions']
    assert not (out/'runtime.json').exists(),'Each attempt must have its own trace directory.'
    save(out/'runtime.json',dict(job=job,host=platform.node(),device='cpu',dtype='float32',threads=torch.get_num_threads(),
        model_revision=lock['base_revision'],runner_sha256=sha(__file__),tool_sha256=sha(ROOT/'geometry_tool.py'),
        torch=str(torch.__version__),transformers=transformers.__version__,requests_sha256=sha(ROOT/'requests.jsonl'),gpu_hours=0))
    validate_prefill(model,processor,next(r for r in rows if r['condition']=='full_atoms'),out,torch)
    for r in rows:
        assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
        dest=out/'responses'/(r['request_id']+'.json')
        assert not dest.exists()
        messages=[user(INSTRUCTION+r['prompt'])]
        generations,trace=[],[]
        result=''
        stop_reason='answered'
        for turn in range(4):
            encoded=processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,return_dict=True,
                return_tensors='pt',enable_thinking=False)
            width=encoded['input_ids'].shape[1]
            assert width<=plan['max_input_tokens'],'No truncation permitted'
            start=time.monotonic()
            with torch.inference_mode():
                pred=model.generate(**encoded,do_sample=False,max_new_tokens=256,use_cache=True,prefill_chunk_size=1024)
            ids=pred[0,width:].tolist()
            eos=model.generation_config.eos_token_id
            ends=set(eos if isinstance(eos,list) else [eos])
            ids=ids[:next((i+1 for i,t in enumerate(ids) if t in ends),len(ids))]
            raw=processor.tokenizer.decode(ids,skip_special_tokens=True)
            generations.append(dict(turn=turn+1,input_tokens=width,output_ids=ids,raw_response=raw,
                input_ids_sha256=hashlib.sha256(json.dumps(encoded['input_ids'][0].tolist()).encode()).hexdigest(),
                inference_seconds=time.monotonic()-start))
            try:action=json.loads(raw)
            except (ValueError,TypeError):action=None
            call=isinstance(action,dict) and set(action)=={'tool','state'} and action['tool']=='measure_state' and action['state'] in ('A','B')
            result=raw
            if not call:break
            if turn==3:
                stop_reason='tool_budget_exhausted'
                break
            t=time.monotonic()
            observation=measure_state(r,action['state'])
            trace.append(dict(turn=turn+1,action=action,observation=observation,tool_seconds=time.monotonic()-t))
            messages += [dict(role='assistant',content=raw),user(json.dumps({'tool_result':observation},separators=(',',':')))]
        save(dest, {k:v for k,v in r.items() if k!='prompt'}|dict(job=job,raw_response=result,generations=generations,
            trace=trace,stop_reason=stop_reason,runner_sha256=sha(__file__)))
        print('ANSWER',r['request_id'],r['condition'],len(generations),len(trace),flush=True)
    save(out/'completion.json',dict(job=job,requests=6,responses=len(list((out/'responses').glob('*.json')))))


if __name__=='__main__':run(sys.argv[2])
