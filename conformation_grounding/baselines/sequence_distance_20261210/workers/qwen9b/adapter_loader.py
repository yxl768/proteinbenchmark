"""Run locked, label-free readouts in Slurm; persist individual generations before scoring."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = Path.home()/"proteinvlm_smoke/models/qwen35_9b"
ADAPTER = ROOT/"seed-20260729/adapter"
JOBNAME = "pb_strong_original_20261110"
WEIGHTS = "0636a4e9da024c1b202b1e5612ceb37315f04450a0080c5ff4d22e265d6ff8d5"


def fingerprint(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def save(p,value):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    tmp.replace(p)


def rows(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s]


def verify():
    lock=read(ROOT/"packet.lock.json")
    assert fingerprint(ROOT/"requests.jsonl")==lock["requests_sha256"] and fingerprint(__file__)==lock["runner_sha256"]
    assert fingerprint(ADAPTER/"adapter_model.safetensors")==WEIGHTS
    assert fingerprint(ADAPTER/"adapter_config.json")=="f8e43a32971164a2967939b2d4fc1aa394ab2d9a3e57ef41cff7e53e704c931d"
    for name,spec in read(ROOT/"base.lock.json")["files"].items():
        assert (BASE/name).stat().st_size==spec["bytes"] and fingerprint(BASE/name)==spec["sha256"],name
    requests=rows(ROOT/"requests.jsonl")
    assert all(hashlib.sha256(r["prompt"].encode()).hexdigest()==r["prompt_sha256"] for r in requests)
    return lock,requests


def attach(model):
    """Install the published bias-free PEFT forward update on the matching language layers only."""
    import torch
    from safetensors.torch import load_file
    from torch.nn import functional as F
    cfg=read(ADAPTER/"adapter_config.json")
    assert cfg["peft_type"]=="LORA" and cfg["bias"]=="none" and not cfg["use_rslora"] and not cfg["use_dora"]
    tensors=load_file(str(ADAPTER/"adapter_model.safetensors"))
    scale=cfg["lora_alpha"]/cfg["r"]
    suffix=".lora_A.weight"
    modules=dict(model.named_modules())
    handles=[]
    observed=set()
    for name in sorted(n for n in tensors if n.endswith(suffix)):
        stem=name[:-len(suffix)]
        tail=stem.split(".layers.",1)[1]
        hits=[m for k,m in modules.items() if k.endswith(".layers."+tail) and ".visual." not in k]
        assert len(hits)==1 and stem.rsplit(".",1)[1] in cfg["target_modules"],stem
        layer=hits[0]
        a=tensors[name].to(layer.weight.device,dtype=torch.float32)
        b=tensors[stem+".lora_B.weight"].to(layer.weight.device,dtype=torch.float32)
        assert list(a.shape)==[cfg["r"],layer.in_features] and list(b.shape)==[layer.out_features,cfg["r"]]
        assert bool(b.count_nonzero().item())
        def update(mod,args,out,aa=a,bb=b,identifier=stem):
            observed.add(identifier)
            return (out+F.linear(F.linear(args[0].float(),aa),bb)*scale).to(out.dtype)
        handles.append(layer.register_forward_hook(update))
    assert len(handles)==248 and len(tensors)==2*len(handles)
    return handles,observed


def launch(minutes):
    # The original guard accounts every old project GPU allocation including all pb_strong_* jobs.
    import sys
    sys.path.insert(0,str(Path.home()))
    import continue_strong_20261107 as guard
    from fcntl import flock,LOCK_EX
    with (ROOT/"submit.lock").open("a") as handle:
        flock(handle.fileno(),LOCK_EX)
        who=os.environ["USER"]
        active=subprocess.check_output(["squeue","-h","-u",who,"-n",JOBNAME,"-o","%i"],text=True).strip()
        if active:
            print("ACTIVE",active);return
        assert fingerprint(Path(guard.__file__))=="1d6343937badacdeaee111fed1a8f59050549a3964b316cbfcbf9c97defcd98a"
        # guard uses two cards for its own legacy jobs; zero here returns actual/project reservation.
        previous=guard.budget(0,"original_tasks_live_accounting.json")
        total=previous["total_GPU_seconds_actual_or_reserved"]+minutes*60
        assert 1<=minutes<=36 and total<=guard.CAP, (total,guard.CAP)
        save(ROOT/"reservation.json",dict(prior=previous,one_GPU_seconds=minutes*60,capped_total=total))
        args=["sbatch","--parsable","--account=free","--partition=gpu2Q,gpu4Q,gpu8Q","--qos=gpuq","--nodes=1",
            "--ntasks=1","--cpus-per-task=8","--gres=gpu:tesla:1","--mem=64G","--time="+str(minutes),
            "--job-name="+JOBNAME,"--chdir="+str(ROOT),"--output="+str(ROOT/"gpu.%j.log"),
            "--wrap="+str(guard.PYTHON)+" "+str(Path(__file__).resolve())+" run"]
        job=subprocess.check_output(args,text=True).strip()
        save(ROOT/("submission_"+job.split(";")[0]+".json"),dict(job=job,command=args,reserved_total=total))
        print("SUBMITTED",job,"bound",total)


def run(device,shard,shards,subset):
    from fcntl import flock,LOCK_EX,LOCK_NB
    job=os.environ.get("SLURM_JOB_ID")
    assert job and job.isdigit()
    assert os.environ["SLURM_JOB_PARTITION"]=="freecpuQ" if device=="cpu" else os.environ["SLURM_JOB_NAME"]==JOBNAME
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    if device=="cpu":
        os.environ["CUDA_VISIBLE_DEVICES"]=""
    import torch
    if device=="cpu":
        original=torch.accelerator.current_accelerator
        def detect(*args,**kwargs):
            try:
                return original(*args,**kwargs)
            except RuntimeError as exc:
                if str(exc)!="Cannot access accelerator device when none is available.":raise
                return None
        torch.accelerator.current_accelerator=detect
        torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    import transformers
    out=ROOT/("gpu" if device=="cuda" else f"cpu_{subset}_{shard:02d}of{shards:02d}")
    out.mkdir(exist_ok=True)
    stream=(out/"execution.lock").open("a")
    flock(stream.fileno(),LOCK_EX|LOCK_NB)
    lock,requests=verify()
    start=time.time()
    processor=transformers.AutoProcessor.from_pretrained(BASE,local_files_only=True)
    dtype=torch.bfloat16 if device=="cuda" else torch.float32
    model=transformers.Qwen3_5ForConditionalGeneration.from_pretrained(BASE,dtype=dtype,device_map={"":device},
                local_files_only=True,trust_remote_code=False).eval()
    assert all(p.device.type==device for p in model.parameters())
    tok=processor.tokenizer
    runtime=dict(job=job,host=platform.node(),device=(torch.cuda.get_device_name(0) if device=="cuda" else "CPU"),
         dtype=str(dtype),model_class=type(model).__name__,torch=str(torch.__version__),transformers=transformers.__version__,
         batch_size=lock["batch_size"],requests_sha256=lock["requests_sha256"],runner_sha256=fingerprint(__file__),
         base_revision=lock["base_revision"],adapter_sha256=WEIGHTS,seed=lock["seed"],started_unix=start)
    save(out/("runtime_"+job+".json"),runtime)
    plan=[]
    # Same-dispatch base and adapter on contact. New gate and interface requests use the unadapted model.
    for arm in ("fold2reason","base"):
        rr=[r for r in requests if arm=="base" or r["task"]=="contact"]
        if subset!="all":
            rr=[r for r in rr if r["task"]==subset]
        rr=[r for ix,r in enumerate(rr) if ix%shards==shard]
        plan.append((arm,rr))
    response_dir=out/"responses";response_dir.mkdir(exist_ok=True)
    for arm,reqs in plan:
        hooks,observed=attach(model) if arm=="fold2reason" else ([],set())
        if hooks:
            save(out/("adapter_"+job+".json"),dict(modules=len(hooks),source_tensors=2*len(hooks),scaling=2.0,
                 method="unmerged FP32 BA additive forward (PEFT eval formula), BF16/FP32 output cast to original layer dtype"))
        pending=[]
        for r in reqs:
            dest=response_dir/(arm+"_"+r["request_id"]+".json")
            if dest.exists():
                saved=read(dest)
                assert saved["prompt_sha256"]==r["prompt_sha256"] and saved["runner_sha256"]==runtime["runner_sha256"]
                continue
            tokens=processor.apply_chat_template([{"role":"user","content":[{"type":"text","text":r["prompt"]}]}],
                 add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt",enable_thinking=False)
            assert tokens["input_ids"].shape[1]<=lock["max_input_tokens"]
            pending.append((r,tokens,dest))
        pending.sort(key=lambda x:x[1]["input_ids"].shape[1])
        print(arm,"pending",len(pending),flush=True)
        def batch(items):
            width=max(enc["input_ids"].shape[1] for _,enc,_ in items)
            inputs={}
            for k in items[0][1]:
                assert all(enc[k].ndim==2 and enc[k].shape[1]==enc["input_ids"].shape[1] for _,enc,_ in items)
                inputs[k]=torch.cat([torch.nn.functional.pad(enc[k],(width-enc[k].shape[1],0),
                    value=tok.pad_token_id if k=="input_ids" else 0) for _,enc,_ in items]).to(device)
            try:
                with torch.inference_mode():
                    result=model.generate(**inputs,do_sample=False,max_new_tokens=lock["max_new_tokens"])
                if hooks:
                    assert len(observed)==len(hooks), ("unexecuted adapter targets",len(observed),len(hooks))
            except torch.OutOfMemoryError:
                if len(items)==1:raise
                del inputs
                torch.cuda.empty_cache()
                batch(items[:len(items)//2]);batch(items[len(items)//2:]);return
            eos=model.generation_config.eos_token_id
            stops=set(eos if isinstance(eos,list) else [eos])
            for (r,enc,dest),tail in zip(items,result[:,width:].tolist()):
                end=next((i+1 for i,t in enumerate(tail) if t in stops),len(tail))
                ids=tail[:end]
                save(dest,{k:v for k,v in r.items() if k!="prompt"}|dict(arm=arm,job=job,raw_response=tok.decode(ids,skip_special_tokens=True),
                  output_ids=ids,input_ids_sha256=hashlib.sha256(json.dumps(enc["input_ids"][0].tolist(),separators=(",",":")).encode()).hexdigest(),
                  input_tokens=enc["input_ids"].shape[1],output_tokens=len(ids),batch=len(items),runner_sha256=runtime["runner_sha256"]))
        for i in range(0,len(pending),lock["batch_size"]):
            batch(pending[i:i+lock["batch_size"]])
            print(arm,i+len(pending[i:i+lock["batch_size"]]),"/",len(pending),flush=True)
        for hook in hooks:hook.remove()
    save(out/("completed_"+job+".json"),dict(requests=sum(len(r) for _,r in plan),seconds=time.time()-start,job=job))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("verify","submit","run"))
    parser.add_argument("--minutes",type=int,default=36)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--shard",type=int,default=0);parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--subset",choices=("all","contact","interface","gate"),default="all")
    a=parser.parse_args()
    if a.action=="verify":print("VERIFIED",len(verify()[1]),flush=True)
    elif a.action=="submit":launch(a.minutes)
    else:run(a.device,a.shard,a.shards,a.subset)
