"""Run the frozen supplementary packet once on the already-authorized free CPU partition."""
import hashlib
import json
import os
import platform
import shlex
import subprocess
import time
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parent
MODEL=Path.home()/"proteinvlm_smoke/models/qwen35_9b"
NAME="pb_aperture512_20261116"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as s:
        for b in iter(lambda:s.read(4<<20),b""):h.update(b)
    return h.hexdigest()


def load(p):
    return json.loads(Path(p).read_text())


def save(p,x):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x,ensure_ascii=True,allow_nan=False)+"\n")
    tmp.replace(p)


def export():
    shard=int(os.environ["SLURM_ARRAY_TASK_ID"])
    out=ROOT/"results"/str(shard);dst=ROOT/("aperture512_shard_"+str(shard)+".zip");tmp=dst.with_suffix(".tmp")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*.json")):z.write(p,p.relative_to(ROOT).as_posix())
        for name in ("submission.json","packet.lock.json"):
            if (ROOT/name).exists():z.write(ROOT/name,name)
    tmp.replace(dst)


def run():
    assert os.environ["SLURM_JOB_PARTITION"]=="freecpuQ" and os.environ["SLURM_JOB_NAME"]==NAME
    os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS=os.environ["SLURM_CPUS_PER_TASK"])
    shard=int(os.environ["SLURM_ARRAY_TASK_ID"]);assert shard in range(3)
    out=ROOT/"results"/str(shard);out.mkdir(exist_ok=True,parents=True)
    response=out/"responses";response.mkdir(exist_ok=True)
    lock=load(ROOT/"packet.lock.json")
    assert sha(__file__)==lock["runner_sha256"] and sha(ROOT/"requests.jsonl")==lock["requests_sha256"]
    for n,spec in load(ROOT/"base.lock.json")["files"].items():
        assert (MODEL/n).stat().st_size==spec["bytes"] and sha(MODEL/n)==spec["sha256"]
    import torch,transformers
    old=torch.accelerator.current_accelerator
    def detect(*args,**kwargs):
        try:return old(*args,**kwargs)
        except RuntimeError as exc:
            if str(exc)!="Cannot access accelerator device when none is available.":raise
            return None
    torch.accelerator.current_accelerator=detect
    torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]));torch.set_num_interop_threads(1)
    processor=transformers.AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    model=transformers.Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,dtype=torch.float32,
              device_map={"":"cpu"},trust_remote_code=False,local_files_only=True).eval()
    assert {p.device.type for p in model.parameters()}=={"cpu"}
    job=os.environ["SLURM_JOB_ID"]
    cfg=dict(job=job,device="cpu",dtype="float32",host=platform.node(),threads=torch.get_num_threads(),
             torch=str(torch.__version__),transformers=transformers.__version__,base_revision=lock["base_revision"],
             runner_sha256=sha(__file__),requests_sha256=lock["requests_sha256"],max_new_tokens=512,batch=8,shard=shard)
    save(out/"runtime.json",cfg)
    rows=[json.loads(s) for s in (ROOT/"requests.jsonl").read_text().splitlines()]
    ready=[]
    for r in rows:
        f=response/(r["request_id"]+".json")
        assert not f.exists(),"No implicit resume or overwrite of an existing response"
        tokens=processor.apply_chat_template([{"role":"user","content":[{"type":"text","text":r["prompt"]}]}],
               add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt",enable_thinking=False)
        assert tokens["input_ids"].shape[1]<=4096
        ready.append((r,tokens,f))
    # Fixed task/length order; no response-dependent selection.
    ready.sort(key=lambda x:(x[0]["task"],x[1]["input_ids"].shape[1],x[0]["request_id"]))
    batches=[ready[k:k+8] for k in range(0,len(ready),8)]
    selected=[b for i,b in enumerate(batches) if i%3==shard]
    assigned=[r["request_id"] for b in selected for r,_,_ in b]
    assert len(assigned)==24
    cfg["assigned_request_ids"]=assigned;save(out/"runtime.json",cfg)
    t0=time.time()
    for group in selected:
        width=max(t["input_ids"].shape[1] for _,t,_ in group)
        inputs={key:torch.cat([torch.nn.functional.pad(t[key],(width-t[key].shape[1],0),
                      value=processor.tokenizer.pad_token_id if key=="input_ids" else 0) for _,t,_ in group])
                for key in group[0][1]}
        with torch.inference_mode():pred=model.generate(**inputs,do_sample=False,max_new_tokens=512)
        eos=model.generation_config.eos_token_id;ends=set(eos if isinstance(eos,list) else [eos])
        for (r,t,f),ids in zip(group,pred[:,width:].tolist()):
            end=next((i+1 for i,n in enumerate(ids) if n in ends),len(ids));ids=ids[:end]
            save(f,{key:v for key,v in r.items() if key!="prompt"}|dict(
                 raw_response=processor.tokenizer.decode(ids,skip_special_tokens=True),output_ids=ids,output_tokens=len(ids),
                 input_tokens=t["input_ids"].shape[1],input_ids_sha256=hashlib.sha256(json.dumps(t["input_ids"][0].tolist()).encode()).hexdigest(),
                 runner_sha256=cfg["runner_sha256"],job=job))
        print("completed",len(list(response.glob("*.json"))),"/",len(assigned),"elapsed",round(time.time()-t0),flush=True)
        export()
    save(out/"completion.json",dict(job=job,shard=shard,requests=len(assigned),actual_files=len(list(response.glob("*.json"))),assigned_request_ids=assigned))


if __name__=="__main__":
    import sys
    if sys.argv[1]=="submit":
        assert not (ROOT/"submission.json").exists(),"Already submitted"
        py=Path.home()/"proteinvlm_smoke/.venv/bin/python"
        args=["sbatch","--parsable","--account=free","--partition=freecpuQ","--qos=normal","--nodes=1","--ntasks=1",
              "--array=0-2","--cpus-per-task=32","--mem=96G","--time=06:00:00","--job-name="+NAME,"--chdir="+str(ROOT),
              "--output="+str(ROOT/"slurm.%A_%a.log"),"--wrap="+shlex.join([str(py),"-B",str(Path(__file__)),"run"])]
        reply=subprocess.check_output(args,text=True).strip()
        save(ROOT/"submission.json",dict(job=reply,command=args,expected_gpu_seconds=0))
        print("SUBMITTED",reply)
    else:
        try:run()
        finally:export()
