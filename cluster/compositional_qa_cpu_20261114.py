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
NAME="pb_composition_20261114"
SHARD=int(os.environ.get("SLURM_ARRAY_TASK_ID","0"))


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
    out=ROOT/("results_"+str(SHARD));dst=ROOT/("compositional_results_"+str(SHARD)+".zip");tmp=dst.with_suffix(".tmp")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*.json")):z.write(p,p.relative_to(ROOT).as_posix())
        for name in ("submission.json","packet.lock.json"):
            if (ROOT/name).exists():z.write(ROOT/name,name)
    tmp.replace(dst)


def run():
    assert os.environ["SLURM_JOB_PARTITION"]=="freecpuQ" and os.environ["SLURM_JOB_NAME"]==NAME
    os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS=os.environ["SLURM_CPUS_PER_TASK"])
    out=ROOT/("results_"+str(SHARD));out.mkdir(exist_ok=True)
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
             runner_sha256=sha(__file__),requests_sha256=lock["requests_sha256"],max_new_tokens=256,batch=8)
    save(out/"runtime.json",cfg)
    all_rows=[json.loads(s) for s in (ROOT/"requests.jsonl").read_text().splitlines()]
    rows=[r for i,r in enumerate(all_rows) if i%2==SHARD]
    ready=[]
    for r in rows:
        f=response/(r["request_id"]+".json")
        if f.exists():assert load(f)["prompt_sha256"]==r["prompt_sha256"];continue
        tokens=processor.apply_chat_template([{"role":"user","content":[{"type":"text","text":r["prompt"]}]}],
               add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt",enable_thinking=False)
        assert tokens["input_ids"].shape[1]<=4096
        ready.append((r,tokens,f))
    # Fixed task/length order; no response-dependent selection.
    ready.sort(key=lambda x:(x[0]["task"],x[1]["input_ids"].shape[1],x[0]["request_id"]))
    t0=time.time()
    for k in range(0,len(ready),8):
        group=ready[k:k+8];width=max(t["input_ids"].shape[1] for _,t,_ in group)
        inputs={key:torch.cat([torch.nn.functional.pad(t[key],(width-t[key].shape[1],0),
                      value=processor.tokenizer.pad_token_id if key=="input_ids" else 0) for _,t,_ in group])
                for key in group[0][1]}
        with torch.inference_mode():pred=model.generate(**inputs,do_sample=False,max_new_tokens=256)
        eos=model.generation_config.eos_token_id;ends=set(eos if isinstance(eos,list) else [eos])
        for (r,t,f),ids in zip(group,pred[:,width:].tolist()):
            end=next((i+1 for i,n in enumerate(ids) if n in ends),len(ids));ids=ids[:end]
            save(f,{key:v for key,v in r.items() if key!="prompt"}|dict(
                 raw_response=processor.tokenizer.decode(ids,skip_special_tokens=True),output_ids=ids,output_tokens=len(ids),
                 input_tokens=t["input_ids"].shape[1],input_ids_sha256=hashlib.sha256(json.dumps(t["input_ids"][0].tolist()).encode()).hexdigest(),
                 runner_sha256=cfg["runner_sha256"],job=job))
        print("completed",len(list(response.glob("*.json"))),"/",len(rows),"elapsed",round(time.time()-t0),flush=True)
        export()
    save(out/"completion.json",dict(job=job,requests=len(rows),actual_files=len(list(response.glob("*.json")))))


if __name__=="__main__":
    import sys
    if sys.argv[1]=="submit":
        assert not (ROOT/"submission.json").exists(),"Already submitted"
        py=Path.home()/"proteinvlm_smoke/.venv/bin/python"
        args=["sbatch","--parsable","--array=0-1","--account=free","--partition=freecpuQ","--qos=normal","--nodes=1","--ntasks=1",
              "--cpus-per-task=32","--mem=96G","--time=06:00:00","--job-name="+NAME,"--chdir="+str(ROOT),
              "--output="+str(ROOT/"slurm.%A_%a.log"),"--wrap="+shlex.join([str(py),"-B",str(Path(__file__)),"run"])]
        reply=subprocess.check_output(args,text=True).strip()
        save(ROOT/"submission.json",dict(job=reply,command=args,expected_gpu_seconds=0))
        print("SUBMITTED",reply)
    else:
        try:run()
        finally:export()
