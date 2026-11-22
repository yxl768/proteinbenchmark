"""Bounded real Qwen3.5-9B LoRA training profile, within the existing cumulative GPU cap."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parent
MODEL=Path.home()/"proteinvlm_smoke/models/qwen35_9b"
NAME="pb_strong_e6_profile_20261110"


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text())
def save(n,x):(ROOT/n).write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")


def export():
    tmp=ROOT/"profile_results.tmp"
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        for p in ROOT.glob("*.json"):z.write(p,p.name)
    tmp.replace(ROOT/"profile_results.zip")


def submit():
    assert not (ROOT/"submission.json").exists(),"Already submitted"
    sys.path.insert(0,str(Path.home()))
    import continue_strong_20261107 as guard
    assert sha(guard.__file__)=="1d6343937badacdeaee111fed1a8f59050549a3964b316cbfcbf9c97defcd98a"
    prior=guard.budget(0,"e6_profile_live_accounting.json")
    assert prior["total_GPU_seconds_actual_or_reserved"]+240<=guard.CAP
    save("reservation.json",dict(prior=prior,profile_max_GPU_seconds=240,
        projected_total=prior["total_GPU_seconds_actual_or_reserved"]+240))
    py=Path.home()/"proteinvlm_smoke/.venv/bin/python"
    args=["sbatch","--parsable","--account=free","--partition=gpu2Q,gpu4Q,gpu8Q","--qos=gpuq",
          "--nodes=1","--ntasks=1","--cpus-per-task=8","--gres=gpu:tesla:1","--mem=64G","--time=00:04:00",
          "--signal=USR1@20","--job-name="+NAME,"--chdir="+str(ROOT),"--output="+str(ROOT/"profile.%j.log"),
          "--wrap="+str(py)+" -B "+str(Path(__file__))+" run"]
    # Reuse the authorized account spelling from the successful prior submission.
    previous=read(Path.home()/"original_tasks_20261110/submission_20520403.json")
    prior_args=previous.get("args",previous.get("command",[]))
    old_account=next((x for x in prior_args if x.startswith("--account=")),None)
    if old_account:args[2]=old_account
    job=subprocess.check_output(args,text=True).strip();save("submission.json",dict(job=job,command=args))
    print("SUBMITTED",job,flush=True)


def run():
    started=time.monotonic();report=dict(job=os.environ["SLURM_JOB_ID"],status="started",scope="training cost profile only; not four completed training arms")
    signal.signal(signal.SIGUSR1,lambda *_:(_ for _ in ()).throw(TimeoutError("Slurm profile deadline")))
    try:
        import torch
        import transformers
        from torch import nn
        from torch.nn import functional as F
        assert torch.cuda.device_count()==1
        os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
        lock=read(ROOT/"packet.lock.json")
        assert sha(__file__)==lock["runner_sha256"] and sha(ROOT/"samples.json")==lock["samples_sha256"]
        for name,spec in read(ROOT/"base.lock.json")["files"].items():
            assert (MODEL/name).stat().st_size==spec["bytes"] and sha(MODEL/name)==spec["sha256"]
        torch.manual_seed(7);torch.set_num_threads(8)
        processor=transformers.AutoProcessor.from_pretrained(MODEL,local_files_only=True)
        model=transformers.Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
               device_map={"":"cuda:0"},local_files_only=True,trust_remote_code=False)
        model.requires_grad_(False)
        class LoRA(nn.Module):
            def __init__(self,base):
                super().__init__();self.base=base
                self.a=nn.Parameter(torch.empty(8,base.in_features,device="cuda",dtype=torch.float32))
                self.b=nn.Parameter(torch.zeros(base.out_features,8,device="cuda",dtype=torch.float32))
                nn.init.kaiming_uniform_(self.a,a=5**.5)
            def forward(self,x):return self.base(x)+(F.linear(F.linear(x.float(),self.a),self.b)*2).to(x.dtype)
        modules=dict(model.named_modules());layer_ids=sorted({int(n.split(".layers.",1)[1].split(".")[0]) for n in modules if ".layers." in n})
        last=set(layer_ids[-4:]);attached=[]
        for n,module in modules.items():
            if not isinstance(module,nn.Linear) or ".layers." not in n:continue
            idx=int(n.split(".layers.",1)[1].split(".")[0])
            if idx not in last or n.rsplit(".",1)[1] not in {"q_proj","v_proj","in_proj_qkv","in_proj_z"}:continue
            parent,attr=n.rsplit(".",1);setattr(modules[parent],attr,LoRA(module));attached.append(n)
        assert attached
        params=[p for p in model.parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW(params,lr=1e-4)
        model.train();model.config.use_cache=False
        samples=read(ROOT/"samples.json")
        report.update(model_revision=lock["base_revision"],torch=str(torch.__version__),transformers=transformers.__version__,
            dtype="bfloat16",adapter_dtype="float32",rank=8,alpha=16,modules=attached,
            trainable_parameters=sum(p.numel() for p in params),loaded_seconds=time.monotonic()-started,
            runner_sha256=lock["runner_sha256"],samples_sha256=lock["samples_sha256"],steps=[])
        save("profile.json",report);torch.cuda.reset_peak_memory_stats()
        for sample in samples[:2]:
            prompt=processor.apply_chat_template([{"role":"user","content":[{"type":"text","text":sample["prompt"]}]}],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)
            pre=processor.tokenizer(prompt,add_special_tokens=False,return_tensors="pt")
            suffix=processor.tokenizer(sample["target"]+processor.tokenizer.eos_token,add_special_tokens=False,return_tensors="pt")
            ids=torch.cat([pre.input_ids,suffix.input_ids],dim=1).to("cuda")
            assert ids.shape[1]<=768
            labels=ids.clone();labels[:,:pre.input_ids.shape[1]]=-100
            optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();t=time.monotonic()
            loss=model(input_ids=ids,attention_mask=torch.ones_like(ids),labels=labels,use_cache=False).loss
            assert torch.isfinite(loss)
            loss.backward()
            assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0 for p in params)
            norm=torch.nn.utils.clip_grad_norm_(params,1.0);optimizer.step();torch.cuda.synchronize()
            report["steps"].append(dict(loss=float(loss.detach()),seconds=time.monotonic()-t,total_tokens=ids.shape[1],
                supervised_tokens=suffix.input_ids.shape[1],gradient_norm=float(norm),peak_cuda_bytes=torch.cuda.max_memory_allocated()))
            save("profile.json",report);print("TRAIN_STEP",report["steps"][-1],flush=True)
        report.update(status="completed",elapsed_seconds=time.monotonic()-started,
                      adapter_nonzero_B=sum(int(p.detach().count_nonzero()) for n,p in model.named_parameters() if n.endswith(".b")))
    except BaseException as e:
        report.update(status="failed",error_type=type(e).__name__,error=str(e),elapsed_seconds=time.monotonic()-started)
        save("profile.json",report);raise
    finally:save("profile.json",report);export()


if __name__=="__main__":
    if sys.argv[1]=="submit":submit()
    else:run()
