"""Full FP32 Prot2Chat conditional option probabilities on the two existing legacy development questions."""
import ast
from collections import defaultdict
import hashlib
import math
from pathlib import Path
import random
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from transformers import AutoTokenizer, LlamaConfig, __version__ as transformers_version
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm

from baselines.prot2chat_encoder_audit import ASSETS, cpu_preprocessor
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl
from conformation_grounding.prompts import parse_payload
from evaluation.offline_representation import require


DATA = ROOT / "experiments/ai_followup_20261109"
OUT = ROOT / "review/ai_followup_20261109"
PACK = ROOT / "deliverables/week3_native_20261029"
ASSET_MANIFEST = ROOT / "deliverables/native_evaluation_20261027/native_assets_expected.json"
ARCHIVE = ROOT / "review/prot2chat_diagnostics_20261108/cpu/responses.jsonl"
WEIGHTS = ASSETS / "checkpoint/zcw51699/prot2chat"
BASE = WEIGHTS / "base_model"
LORA = WEIGHTS / "lora_weight/lora_weights_1_400000.pth"
CONTROL_IDS = ("O58276_project_frozen_greedy","pair_0030_q01_plain_A","pair_0030_q01_plain_B")


def digest(x):
    return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()


def lock_inputs(tokenizer):
    spec = load(DATA/"choice_protocol.json")
    paths, rows = {}, []
    for r in read_jsonl(PACK/"requests.jsonl"):
        if r["condition"] != "native_structure":
            continue
        ref = r["transport"]
        path = PACK/ref["pdb_path"]
        require(sha256(path) == ref["pdb_sha256"] and r["pool"] == "legacy_development", "Development PDB mismatch")
        paths[ref["pdb_sha256"]] = path
        pos = [int(a.split(":")[1]) for a in parse_payload(r["prompt"])["query_atoms"]]
        for order,options in spec["orders"].items():
            prompt = spec["prompt_template"].format(p=pos[0],q=pos[1],options=options)
            rows.append(dict(id=r["question_id"]+"/"+r["state"]+"/"+order, question_id=r["question_id"],state=r["state"],
                    pdb_sha256=ref["pdb_sha256"],order=order,positions=pos,prompt=prompt,request_id=r["request_id"]))
    require(len(rows)==8 and len(paths)==2, "Unexpected development set")
    controls = {r["id"]:r for r in read_jsonl(ARCHIVE) if r["id"] in CONTROL_IDS}
    require(set(controls) == set(CONTROL_IDS), "Greedy controls missing")
    author = ASSETS/"upstream/prot2chat/pdbs/O58276.pdb"
    paths[sha256(author)] = author
    for r in controls.values():
        require(r["pdb_sha256"] in paths and r["decoding"] == "frozen_greedy", "Wrong archived control")
    texts = sorted({r["prompt"] for r in [*rows,*controls.values()]})
    ids = {p:tokenizer("Human: "+p+"\nAssistant: ", return_tensors="pt").input_ids[0] for p in texts}
    for r in controls.values():
        require(digest(ids[r["prompt"]]) == r["trace"]["question_ids"]["sha256"], "Prior input token IDs differ")
    options = {s:[] for s in ("A","B")}
    for letter in options:
        for text in (letter, " "+letter):
            token = tokenizer.encode(text,add_special_tokens=False)
            require(len(token)==1 and tokenizer.decode(token)==text, "Non-single-token option")
            options[letter].append(token[0])
    require(len(set(options["A"]+options["B"]))==4, "Overlapping option tokens")
    file = DATA/"choice_inputs.json"
    inputs = dict(requests=rows,protocol_sha256=sha256(DATA/"choice_protocol.json"),reference_sha256=sha256(ARCHIVE),
                  code_sha256=sha256(__file__), asset_manifest_sha256=sha256(ASSET_MANIFEST), control_ids=list(CONTROL_IDS),
                  options=options, prompt_ids_sha256={p:digest(v) for p,v in ids.items()})
    if file.exists():
        require(load(file)["inputs"]==inputs, "Conditional experiment inputs changed")
    else:
        dump(file, {"locked_at_utc":stamp(),"inputs":inputs})
    return rows, paths, controls, ids, options


def validate_weights():
    manifest = load(ASSET_MANIFEST)["files"]
    for name, tag in manifest.items():
        source = ASSETS/name
        require(source.stat().st_size == tag["bytes"], "Weight size mismatch")
        with source.open("rb") as stream:
            require(hashlib.file_digest(stream,"sha256").hexdigest()==tag["sha256"], "Asset changed: "+name)
    return len(manifest)


class LayerReader:
    """Run official full decoder layers sequentially while holding only one FP32 layer's weights in RAM."""
    def __init__(self):
        self.config = LlamaConfig.from_pretrained(str(BASE),local_files_only=True)
        self.config._attn_implementation = "sdpa"
        self.index = load(BASE/"model.safetensors.index.json")["weight_map"]
        lconfig = load(LORA/"adapter_config.json")
        require(set(lconfig["target_modules"]) == {"q_proj","v_proj"} and lconfig["r"] == 8 and lconfig["lora_alpha"] == 16
                and not any(lconfig[k] for k in ("use_dora","use_rslora","rank_pattern","alpha_pattern","fan_in_fan_out"))
                and lconfig["bias"] == "none", "Unsupported LoRA configuration")
        self.scale = lconfig["lora_alpha"]/lconfig["r"]
        with safe_open(str(LORA/"adapter_model.safetensors"),framework="pt") as f:
            self.lora = {k:f.get_tensor(k).float() for k in f.keys()}
        require(len(self.lora)==4*self.config.num_hidden_layers and self.config.num_hidden_layers==32, "Wrong LoRA weights")
        self.last_norm = LlamaRMSNorm(self.config.hidden_size,eps=self.config.rms_norm_eps)
        self.last_norm.weight = nn.Parameter(self.base_tensor("model.norm.weight").float(),requires_grad=False)

    def base_tensor(self, k):
        with safe_open(str(BASE/self.index[k]),framework="pt") as f:
            return f.get_tensor(k)

    def embeddings(self, ids):
        return self.base_tensor("model.embed_tokens.weight").index_select(0,ids).float()

    def read_layer(self, i):
        prefix = f"model.layers.{i}."
        with patch.object(nn.Linear,"reset_parameters",lambda module: None):
            layer = LlamaDecoderLayer(self.config,i)
        weights = {k:self.base_tensor(prefix+k).float() for k in layer.state_dict()}
        layer.load_state_dict(weights,strict=True,assign=True)
        for name in ("q_proj","v_proj"):
            base = f"base_model.model.{prefix}self_attn.{name}.lora_"
            a,b = self.lora[base+"A.weight"],self.lora[base+"B.weight"]
            def residual(_module, args, result, down=a, up=b):
                return result + F.linear(F.linear(args[0],down),up)*self.scale
            getattr(layer.self_attn,name).register_forward_hook(residual)
        return layer.eval()

    def forwards(self, entries, targets, phase):
        states = {k:v.unsqueeze(0) for k,v in entries.items()}
        positions, masks = {}, {}
        for x in states.values():
            n = x.shape[1]
            positions[n] = torch.arange(n).unsqueeze(0)
            masks[n] = torch.full((n,n),torch.finfo(torch.float32).min).triu(1)[None,None]
        for i in range(self.config.num_hidden_layers):
            layer = self.read_layer(i)
            for key,x in states.items():
                n = x.shape[1]
                states[key] = layer(x,attention_mask=masks[n],position_ids=positions[n],use_cache=False)[0]
            del layer
            if (i+1)%8 == 0:
                print(phase, str(i+1)+"/32 layers", flush=True)
        return {k:self.last_norm(v[0,targets[k]]) for k,v in states.items()}

    def logits(self, hidden):
        head = self.base_tensor("lm_head.weight")
        return torch.cat([F.linear(hidden,t.float()) for t in head.split(2048)],dim=-1)


def native_prefixes(paths, rows, hidden, controls):
    forward, branches = cpu_preprocessor(ASSETS,torch)
    require(len(branches)==9, "Wrong protein encoder count")
    feats = {}
    for k,path in paths.items():
        random.seed(20261008)
        np.random.seed(20261008)
        torch.manual_seed(20261008)
        feats[k] = forward(str(path)).unsqueeze(0)
        require(feats[k].dtype==torch.float32 and feats[k].shape[-1]==1152 and feats[k].shape[1]<=512
                and torch.isfinite(feats[k]).all().item(), "Invalid protein feature")
    src = ASSETS/"upstream/prot2chat/demo.py"
    names = {"DynamicPositionalEncoding","ProteinStructureSequenceAdapter"}
    cls = [n for n in ast.parse(src.read_text(encoding="utf-8")).body if isinstance(n, ast.ClassDef) and n.name in names]
    require({n.name for n in cls}==names, "Missing original adapter classes")
    namespace = dict(nn=nn,torch=torch,math=math)
    exec(compile(ast.Module(body=cls,type_ignores=[]),str(src),"exec"),namespace)
    with patch.object(nn.Linear,"reset_parameters",lambda module:None):
        adapter = namespace["ProteinStructureSequenceAdapter"](1152,4096,16,256,512).eval()
    checkpoint = torch.load(WEIGHTS/"adapter_model_and_optimizer_1_400000.pth",map_location="cpu",mmap=True,weights_only=True)
    adapter.load_state_dict(checkpoint["adapter_model_weight"],strict=True,assign=True)
    prefixes = {r["id"]:adapter(feats[r["pdb_sha256"]],hidden[r["prompt"]][0:1])[0] for r in [*rows,*controls.values()]}
    trace = {r["id"]:{"local_feature_sha256":digest(feats[r["pdb_sha256"]]),"archived_feature_sha256":r["trace"]["encoder_feature"]["sha256"],
                      "local_adapter_sha256":digest(prefixes[r["id"]]),"archived_adapter_sha256":r["trace"]["adapter_output"]["sha256"]}
             for r in controls.values()}
    return prefixes, trace


def summary_logits(vector, options, tokenizer):
    norm = vector.double().logsumexp(0)
    masses = {c:vector[ix].double().logsumexp(0) for c,ix in options.items()}
    top = int(vector.argmax())
    return dict(log_odds_A_over_B=float(masses["A"]-masses["B"]),option_mass=float(torch.exp(torch.stack(list(masses.values())).logsumexp(0)-norm)),
                top_token_id=top,top_token_text=tokenizer.decode([top]),top_probability=float((vector[top].double()-norm).exp()),
                option_logits={part:{str(i):float(vector[i]) for i in ix} for part,ix in options.items()},log_partition=float(norm))


def main():
    started = time.perf_counter()
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(str(BASE),local_files_only=True,trust_remote_code=False)
    rows,paths,controls,ids,options = lock_inputs(tokenizer)
    assets = validate_weights()
    print("Verified all",assets,"published assets. Starting full FP32 model.",flush=True)
    model = LayerReader()
    bos = torch.tensor([tokenizer.bos_token_id])
    embed = {p:model.embeddings(torch.cat((t,bos))) for p,t in ids.items()}
    text = model.forwards(embed,{p:[len(ids[p])-1,len(ids[p])] for p in ids},"question")
    prefixes, trace = native_prefixes(paths,rows,text,controls)
    combined, extract = {}, {}
    for r in [*rows,*controls.values()]:
        key, p = r["id"],r["prompt"]
        prefix = prefixes[key]
        require(prefix.shape==(256,4096), "Wrong adapter prefix")
        first = 256 + len(ids[p]) - 1
        if key in controls:
            ref = torch.tensor(r["trace"]["output_ids"])
            combined[key] = torch.cat((prefix,embed[p][:-1],model.embeddings(ref[:-1])))
            extract[key] = list(range(first,first+len(ref)))
        else:
            combined[key] = torch.cat((prefix,embed[p]))
            extract[key] = [first,first+1]
    result = model.forwards(combined,extract,"native+question")
    values = {**result,**{"text/"+p:text[p] for p in {r["prompt"] for r in rows}}}
    ordered = sorted(values)
    vectors = model.logits(torch.cat([values[k] for k in ordered]))
    logits = dict(zip(ordered,vectors.split([len(values[k]) for k in ordered]),strict=True))
    anchors = []
    for k,ref in controls.items():
        expected = ref["trace"]["output_ids"]
        got = logits[k].argmax(-1).tolist()
        anchors.append(dict(control=k,expected=expected,actual=got,matches=sum(a==b for a,b in zip(expected,got,strict=True)),
                            exact=expected==got,**trace[k]))
    gate = all(r["exact"] for r in anchors)
    dump(OUT/"choice_validation.json", {"passed":gate,"controls":anchors,"assets_verified":assets,"model":"FP32, 32 streamed Llama layers, residual q/v LoRA",
         "torch":str(torch.__version__),"transformers":transformers_version,"cpu_threads":torch.get_num_threads(),
         "cpu_elapsed_seconds":time.perf_counter()-started,"protocol_sha256":sha256(DATA/"choice_protocol.json"),"input_lock_sha256":sha256(DATA/"choice_inputs.json")})
    print("Archived greedy tokens",[(r["matches"],len(r["expected"])) for r in anchors],flush=True)
    require(gate,"Archived greedy controls not reproduced. Conditional scores withheld.")
    outputs = []
    for r in rows:
        for form, key in (("native",r["id"]),("text_only","text/"+r["prompt"])):
            outputs.append(dict(request=r["id"],question_id=r["question_id"],state=r["state"],positions=r["positions"],order=r["order"],
                 form=form,pdb_sha256=r["pdb_sha256"] if form=="native" else None,
                 **{mode:summary_logits(v,options,tokenizer) for mode,v in zip(("next","after_bos"),logits[key],strict=True)}))
    write_jsonl(OUT/"choice_logits.jsonl",outputs)
    print("Saved conditional scores",len(outputs),flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
