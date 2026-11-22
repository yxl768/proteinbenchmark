"""Audited native architecture adapter, no web server or original training code.

Official class definitions and preprocessing are taken from the pinned source.
Changes are only path/argument plumbing and deterministic generation controls.
Unsupported input is rejected instead of silently truncated/renumbered.
"""
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from .io import ROOT,sha256

class NativeBase:
    def __init__(self,args):
        import torch
        import transformers
        import peft
        if not torch.cuda.is_available(): raise RuntimeError("Native inference must run in an allocated GPU job")
        self.torch=torch
        root=Path(args.prot2chat_root).resolve()
        source=root/"upstream/prot2chat"
        weights=root/"checkpoint/zcw51699/prot2chat"
        if not (source/"demo.py").is_file() or not (weights/"base_model/config.json").is_file():
            raise ValueError("Pinned author source/checkpoint not staged")
        # Compile only the two audited architecture classes, never Flask/server/training entrypoints.
        tree=ast.parse((source/"demo.py").read_text(encoding="utf-8"))
        classes=[node for node in tree.body if isinstance(node,ast.ClassDef) and node.name in ("DynamicPositionalEncoding","ProteinStructureSequenceAdapter")]
        if len(classes)!=2: raise ValueError("Unexpected native architecture source")
        namespace={"torch":torch,"nn":torch.nn,"math":math}
        exec(compile(ast.Module(body=classes,type_ignores=[]),str(source/"demo.py"),"exec"),namespace)
        # Preserve native FP32; reserve device memory for the adapter, features and generation.
        memory={i: int(torch.cuda.get_device_properties(i).total_memory)-4*1024**3
                for i in range(torch.cuda.device_count())}
        self.model=transformers.AutoModelForCausalLM.from_pretrained(str(weights/"base_model"),local_files_only=True,trust_remote_code=False,torch_dtype=torch.float32,device_map="auto",max_memory=memory)
        if any(p.device.type != 'cuda' for p in self.model.parameters()):
            raise RuntimeError('Native model must fit allocated GPUs; no silent CPU/disk offload')
        config=peft.LoraConfig(r=8,lora_alpha=16,target_modules=["q_proj","v_proj"],inference_mode=False,lora_dropout=.1,bias="none",task_type="CAUSAL_LM")
        self.model=peft.PeftModel.from_pretrained(self.model,str(weights/"lora_weight/lora_weights_1_400000.pth"),config=config,is_trainable=False).eval()
        self.tokenizer=transformers.AutoTokenizer.from_pretrained(str(weights/"base_model"),local_files_only=True,trust_remote_code=False)
        self.device=self.model.get_input_embeddings().weight.device
        self.adapter=namespace["ProteinStructureSequenceAdapter"](input_dim=1152,output_dim=4096,num_heads=16,num_queries=256,max_len=512).to(self.device).eval()
        checkpoint=torch.load(weights/"adapter_model_and_optimizer_1_400000.pth",map_location="cpu",weights_only=True)
        self.adapter.load_state_dict(checkpoint["adapter_model_weight"]); del checkpoint
        # Preserve official preprocessing; only replace its hard-coded author path.
        prep=ast.parse((source/"preprocess.py").read_text(encoding="utf-8"))
        replacements=0
        for node in ast.walk(prep):
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="dir_path" for t in node.targets):
                node.value=ast.Constant(str(weights)+"/"); replacements+=1
        if replacements!=1: raise ValueError("Unexpected official preprocessing path binding")
        sys.path.insert(0,str(weights))
        prep_namespace={"__name__":"prot2chat_pinned_preprocess","__file__":str(source/"preprocess.py")}
        argv=sys.argv
        try:
            sys.argv=["preprocess.py"]
            exec(compile(ast.fix_missing_locations(prep),str(source/"preprocess.py"),"exec"),prep_namespace)
        finally: sys.argv=argv
        self.preprocess=prep_namespace["get_mpnn_emb"]
        self.max_new_tokens=args.max_new_tokens;self.max_input_tokens=args.max_input_tokens
        self.cache={}
        self.input_tensor_cache={}
        self.current_inputs=[]
        self.hooks=[]
        for index in range(1,10):
            module=self.preprocess.__globals__[f"model_{index}"]
            self.hooks.append(module.register_forward_pre_hook(self._capture(index)))
        self.metadata={"model_class":"native_Prot2Chat_Llama_8B_9ProteinMPNN_adapter","dtype":"torch.float32", "torch":torch.__version__,"transformers":transformers.__version__,"peft":peft.__version__,
            "git_commit":"c6817c855cdae60074577425e4733f3219c634c2","hf_revision":"4fc1786068e775cb1bf176521932ab42c55724f2",
            "demo_source_sha256":sha256(source/"demo.py"),"preprocess_source_sha256":sha256(source/"preprocess.py"),
            "adaptation":"path and argv plumbing; official architecture; FP32 native precision; deterministic do_sample=False; no training",
            "cache_key":"PDB SHA256 + fixed feature seed; never sequence identity alone","maximum_structure_residues":512}

    @staticmethod
    def tensor_record(tensor):
        value=tensor.detach().contiguous().cpu()
        return {"shape":list(value.shape),"dtype":str(value.dtype),
                "sha256":hashlib.sha256(value.numpy().tobytes()).hexdigest()}

    def _encode(self, transport):
        torch=self.torch
        path=(ROOT/transport["pdb_path"]).resolve()
        if not path.is_relative_to(ROOT/"model_inputs/prot2chat"):
            raise ValueError("Structure transport outside allowed directory")
        digest=sha256(path)
        if digest!=transport["pdb_sha256"] or not 0<transport["sequence_length"]<=512:
            raise ValueError("Structure identity or length changed")
        hit=digest in self.cache
        if hit:
            vector=self.cache[digest].to(self.device)
        else:
            import random
            import numpy as np
            random.seed(20261008);np.random.seed(20261008)
            torch.manual_seed(20261008);torch.cuda.manual_seed_all(20261008)
            self.current_inputs=[]
            with torch.inference_mode():vector=self.preprocess(str(path)).unsqueeze(0).to(self.device)
            if list(vector.shape)!=[1,transport["sequence_length"],1152] or len(self.current_inputs)!=9:
                raise ValueError("Native feature shape or number of encoder observations differs")
            self.input_tensor_cache[digest]=self.current_inputs
            self.cache[digest]=vector.cpu()
        observed={"pdb_sha256":digest,"cache_hit":hit,"actual_encoder_inputs":self.input_tensor_cache[digest],
                  "encoder_feature_shape":list(vector.shape),
                  "encoder_feature_sha256":self.tensor_record(vector.float())["sha256"]}
        return vector,observed

    def __call__(self,prompt,transport=None):
        torch=self.torch
        inputs=self.tokenizer(f"Human: {prompt}\nAssistant: ",return_tensors="pt").to(self.device)
        if inputs.input_ids.shape[-1]+(256 if transport else 0)>self.max_input_tokens:
            raise ValueError("Native context limit exceeded; not truncated")
        usage={"input_tokens":int(inputs.input_ids.shape[-1]),"structure_tokens":0,"cache_hit":False,
               "text_input_ids":self.tensor_record(inputs.input_ids),"input_truncation":False}
        with torch.inference_mode():
            inputs_embeds=self.model.get_input_embeddings()(inputs.input_ids)
            attention=inputs.attention_mask
            if transport:
                vector,observed=self._encode(transport)
                usage.update(observed)
                hidden=self.model(inputs.input_ids,attention_mask=inputs.attention_mask,output_hidden_states=True).hidden_states[-1][:,-1,:].to(self.device)
                protein_embedding=self.adapter(vector,hidden)
                usage["adapter_feature"]=self.tensor_record(protein_embedding.float())
                inputs_embeds=torch.cat([protein_embedding,inputs_embeds],dim=1)
                attention=torch.cat([torch.ones(protein_embedding.shape[:2],device=self.device),attention],dim=1)
                usage["structure_tokens"]=256
            generated=self.model.generate(inputs_embeds=inputs_embeds,attention_mask=attention,pad_token_id=self.tokenizer.eos_token_id,
                max_new_tokens=self.max_new_tokens,do_sample=False)
        raw=self.tokenizer.decode(generated[0],skip_special_tokens=True)
        if "Assistant:" in raw:raw=raw.split("Assistant:",1)[1].strip()
        usage["output_tokens"]=int(generated.shape[-1])
        usage["gpu_peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
        return raw,usage

    def _capture(self,index):
        def record(module,inputs):
            names=("coordinates","sequence","mask","chain_mask","residue_idx","chain_encoding","random_order")
            if len(inputs)!=len(names):raise ValueError("Unexpected official ProteinMPNN forward signature")
            self.current_inputs.append({"encoder":index,"tensors":{name:self.tensor_record(t) for name,t in zip(names,inputs)}})
        return record

    def audit_structure(self,transport):
        _,observed=self._encode(transport)
        return observed
