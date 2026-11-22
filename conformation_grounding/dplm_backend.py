"""Pinned native DPLM architecture with registry-only plumbing, frozen CPU inference."""
from __future__ import annotations
import ast
from pathlib import Path
import sys
from .io import ROOT,load,sha256

def load_model():
    import torch
    import transformers.models.esm.modeling_esm as base
    from transformers import EsmConfig
    lock=load(ROOT/'resources/dplm_source/source.lock.json')
    name='src/byprot/models/dplm2/modules/dplm2_modeling_esm.py'; path=ROOT/'resources/dplm_source'/name
    if sha256(path)!=lock['files'][name]: raise ValueError('Official DPLM architecture changed')
    tree=ast.parse(path.read_text(encoding='utf-8'))
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef)]
    expected={'ModifiedRotaryEmbedding','ModifiedEsmSelfAttention','ModifiedEsmAttention','ModifiedEsmLayer',
              'ModifiedEsmEncoder','ModifiedEsmModel','EsmForDPLM2'}
    if {c.name for c in classes}!=expected: raise ValueError('Unexpected official architecture classes')
    import typing
    import math
    import numpy as np
    namespace=dict(vars(base)); namespace.update(vars(typing)); namespace.update(F=torch.nn.functional,nn=torch.nn,torch=torch,math=math,np=np)
    namespace['register_model']=lambda name:lambda cls:cls
    exec(compile(ast.Module(body=classes,type_ignores=[]),str(path),'exec'),namespace)
    stage=load(ROOT/'resources/dplm2_150m/staging.json')
    for r in stage['files']:
        if sha256(ROOT/r['path'])!=r['sha256']: raise ValueError('DPLM checkpoint changed')
    config=EsmConfig.from_json_file(str(ROOT/'resources/dplm2_150m/config.json'))
    model=namespace['EsmForDPLM2'](config).eval()
    model.load_state_dict(torch.load(ROOT/'resources/dplm2_150m/pytorch_model.bin',map_location='cpu',weights_only=True,mmap=True),strict=True,assign=True)
    for p in model.parameters(): p.requires_grad_(False)
    return model,{'source_commit':lock['commit'],'architecture_source_sha256':lock['files'][name],
                  'checkpoint_revision':stage['revision'],'checkpoint_sha256':next(r['sha256'] for r in stage['files'] if r['path'].endswith('.bin')),
                  'architecture_adaptation':'AST loads audited official architecture classes; registry decorator is identity; no forward/weights changes'}

def forward_hidden(model,input_ids):
    import torch
    mask=input_ids.ne(model.pad_id); type_ids=input_ids.lt(33).long()
    # This intentionally follows the author's wrapper, including its initial embedding call.
    embeddings=model.esm.embeddings(input_ids,attention_mask=mask)
    bias=model.esm.get_extended_attention_mask(mask,input_ids.shape).repeat(1,model.config.num_attention_heads,input_ids.shape[1],1)
    return model.esm(input_ids=input_ids,inputs_embeds=embeddings,attention_mask=bias,type_ids=type_ids)[0]

def sequence_ids(sequence):
    import torch
    tokens=(ROOT/'resources/dplm2_150m/vocab.txt').read_text(encoding='utf-8').splitlines(); vocab={s:i for i,s in enumerate(tokens)}
    # Empty supplied structure: full masked structure track, not predicted or invented coordinates.
    struct=[vocab['<cls_struct>']]+[vocab['<mask_struct>']]*len(sequence)+[vocab['<eos_struct>']]
    aa=[vocab['<cls_aa>']]+[vocab[s] for s in sequence]+[vocab['<eos_aa>']]
    return torch.tensor([struct+aa])

def sequence_smoke():
    import torch
    import time
    from .io import dump,stamp
    output=ROOT/'experiments/dplm2_sequence_interface_smoke_v1.json'
    if output.exists(): raise SystemExit('Smoke diagnostic is immutable')
    torch.set_num_threads(4); start=time.perf_counter(); model,metadata=load_model()
    sequence=load(ROOT/'structures/normalized/pair_0030.json')['sequence']; ids=sequence_ids(sequence)
    with torch.inference_mode():
        hidden=forward_hidden(model,ids); hidden2=forward_hidden(model,ids)
        embeds=model.esm.embeddings(ids,attention_mask=ids.ne(model.pad_id))
        bias=model.esm.get_extended_attention_mask(ids.ne(model.pad_id),ids.shape).repeat(1,model.config.num_attention_heads,ids.shape[1],1)
        native=model(input_ids=ids,inputs_embeds=embeds,attention_mask=bias,type_ids=ids.lt(33).long())['last_hidden_state']
    if not torch.isfinite(hidden).all(): raise ValueError('Nonfinite native DPLM representation')
    dump(output,{'created_at_utc':stamp(),'status':'real DPLM2 sequence-only interface smoke completed; native structure inference not yet covered',
        **metadata,'shape':list(hidden.shape),'same_input_repeat_max_abs_difference':float((hidden-hidden2).abs().max()),
        'feature_forward_vs_native_full_forward_max_abs_difference':float((hidden-native).abs().max()),
        'CPU_seconds':time.perf_counter()-start,'GPU_hours':0,'test_candidate_samples_used':0})
    print('Native DPLM sequence smoke',hidden.shape,'seconds',time.perf_counter()-start)

if __name__=='__main__': sequence_smoke()
