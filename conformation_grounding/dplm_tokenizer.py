"""Frozen native tokenizer ENCODING ONLY, no OpenFold decoder or sequence generation."""
from __future__ import annotations
import argparse
import importlib.util
import sys
from .io import ROOT,load,sha256

class NativeDPLMTokenizer:
    def __init__(self):
        import torch
        # Keep fair-esm separate; never overwrite the ESM3 distribution.
        vendor=ROOT/'resources/fair_esm_runtime'
        if any(k=='esm' or k.startswith('esm.') for k in sys.modules): raise ValueError('ESM namespace already selected; use a separate process')
        sys.path.insert(0,str(vendor))
        import esm
        from esm.inverse_folding.gvp_transformer_encoder import GVPTransformerEncoder
        if not esm.__file__.startswith(str(vendor)): raise ValueError('Unexpected fair-esm namespace')
        native=load(ROOT/'resources/esm_if1/staging.json'); path=ROOT/native['path']
        if sha256(path)!=native['sha256']: raise ValueError('IF1 architecture source changed')
        # Namespace is a passive standard-library data container, the only explicit extra pickle type allowed.
        with torch.serialization.safe_globals([argparse.Namespace]):
            checkpoint=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        args=checkpoint['args']; del checkpoint
        self.args={k:v for k,v in vars(args).items() if k.startswith('gvp_') or k in ('arch','encoder_embed_dim','encoder_ffn_embed_dim','encoder_attention_heads','encoder_layers','dropout','attention_dropout')}
        alphabet=esm.Alphabet.from_architecture(args.arch)
        embed=torch.nn.Embedding(len(alphabet),args.encoder_embed_dim,padding_idx=alphabet.padding_idx)
        self.encoder=GVPTransformerEncoder(args,alphabet,embed).eval()
        self.pre_quant=torch.nn.Sequential(torch.nn.LayerNorm(args.encoder_embed_dim),torch.nn.Linear(args.encoder_embed_dim,13),torch.nn.ReLU(),torch.nn.Linear(13,13)).eval()
        source=ROOT/'resources/dplm_source'; lock=load(source/'source.lock.json')
        lfq_name='src/byprot/models/structok/modules/lfq.py'; lfq_path=source/lfq_name
        if sha256(lfq_path)!=lock['files'][lfq_name]: raise ValueError('Official LFQ source changed')
        spec=importlib.util.spec_from_file_location('dplm_pinned_lfq',lfq_path); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        self.quantizer=module.LFQ(dim=13,codebook_size=8192,entropy_loss_weight=.1,commitment_loss_weight=.25).eval()
        stage=load(ROOT/'resources/dplm_struct_tokenizer/staging.json')
        record=next(r for r in stage['files'] if r['path'].endswith('.ckpt')); path=ROOT/record['path']
        if sha256(path)!=record['sha256']: raise ValueError('Native tokenizer checkpoint changed')
        state=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        encoder_state={k[len('encoder.encoder.'):]:v for k,v in state.items() if k.startswith('encoder.encoder.')}
        pre_quant_state={k[len('pre_quant.'):]:v for k,v in state.items() if k.startswith('pre_quant.')}
        self.encoder.load_state_dict(encoder_state,strict=True,assign=True); self.pre_quant.load_state_dict(pre_quant_state,strict=True,assign=True)
        # LFQ has no trained parameters or persistent buffers; do not quietly ignore trained quantizer weights.
        if any(k.startswith('quantize.') for k in state): raise ValueError('Unexpected learned LFQ checkpoint state')
        self.metadata={'tokenizer_revision':stage['revision'],'tokenizer_checkpoint_sha256':record['sha256'],
            'architecture_args_source_sha256':native['sha256'],'encoder_args':self.args,'fair_esm_version':esm.__version__,
            'fair_esm_encoder_source_sha256':sha256(vendor/'esm/inverse_folding/gvp_transformer_encoder.py'),
            'LFQ_source_sha256':lock['files'][lfq_name],'encoder_state_keys_strict':len(encoder_state),'pre_quant_state_keys_strict':len(pre_quant_state),
            'component_scope':'exact native GVP encoder, pre_quant MLP and official LFQ in eval mode; decoder not constructed; weights exclusively DPLM tokenizer checkpoint',
            'unused_checkpoint_components':'decoder/post_quant not constructed, not required for tokenization; explicitly outside this encoding track'}
        for model in (self.encoder,self.pre_quant,self.quantizer):
            for p in model.parameters(): p.requires_grad_(False)
    def __call__(self,array):
        import torch
        coords=torch.from_numpy(array[None]); mask=torch.isfinite(coords).all(-1).all(-1)
        padding=torch.zeros_like(mask,dtype=torch.bool)
        with torch.inference_mode():
            output=self.encoder(coords,padding,mask.float(),return_all_hiddens=False)
            hidden=output['encoder_out'][0].transpose(0,1)
            pre=self.pre_quant(hidden)*mask[...,None]
            quantized,_,(_,_,indices)=self.quantizer(pre,mask=mask)
        if indices.shape!=mask.shape or not torch.isfinite(quantized).all(): raise ValueError('Native structure-token encoding invalid')
        return indices[0],mask[0]

def smoke():
    import torch
    import time
    from .esm_encoder_probe import backbone
    from .io import dump,stamp,read_jsonl
    output=ROOT/'experiments/dplm2_native_tokenizer_smoke_v1.json'
    if output.exists(): raise SystemExit('Tokenizer smoke is immutable')
    torch.set_num_threads(4); start=time.perf_counter(); tokenizer=NativeDPLMTokenizer()
    entry=next(r for r in read_jsonl(ROOT/'data_manifest/pilot_manifest.jsonl') if r['pair_id']=='pair_0030')
    results=[]
    for state in ('A','B'):
        xyz=backbone(ROOT/entry['raw_'+state],entry['metadata_'+state]['label_chain'],entry['sequence_length'])
        tokens,mask=tokenizer(xyz); again,mask2=tokenizer(xyz)
        rotation=torch.tensor([[0.,-1,0],[1,0,0],[0,0,1]]).numpy()
        transformed=xyz@rotation+[31.,-17.,8.]; shifted,shifted_mask=tokenizer(transformed.astype('float32'))
        results.append({'state':state,'sequence_length':len(xyz),'valid_backbone_positions':int(mask.sum()),
            'token_range':[int(tokens.min()),int(tokens.max())],'repeat_tokens_identical':bool(torch.equal(tokens,again)),
            'SE3_token_agreement':float((tokens==shifted).float().mean())})
    dump(output,{'created_at_utc':stamp(),'status':'real native DPLM tokenizer CPU smoke completed',**tokenizer.metadata,
        'results':results,'CPU_seconds':time.perf_counter()-start,'GPU_hours':0,'test_candidate_used':0})
    print(results,flush=True)

if __name__=='__main__': smoke()
