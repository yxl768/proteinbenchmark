"""Offline real-weight checks: full/query forward equivalence and SE3 token invariance."""
import importlib.metadata
import numpy as np
from .io import ROOT,load,dump,read_jsonl,sha256,stamp
from .esm_encoder_probe import backbone,query_encode

def main():
    import torch
    from esm.models.vqvae import StructureTokenEncoder
    output=ROOT/'experiments/esm3_encoder_component_checks_v1.json'
    if output.exists(): raise SystemExit('Component checks frozen')
    stage=load(ROOT/'resources/esm3_encoder/staging.json'); weights=ROOT/stage['path']
    if sha256(weights)!=stage['sha256']: raise ValueError('Weights changed')
    model=StructureTokenEncoder(d_model=1024,n_heads=1,v_heads=128,n_layers=2,d_out=128,n_codes=4096).eval()
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    torch.set_num_threads(4); entry=next(r for r in read_jsonl(ROOT/'data_manifest/pilot_manifest.jsonl') if r['pair_id']=='pair_0030')
    truths=[r for r in read_jsonl(ROOT/'labels_private/pilot_labels.jsonl') if r['pair_id']==entry['pair_id']]
    queries=sorted({p-1 for r in truths for p in r['residues']}); results=[]
    rotation=torch.tensor([[0.,-1,0],[1,0,0],[0,0,1]]); translation=torch.tensor([31.,-17,8.])
    with torch.inference_mode():
        for state in ('A','B'):
            array=backbone(ROOT/entry['raw_'+state],entry['metadata_'+state]['label_chain'],entry['sequence_length'])
            coords=torch.from_numpy(array[None]); q,token=query_encode(model,coords,queries); full,full_token=model.encode(coords)
            transformed=coords@rotation+translation; qr,tr=query_encode(model,transformed,queries)
            maxerr=float((full[0,queries]-q).abs().max()); same=bool(torch.equal(full_token[0,queries],token))
            if not same or maxerr>1e-5: raise ValueError('Optimized forward differs')
            results.append({'state':state,'query_residues':len(queries),'full_vs_query_tokens_identical':same,
                'full_vs_query_quantized_max_abs_error':maxerr,'SE3_token_agreement_fraction':float((token==tr).float().mean()),
                'SE3_quantized_max_abs_error':float((q-qr).abs().max())})
    dump(output,{'created_at_utc':stamp(),'pair':'pilot pair_0030','checkpoint_sha256':stage['sha256'],
        'torch':torch.__version__,'numpy':np.__version__,'esm_distribution':importlib.metadata.version('esm'),
        'results':results,'GPU_hours':0,'formal_test_samples_used':0,
        'scope':'CPU component/runtime regression checks on one development pair; not global SE3 robustness, no full ESM3 or decoder claims'})
    print(results)

if __name__=='__main__': main()
