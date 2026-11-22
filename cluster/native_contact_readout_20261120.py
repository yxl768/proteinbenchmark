"""One official greedy generation per frozen native interface request."""
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from dispatch import ROOT, read, save, sha, verify
import shared_loader as shared


def option_tokens(tokenizer):
    rates = {}
    for letter in 'ABCDE':
        ids = []
        for spelling in (letter, ' '+letter):
            tokens = tokenizer.encode(spelling,add_special_tokens=False)
            assert len(tokens)==1 and tokenizer.decode(tokens)==spelling
            ids.append(tokens[0])
        rates[letter]=ids
    assert len({i for values in rates.values() for i in values})==10
    return rates


def run(unit):
    verify()
    job=os.environ['SLURM_JOB_ID']
    item=next(u for u in read(ROOT/'units.json') if u['unit']==unit)
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ' and os.environ['SLURM_JOB_NAME']==item['name']
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    shared.ROOT=Path.home()/'native_evolllama_20261115'
    for f in read(ROOT/'model_manifest.json')['files']:
        p=shared.ROOT/'models'/f['path']
        assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256'],f['path']
    import torch,transformers
    from time import monotonic
    model=shared.init_model(torch,item['cpus'])
    tok=model.llm.tokenizer
    candidates=option_tokens(tok)
    rows=[json.loads(s) for s in (ROOT/'requests.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r['unit']==unit]
    assert len(rows)==item['requests']
    out=ROOT/'results'/unit
    assert not (out/'runtime.json').exists()
    from src.model.protein_mpnn_utils import parse_PDB,tied_featurize
    audit={}
    for r in rows:
        for f,s in zip(r['pdb_files'],r['sequences']):
            if f['sha256'] in audit:continue
            path=ROOT/f['path']
            assert sha(path)==f['sha256']
            protein,=parse_PDB(str(path),ca_only=False)
            chains=sorted(k[10:] for k in protein if k.startswith('seq_chain_'))
            tensors=tied_featurize([copy.deepcopy(protein)],torch.device('cpu'),{protein['name']:(chains,[])},None,None,None,None,None,ca_only=False)
            assert protein['seq']==s and len(chains)==r['chain_count'] and tensors[2].all()
            assert tensors[0].shape==(1,len(s),4,3)
            audit[f['sha256']]=dict(chains=chains,residues=len(s),no_missing_backbone=True)
    assert len(audit)==2
    save(out/'runtime.json',dict(job=job,host=platform.node(),dtype='float32',device='cpu',seed=20261115,
        torch=str(torch.__version__),transformers=transformers.__version__,threads=torch.get_num_threads(),runner_sha256=sha(__file__),
        model_manifest_sha256=sha(ROOT/'model_manifest.json'),candidate_token_ids=candidates,complete_native_states=audit))
    for r in rows:
        start=monotonic()
        dest=out/'responses'/(r['request_id']+'.json')
        assert not dest.exists() and hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
        files=[str(ROOT/f['path']) for f in r['pdb_files']]
        model.config.projection_fusion=model.projection.fusion=bool(files)
        with torch.inference_mode():
            if r['condition']=='text_facts':
                conversation=model.llm.construct_conversations([r['prompt']])
                e=tok(conversation,return_tensors='pt',padding=True,truncation=False)
                inputs=dict(inputs_embeds=model.get_input_embeddings()(e['input_ids']),attention_mask=e['attention_mask'])
            else:
                inputs=model.prepare_inputs([files] if files else None,[r['sequences']],[r['prompt']])
            embed=inputs['inputs_embeds']
            assert embed.shape[1]<4096 and inputs['attention_mask'].all() and torch.isfinite(embed).all()
            result=model.generate(inputs_embeds=embed,attention_mask=inputs['attention_mask'],pad_token_id=tok.pad_token_id,
                max_new_tokens=1,do_sample=False,use_cache=True,return_dict_in_generate=True,output_scores=True)
        ids=result.sequences[0].tolist()
        scores=result.scores[0][0].float()
        assert len(ids)==1 and len(result.scores)==1 and scores.argmax().item()==ids[0]
        answer=dict(request_id=r['request_id'],prompt_sha256=r['prompt_sha256'],job=job,runner_sha256=sha(__file__),
            input_tokens=embed.shape[1],input_embeddings_sha256=hashlib.sha256(embed.contiguous().numpy().tobytes()).hexdigest(),
            output_ids=ids,raw_response=tok.decode(ids,skip_special_tokens=False),native_structure_blocks=len(files),
            vocabulary_logsumexp=scores.logsumexp(0).item(),greedy_score=scores[ids[0]].item(),
            option_scores={k:[scores[i].item() for i in group] for k,group in candidates.items()},seconds=monotonic()-start)
        save(dest,answer)
        print('ANSWER',r['request_id'],r['condition'],flush=True)
    save(out/'completion.json',dict(job=job,requests=len(rows),responses=len(list((out/'responses').glob('*.json')))))


if __name__=='__main__':run(sys.argv[2])
