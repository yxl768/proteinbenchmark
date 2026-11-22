"""Apply the already frozen multichain encoder/readout to the new intact ATCase family."""
import importlib.util
import numpy as np
import torch
from itertools import product
from conformation_grounding.io import ROOT, dump, load, sha256, read_jsonl, write_jsonl
from evaluation.native_multichain_probe_20261111 import ASSETS, encode, feature, probability

OUT = ROOT / 'review/remaining_tasks_20261113/atcase_native'
HEAD = ROOT / 'review/remaining_tasks_20261110/native_multichain/head.json'
HEAD_SHA = '5d73161d4028ef5e0f3d7533662c42c62fd2141c497a6daf17d76e3f94ee7781'


def main():
    assert sha256(HEAD) == HEAD_SHA
    head = load(HEAD); cases = read_jsonl(ROOT / 'review/remaining_tasks_20261113/atcase/selected_cases.jsonl')
    assert len(cases) == 1
    protocol = dict(date='2026-11-13', selected_cases_sha256=sha256(ROOT / 'review/remaining_tasks_20261113/atcase/selected_cases.jsonl'),
        head_sha256=HEAD_SHA, weights_sha256=sha256(ASSETS/'verified_v_48_020.pt'),
        official_source_sha256=sha256(ASSETS/'protein_mpnn_utils.py'),
        scope='E5 extension. Fixed official native multichain ProteinMPNN encoder and unchanged development-only readout; no fitting or hyperparameter choice on ATCase. Full A6B6 assembly, all chains and residue offsets, missing backbone masked. No LLM generation.',
        variants=['native','se3','chain_names_permuted','chain_breaks_removed'], device='cpu',dtype='float32')
    pp = ROOT/'experiments/remaining_tasks_20261113/atcase_native_protocol.json'
    if pp.exists(): assert load(pp) == protocol
    else: dump(pp,protocol)
    verification=load(ASSETS/'weight_git_verification.json')
    assert verification['matches'] and protocol['weights_sha256']==verification['sha256']
    spec=importlib.util.spec_from_file_location('atcase_official_mpnn',ASSETS/'protein_mpnn_utils.py')
    utils=importlib.util.module_from_spec(spec);spec.loader.exec_module(utils)
    torch.set_num_threads(4);torch.manual_seed(20261111)
    checkpoint=torch.load(ASSETS/'verified_v_48_020.pt',map_location='cpu',weights_only=True)
    model=utils.ProteinMPNN(num_letters=21,node_features=128,edge_features=128,hidden_dim=128,
        num_encoder_layers=3,num_decoder_layers=3,k_neighbors=checkpoint['num_edges'],augment_eps=0).eval()
    model.load_state_dict(checkpoint['model_state_dict'],strict=True);model.requires_grad_(False)
    outputs=[];audit=[];invariance=[]
    for case in cases:
        vectors={}
        for side,st in case['states'].items():
            assert len(st['chains'])==12
            for variant in protocol['variants']:
                enc=encode(model,utils,st,variant);vectors[side,variant]=enc
                audit.append(dict(pair_id=case['pair_id'],state=side,**enc['audit']))
                print('ENCODED',side,variant,enc['audit']['residues'],flush=True)
            for variant in protocol['variants'][1:]:
                err=float(np.max(np.abs(vectors[side,'native']['h']-vectors[side,variant]['h'])))
                edges_equal=np.all(vectors[side,'native']['edges']==vectors[side,variant]['edges'],axis=1)
                invariance.append(dict(pair_id=case['pair_id'],state=side,variant=variant,max_node_embedding_error=err,
                    changed_neighbor_rows=int((~edges_equal).sum()),
                    passes_prior_tolerance=(err==0 if variant=='chain_names_permuted' else err<.002) if variant!='chain_breaks_removed' else None))
                # Invariance is an experimental outcome. A failure must be reported,
                # not filtered out, repaired on heldout data, or relabelled a pass.
            write_jsonl(OUT/'encoder_audit.jsonl',audit);write_jsonl(OUT/'invariance.jsonl',invariance)
        for q in case['questions']:
            for variant in protocol['variants']:
                row=dict(question_id=q['question_id'],pair_id=case['pair_id'],group=case['group'],variant=variant,
                         probabilities={},predictions={},targets={},status='supported');outputs.append(row)
                try:
                    for side,st in case['states'].items():
                        groups=[[k for k,c in enumerate(st['chains']) if c['sequence']==q['sequences'][s]] for s in ('X','Y')]
                        probs=[probability(head,feature(vectors[side,variant],k,q['positions'][0],l,q['positions'][1])) for k,l in product(*groups)]
                        row['probabilities'][side]=max(probs);row['predictions'][side]=int(max(probs)>=.5)
                        row['targets'][side]=int(q['distances'][side]<8)
                    row['pair_correct']=row['predictions']==row['targets']
                except ValueError as exc:row.update(status='unsupported',reason=str(exc),pair_correct=False)
    assert sha256(HEAD)==HEAD_SHA
    write_jsonl(OUT/'predictions.jsonl',outputs);write_jsonl(OUT/'encoder_audit.jsonl',audit)
    write_jsonl(OUT/'invariance.jsonl',invariance)
    scores={v:dict(correct=sum(r.get('pair_correct',False) for r in outputs if r['variant']==v),
                   total=sum(r['variant']==v for r in outputs),unsupported=sum(r['variant']==v and r['status']=='unsupported' for r in outputs)) for v in protocol['variants']}
    failed_path=OUT/'prior_failed_attempt.json'
    previous=load(failed_path)['actual_encoder_calls'] if failed_path.exists() else 0
    summary=dict(complete=True,actual_encoder_calls=len(audit),previous_failed_attempt_encoder_calls=previous,
                 total_execution_calls=len(audit)+previous,families=1,head_sha256=HEAD_SHA,
                 protocol_sha256=sha256(pp),scores=scores,native_llm_qa=False,
                 invariance_failures=[r for r in invariance if r['passes_prior_tolerance'] is False])
    dump(OUT/'summary.json',summary);print(summary,flush=True)


if __name__=='__main__':main()
