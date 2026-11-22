"""Inspect the recorded FP32 SE3 sensitivity using the official neighbor-selection function."""
import ast
from types import SimpleNamespace
import numpy as np
import torch
from conformation_grounding.io import ROOT,read_jsonl,dump,sha256
from evaluation.native_multichain_probe_20261111 import tensors,ASSETS


def main():
    torch.set_num_threads(4)
    source=ASSETS/'protein_mpnn_utils.py';tree=ast.parse(source.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ProteinFeatures')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_dist')
    namespace=dict(torch=torch,np=np)
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),namespace)
    case,=read_jsonl(ROOT/'review/remaining_tasks_20261113/atcase/selected_cases.jsonl')
    state=case['states']['B'];outputs={}
    for variant in ('native','se3'):
        (x,mask,_,_),_=tensors(state,variant)
        dist,idx=namespace['_dist'](SimpleNamespace(top_k=49),x[:,:,1,:],mask)
        # Also execute the original k=48 call: top-k tie ordering can depend on k.
        distance48,index48=namespace['_dist'](SimpleNamespace(top_k=48),x[:,:,1,:],mask)
        outputs[variant]=dict(x=x,mask=mask,d=dist[0].numpy(),i=index48[0].numpy(),d48=distance48[0].numpy())
    a,b=outputs['native'],outputs['se3']
    order=np.any(a['i']!=b['i'],axis=1)
    sets=np.any(np.sort(a['i'],axis=1)!=np.sort(b['i'],axis=1),axis=1)
    rows=[]
    for i in np.flatnonzero(order):
        rows.append(dict(flat_residue_index=int(i),observed=bool(a['mask'][0,i]),neighbor_set_changed=bool(sets[i]),
            gap_rank49_minus48_A=float(a['d'][i,48]-a['d'][i,47]),
            gap_rank49_minus48_B=float(b['d'][i,48]-b['d'][i,47]),
            removed=sorted(set(map(int,a['i'][i]))-set(map(int,b['i'][i]))),
            added=sorted(set(map(int,b['i'][i]))-set(map(int,a['i'][i])))))
    actual=next(r for r in read_jsonl(ROOT/'review/remaining_tasks_20261113/atcase_native/invariance.jsonl') if r['state']=='B' and r['variant']=='se3')
    assert int(order.sum())==actual['changed_neighbor_rows']
    result=dict(source_sha256=sha256(source),exact_official_function_AST=True,actual_neighbor_function_calls=4,model_encoder_calls=0,
        pair_id=case['pair_id'],state='B',changed_neighbor_order_rows=int(order.sum()),changed_neighbor_set_rows=int(sets.sum()),
        max_sorted_selected_distance_difference=float(np.max(np.abs(np.sort(a['d48'],axis=1)-np.sort(b['d48'],axis=1)))),
        observed_embedding_error=actual['max_node_embedding_error'],rows=rows,
        interpretation='Records FP32 rigid-transform sensitivity in the official neighbor selection. Near-tie selection can be discontinuous; no model or tolerance is modified. This diagnostic does not isolate every source of the downstream embedding difference.')
    dump(ROOT/'review/remaining_tasks_20261113/atcase_native/neighbor_audit.json',result)
    print({k:result[k] for k in ('changed_neighbor_order_rows','changed_neighbor_set_rows','max_sorted_selected_distance_difference')})


if __name__=='__main__':main()
