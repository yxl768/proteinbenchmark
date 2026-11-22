"""Official frozen ESM3 encoder -> decoder round-trip, complete development chains only."""
from __future__ import annotations
import argparse
import importlib.metadata
import time
from collections import defaultdict
import numpy as np
from .esm_encoder_probe import prepare_rows,backbone
from .geometry import change_label
from .io import ROOT,load,dump,sha256,stamp,write_jsonl
from .review import align_ca

def eligible_pairs(selected,manifests):
    candidates=[]; audit=[]
    for key,split in selected.items():
        entry=manifests[key]
        if split['split']!='development':
            audit.append({'dataset':key[0],'pair_id':key[1],'status':'not development'}); continue
        if entry['sequence_length']>512:
            audit.append({'dataset':key[0],'pair_id':key[1],'status':'length exceeds fixed CPU diagnostic limit 512; no truncation'}); continue
        arrays={}
        for s in ('A','B'):
            path=ROOT/key[0]/entry['raw_'+s]
            if sha256(path)!=entry['raw_sha256_'+s]: raise ValueError('Raw input checksum changed')
            arrays[s]=backbone(path,entry['metadata_'+s]['label_chain'],entry['sequence_length'])
        complete=all(np.isfinite(a).all() for a in arrays.values())
        audit.append({'dataset':key[0],'pair_id':key[1],'status':'eligible' if complete else 'missing/alternate/partial-occupancy backbone; no imputation'})
        if complete: candidates.append((key,split,entry,arrays))
    return candidates,audit

def summarize(scored):
    families=defaultdict(list)
    for r in scored: families[r['family_component_id']].append(r)
    def average(field,changed=False):
        values=[]
        for rows in families.values():
            subset=[r for r in rows if not changed or r['change'] in ('gained','lost')]
            subset=[r for r in subset if r[field] is not None]
            if subset: values.append(np.mean([r[field] for r in subset]))
        return float(np.mean(values)) if values else None
    return {'paired_questions':len(scored),'family_components':len(families),
        'single_accuracy_macro_family':average('single_accuracy'),'pair_accuracy_macro_family':average('pair_correct'),
        'changed_pair_accuracy_macro_family':average('pair_correct',True),'change_class_accuracy_macro_family':average('change_correct'),
        'distance_MAE_macro_family_angstrom':average('distance_MAE'),'delta_MAE_macro_family_angstrom':average('delta_error'),
        'technical_failure_questions':sum(r['error'] is not None for r in scored),
        'numeric_valid_questions':sum(r['distance_MAE'] is not None for r in scored)}

def main():
    import torch
    from esm.models.vqvae import StructureTokenEncoder,StructureTokenDecoder
    from esm.utils.constants.esm3 import VQVAE_SPECIAL_TOKENS
    import esm.models.vqvae as vqvae
    parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true'); args=parser.parse_args()
    output=ROOT/('experiments/esm3_reconstruction_smoke_v1' if args.smoke else 'experiments/esm3_reconstruction_dev_v1')
    if output.exists(): raise SystemExit('Immutable round-trip output already exists; use a new version for reruns')
    selected,manifests,truths=prepare_rows(); candidates,audit=eligible_pairs(selected,manifests)
    if args.smoke: candidates=[r for r in candidates if r[0]==('.','pair_0030')]
    enc=load(ROOT/'resources/esm3_encoder/staging.json'); dec=load(ROOT/'resources/esm3_decoder/staging.json')
    decoder_record=dec['files'][0]; ew,dw=ROOT/enc['path'],ROOT/decoder_record['path']
    if sha256(ew)!=enc['sha256'] or sha256(dw)!=decoder_record['sha256']: raise ValueError('Checkpoint changed')
    output.mkdir(parents=True); start=time.perf_counter(); torch.set_num_threads(4); torch.manual_seed(20261008)
    encoder=StructureTokenEncoder(d_model=1024,n_heads=1,v_heads=128,n_layers=2,d_out=128,n_codes=4096).eval()
    encoder.load_state_dict(torch.load(ew,map_location='cpu',weights_only=True),strict=True)
    # Regular construction preserves unregistered constant backbone geometry tensors on CPU.
    decoder=StructureTokenDecoder(d_model=1280,n_heads=20,n_layers=30).eval()
    decoder.load_state_dict(torch.load(dw,map_location='cpu',weights_only=True,mmap=True),strict=True,assign=True)
    for model in (encoder,decoder):
        for p in model.parameters(): p.requires_grad_(False)
    write_jsonl(output/'eligibility_audit.jsonl',audit)
    dump(output/'protocol.json',{'created_at_utc':stamp(),'source_split_lock_sha256':sha256(ROOT/'splits/family_holdout_v2/split.lock.json'),
        'selection':'all development pairs with full unambiguous occupancy-1 N/CA/C backbone and sequence length <=512; no labels/scores for selection',
        'pair_ids':[list(r[0]) for r in candidates],'encoder_sha256':enc['sha256'],'decoder_sha256':decoder_record['sha256'],
        'structure_only_decoder_input':True,'no_missing_position_collapse':True,'no_coordinate_imputation':True,
        'reconstruction_CA_distances_measured_before_any_alignment':True,'contact_cutoff_angstrom':8.,
        'test_candidate_samples_used':0,'dtype':'float32','device':'cpu','threads':4})
    scores=[]; structures=[]
    for key,split,entry,arrays in candidates:
        recon={}; diagnostics={}; error=None
        local=[t for dataset,t in truths if (dataset,t['pair_id'])==key]
        for state in ('A','B'):
            try:
                with torch.inference_mode():
                    _,tokens=encoder.encode(torch.from_numpy(arrays[state][None]))
                    wrapped=torch.cat((torch.tensor([[VQVAE_SPECIAL_TOKENS['BOS']]]),tokens,
                                       torch.tensor([[VQVAE_SPECIAL_TOKENS['EOS']]])),dim=1)
                    decoded=decoder.decode(wrapped)
                    xyz=decoded['bb_pred'][0,1:-1].numpy().copy()
                    if xyz.shape!=arrays[state].shape or not np.isfinite(xyz).all(): raise ValueError('Invalid round-trip coordinates')
                    recon[state]=xyz
                    _,rmsd=align_ca(arrays[state][:,1].astype(float),xyz[:,1].astype(float))
                    diagnostics[state]={'CA_RMSD_proper_global_fit_angstrom':rmsd,'mean_decoder_plddt':float(decoded['plddt'][0,1:-1].mean()),
                        'coordinate_shape':list(xyz.shape),'sequence_positions_preserved':True}
                    np.savez(output/(key[0].replace('/','_').replace('.','pilot')+'_'+key[1]+'_'+state+'.npz'),
                             backbone=xyz,tokens=tokens.numpy(),sequence_positions=np.arange(1,len(xyz)+1))
                    del decoded
            except Exception as exc:
                error={'type':type(exc).__name__,'message':str(exc),'state':state}; break
        structures.append({'dataset':key[0],'pair_id':key[1],'family_component_id':split['family_component_id'],'diagnostics':diagnostics,'error':error})
        for truth in local:
            row={'question_id':key[0]+':'+truth['question_id'],'pair_id':key[0]+':'+key[1],
                 'family_component_id':split['family_component_id'],'change':truth['change'],'error':error,
                 'reference_distances':{s:truth['distance_'+s+'_angstrom'] for s in ('A','B')}}
            if error:
                row.update(single_accuracy=0.,pair_correct=False,change_correct=False,distance_MAE=None,delta_error=None)
            else:
                i,j=[p-1 for p in truth['residues']]; distances={s:float(np.linalg.norm(recon[s][i,1]-recon[s][j,1])) for s in ('A','B')}
                correct=[(distances[s]<8)==truth['contact_'+s] for s in ('A','B')]
                row.update(reconstructed_distances=distances,predicted_change=change_label(distances['A']<8,distances['B']<8),
                    single_accuracy=float(np.mean(correct)),pair_correct=all(correct),
                    change_correct=change_label(distances['A']<8,distances['B']<8)==truth['change'],
                    distance_MAE=float(np.mean([abs(distances[s]-truth['distance_'+s+'_angstrom']) for s in ('A','B')])),
                    delta_error=abs((distances['B']-distances['A'])-truth['delta_distance_angstrom']))
            scores.append(row)
        write_jsonl(output/'scored.jsonl',scores); write_jsonl(output/'structure_audit.jsonl',structures)
        print(key,'round-trip complete',len(local),'questions elapsed',round(time.perf_counter()-start,1),flush=True)
    dump(output/'summary.json',{'created_at_utc':stamp(),'status':'frozen official ESM3 encoder/decoder round-trip component experiment completed',
        'scope':'complete-backbone development-only subset, not full multimodal ESM3 or final test',
        'selected_pairs':len(candidates),'eligibility_audit_pairs':len(audit),'metrics':summarize(scores),
        'encoder_sha256':enc['sha256'],'decoder_sha256':decoder_record['sha256'],'esm_distribution':importlib.metadata.version('esm'),
        'torch':torch.__version__,'numpy':np.__version__,'vqvae_source_sha256':sha256(vqvae.__file__),
        'CPU_seconds':time.perf_counter()-start,'GPU_hours':0,'test_candidate_samples_used':0,
        'limits':'Very small strictly complete subset, not full coverage. RMSD fit for diagnostic display only; task distances from reconstructed raw coordinates. No human-reviewed biological state claims.'})
    dump(output/'results.lock.json',{'files':{p.name:sha256(p) for p in output.iterdir() if p.is_file()}})
    print(summarize(scores),flush=True)

if __name__=='__main__': main()
