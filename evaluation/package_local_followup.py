"""Build and independently replay a compact, evaluator-only CPU results packet."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from conformation_grounding.cpu_paper_progress_20261031 import FORMAL, NAME
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.heldout_representations_20261106 import pair_key
from evaluation.offline_representation import RELEASE, require, verify_files


BASE = ROOT/'experiments/local_followup_20261107'
REP = ROOT/'experiments/heldout_representations_20261106'
RECOVERED = ROOT/'review/missing_runs_20261107'


def qa_inputs(folder):
    matched = BASE/'matched_qa'
    ref = load(matched/'summary.json')
    full = {r['request_id']:r for r in read_jsonl(REP/'heldout_inputs.jsonl')}
    names = {'9B':FORMAL/'runs'/NAME, '27B':RECOVERED/'strong_heldout/runs/qwen35_27b_heldout_diagnostic'}
    raw = {}
    for model,path in names.items():
        require(sha256(path/'responses.jsonl')==ref['matched_qwen']['raw_sha256'][model],'Source Qwen response changed')
        raw[model] = {r['request_id']:r['raw_response'] for r in read_jsonl(path/'responses.jsonl')}
    records = []
    for rid in sorted(raw['27B']):
        r=full[rid]
        records.append(dict(request=rid,q=r['question_id'],pair_id=r['pair_id'],block_id=r['block_id'],state=r['state'],
             atoms=[f'chain_1:{p}:CA' for p in r['positions']],points=r['query_coordinates'],raw={m:v[rid] for m,v in raw.items()}))
    write_jsonl(folder/'qwen_states.jsonl',records)
    packet=ROOT/'deliverables/native_evaluation_20261027'
    requests={r['request_id']:r for r in read_jsonl(packet/'requests.jsonl')}
    exported=[]
    for tag,digest in ref['prot2chat']['raw_sha256'].items():
        path=RECOVERED/'native_heldout/runs'/tag/'responses.jsonl'
        require(sha256(path)==digest,'Source native response changed')
        for res in read_jsonl(path):
            r=requests[res['request_id']]
            exported.append(dict(request=r['request_id'],q=r['question_id'],condition=r['condition'],state=r['state'],prompt=r['prompt_sha256'],
                input=(r['transport'] or {}).get('pdb_sha256'),feature=res['usage'].get('encoder_feature_sha256'),tokens=res['usage']['output_tokens'],raw=res['raw_response']))
    write_jsonl(folder/'native_outputs.jsonl',exported)
    shutil.copyfile(matched/'native_text_pairs_private.jsonl',folder/'native_comparisons.jsonl')
    shutil.copyfile(matched/'disagreements_for_review_private.jsonl',folder/'human_review_cases.jsonl')


def reconstruction_inputs(folder):
    base=BASE/'esm3_reconstruction'
    by_pair=defaultdict(list)
    for r in read_jsonl(base/'visible_queries.jsonl'):
        by_pair[r['pair_id']].append(r)
    scoring=read_jsonl(REP/'scored/evaluation_rows_private.jsonl')
    with np.load(REP/'scored/predictions.npz') as predicted:
        linear=dict(zip([r['request_id'] for r in scoring],predicted['esm3_h0_s7'].tolist(),strict=True))
    records=[]
    tokens_checked=token_changes=0
    eligible_ids=set()
    for pair in read_jsonl(base/'eligibility.jsonl'):
        pid=pair['pair_id']; key=pair_key(pid)
        values={}
        if pair['reason']=='eligible':
            with np.load(base/'pairs'/(key+'.npz')) as f:
                values=dict(f)
            if pair['pool']=='main_heldout':
                with np.load(REP/'encoding_esm3/pairs'/(key+'.npz')) as data:
                    for i,idx in enumerate(data['indexes']):
                        r=scoring[idx]
                        require(r['pair_id']==pid and data['support'][i], 'Eligible reconstruction missing a frozen probe input')
                        comparison=values['tokens_'+r['state']][np.array(r['positions'])-1] == data['query_tokens'][i]
                        tokens_checked+=len(comparison)
                        token_changes+=int((~comparison).sum())
        for r in by_pair[pid]:
            points=None
            if values:
                points=values['decoded_'+r['state']][np.array(r['positions'])-1,1].astype(float).tolist()
                if r['pool']=='main_heldout':
                    eligible_ids.add(r['question_id'])
                    require(linear[r['request_id']] in (0,1), 'Missing same-support linear prediction')
            records.append(dict(q=r['question_id'],s=r['state'],pool=pair['pool'],pair_id=pid,block_id=r['block_id'],
                                original=r['query_coordinates'],decoded=points,linear=linear.get(r['request_id'])))
    native={r['question_id'] for r in read_jsonl(ROOT/'deliverables/native_evaluation_20261027/requests.jsonl') if r['pool']=='main_heldout'}
    previous=ROOT/'experiments/esm3_reconstruction_dev_v1'
    verify_files(previous)
    earlier={r['question_id'] for r in read_jsonl(previous/'scored.jsonl')}
    old_style_ids={':'.join(q.rsplit('::',1)) for q in eligible_ids}
    write_jsonl(folder/'reconstruction_states.jsonl',records)
    return dict(reconstruction_vs_frozen_encoder_endpoint_token_comparisons=tokens_checked,
         different_endpoint_tokens=token_changes,native_QA_and_reconstruction_question_sets_identical=eligible_ids==native,
         eligible_reconstruction_questions=len(eligible_ids), native_questions=len(native),
         historical_reconstruction_questions=len(earlier), overlap_with_historical_reconstruction_question_IDs=len(earlier & old_style_ids))


def verify_backbone_admission():
    import gemmi

    manifest={r['pair_id']:r for r in read_jsonl(RELEASE/'contact/manifest.jsonl')}
    audit=read_jsonl(BASE/'esm3_reconstruction/eligibility.jsonl')
    checked, eligible = 0, 0
    for row in audit:
        entry=manifest[row['pair_id']]
        length=len(entry['sequence'])
        require(row['length']==length,'Incorrect reconstruction chain length')
        if length>512:
            require(row['reason']=='length_over_512', 'Missing length exclusion')
            continue
        missing={}
        for state,raw in entry['raw_states'].items():
            path=RELEASE/raw['path']
            require(sha256(path)==raw['sha256'],'Changed reconstruction mmCIF')
            block=gemmi.cif.read_file(str(path)).sole_block()
            sites=block.find('_atom_site.', ['label_asym_id','label_seq_id','label_atom_id','pdbx_PDB_model_num','label_alt_id','occupancy','Cartn_x','Cartn_y','Cartn_z'])
            atoms=defaultdict(dict)
            invalid=set()
            for chain,position,atom,model,alt,occ,x,y,z in sites:
                if chain!=raw['label_chain'] or not position.isdigit() or model!='1' or atom not in ('N','CA','C'):
                    continue
                pos=int(position)
                if atom in atoms[pos] or alt not in ('.','?') or float(occ)!=1. or not all(np.isfinite(float(v)) for v in (x,y,z)):
                    invalid.add(pos)
                atoms[pos][atom]=True
            complete={pos for pos in range(1,length+1) if pos not in invalid and len(atoms[pos])==3}
            missing[state]=length-len(complete)
            checked+=1
        require(missing==row['ineligible_residue_counts'] and (not any(missing.values()))==(row['reason']=='eligible'),'Independent Gemmi eligibility differs')
        eligible+=not any(missing.values())
    return dict(screened_pairs=len(audit),raw_chain_observations_rechecked=checked,eligible_pairs=eligible,independent_parser='Gemmi '+gemmi.__version__)


def verify_disagreement_geometry():
    import gemmi

    cases=read_jsonl(BASE/'matched_qa/disagreements_for_review_private.jsonl')
    manifest={r['pair_id']:r for r in read_jsonl(RELEASE/'contact/manifest.jsonl')}
    errors, margins = [], []
    for case in cases:
        for state,item in case['states'].items():
            raw=manifest[case['pair_id']]['raw_states'][state]
            path=RELEASE/raw['path']
            require(sha256(path)==raw['sha256'],'Disagreement source changed')
            sites=gemmi.cif.read_file(str(path)).sole_block().find('_atom_site.',
                  ['label_asym_id','label_seq_id','label_atom_id','pdbx_PDB_model_num','Cartn_x','Cartn_y','Cartn_z'])
            observed=defaultdict(list)
            for chain,pos,atom,model,x,y,z in sites:
                if chain==raw['label_chain'] and pos.isdigit() and atom=='CA' and model=='1':
                    observed[int(pos)].append((float(x),float(y),float(z)))
            points=[]
            for name,reference in zip(item['query_atoms'],item['query_coordinates'],strict=True):
                matches=[p for p in observed[int(name.split(':')[1])] if math.dist(p,reference)<1e-7]
                require(len(matches)==1,'Cannot identify unique raw query coordinate')
                points.append(matches[0])
            d=math.dist(*points)
            errors.append(abs(d-item['distance_Angstrom']))
            margins.append(abs(d-8.))
            require(errors[-1]<1e-8 and item['target']==('contact' if d<8. else 'no_contact'),'Disagreement geometry differs')
    return dict(all_cases=len(cases),states_remeasured=len(errors),CA_atoms_matched=len(errors)*2,
                max_distance_error_angstrom=max(errors,default=None), closest_to_contact_cutoff_angstrom=min(margins,default=None),human_signatures=0)


def motion_inputs(folder):
    motion=BASE/'dplm2_se3'
    routing=read_jsonl(REP/'heldout_inputs.jsonl')
    runs=[r for r in load(REP/'heads/training.json')['runs'] if r['track'] in ('dplm2_multimodal','dplm2_tokenizer')]
    weights={r['run']:dict(np.load(REP/'heads'/(r['run']+'.npz'))) for r in runs}
    n=len(routing)
    predictions=np.full((2,len(runs),n),-1,dtype=np.int8)
    tokens=np.full((2,n,2),-1,dtype=np.int32)
    support=np.zeros(n,dtype=bool)
    seen=np.zeros(n,dtype=bool)
    for pair in read_jsonl(REP/'structure_pairs.jsonl'):
        key=pair_key(pair['pair_id'])+'.npz'
        with np.load(REP/'encoding_dplm2/pairs'/key) as before, np.load(motion/'pairs'/key) as after:
            ix=before['indexes']; valid=before['support']
            require(not seen[ix].any() and np.array_equal(ix,after['indexes']) and np.array_equal(valid,after['support']), 'Repeated or unmatched DPLM2 shard')
            seen[ix]=True; support[ix]=valid
            for side,data in enumerate((before,after)):
                tokens[side,ix]=data['query_tokens']
                for k,run in enumerate(runs):
                    head=weights[run['run']]
                    x=(data[run['track']][valid]-head['mean'])/head['scale']
                    if run['hidden_units']:
                        x=np.tanh(np.matmul(x,head['w1'])+head['b1'])
                    values=(np.matmul(x,head['w2'])+head['b2']>=0).astype(np.int8)
                    predictions[side,k,ix[valid]]=values
    require(seen.all(), 'Missing transformation shard')
    with np.load(REP/'scored/predictions.npz') as previous:
        for k,run in enumerate(runs):
            require(np.array_equal(previous[run['run']],predictions[0,k]),'Original archived head predictions differ')
    transform=load(motion/'protocol.json')['spec']
    np.savez_compressed(folder/'motion_readouts.npz',pred_before=predictions[0],pred_after=predictions[1],tokens_before=tokens[0],tokens_after=tokens[1],
        head_names=[r['run'] for r in runs],pairs=[r['pair_id'] for r in routing],states=[r['state'] for r in routing],support=support,
        qids=[r['question_id'] for r in routing],blocks=[r['block_id'] for r in routing],
        positions=[r['positions'] for r in routing],points=[r['query_coordinates'] for r in routing],rotation=transform['rotation'],translation=transform['translation_angstrom'])


def build(destination):
    components={'qa':BASE/'matched_qa','motion':BASE/'dplm2_se3','reconstruction':BASE/'esm3_reconstruction/scored',
                'auxiliary':BASE/'auxiliary_geometry','native_features':BASE/'prot2chat_features','dplm2_identity':BASE/'dplm2_identity'}
    for path in components.values():
        verify_files(path)
    verify_files(BASE/'esm3_reconstruction','encoding.lock.json')
    for folder,lock in [(REP,'inputs.lock.json'),(REP/'heads','heads.lock.json'),(REP/'scored','results.lock.json'),
                        (REP/'encoding_dplm2','results.lock.json'),(REP/'encoding_esm3','results.lock.json')]:
        verify_files(folder,lock)
    with TemporaryDirectory(prefix='protein_followup_') as temp:
        base=Path(temp); folder=base/'source'; folder.mkdir()
        qa_inputs(folder)
        source_checks=reconstruction_inputs(folder)
        source_checks['backbone_eligibility']=verify_backbone_admission()
        source_checks['disagreement_geometry']=verify_disagreement_geometry()
        if (BASE/'regression.json').exists():
            source_checks['repository_regression']=load(BASE/'regression.json')
        motion_inputs(folder)
        shutil.copyfile(components['auxiliary']/'cases_private.jsonl',folder/'auxiliary_cases.jsonl')
        shutil.copyfile(components['native_features']/'state_norms.jsonl',folder/'native_state_norms.jsonl')
        shutil.copyfile(components['dplm2_identity']/'pairs.json',folder/'dplm2_identity_pairs.json')
        shutil.copyfile(ROOT/'evaluation/replay_local_followup.py',folder/'replay.py')
        (folder/'README.txt').write_text('Internal evaluator-only research packet. Contains heldout targets, original answers and derived data.\n'
              'To recompute the reported scores, extract this ZIP and run python replay.py in Python 3.12 with NumPy 1.26.4.\n'
              'No network, weights, torch or checkout required for numeric replay. Full encoder inference uses the local source checkout and the weights identified by the manifests.\n'
              'The Qwen comparison is paired on identical diagnostic requests. Prot2Chat text comparisons use exact bytes. Reconstruction scores condition on complete backbones.\n'
              'human_review_cases.jsonl enumerates all six matched Qwen classification disagreements. No human has signed the cases.\n',encoding='utf8')
        dump(folder/'reference.json',{k:load(p/'summary.json') for k,p in components.items()})
        dump(folder/'source_checks.json',source_checks)
        dump(folder/'SHA256.json',{p.name:sha256(p) for p in sorted(folder.iterdir())})
        zip_path=base/'local.zip'
        with ZipFile(zip_path,'w') as archive:
            for p in sorted(folder.iterdir()):
                info=ZipInfo(p.name,(2026,11,7,0,0,0)); info.compress_type=ZIP_DEFLATED
                archive.writestr(info,p.read_bytes())
        replay_dir=base/'clean_replay'
        with ZipFile(zip_path) as archive:
            require(archive.testzip() is None and set(archive.namelist())=={p.name for p in folder.iterdir()},'Invalid result packet')
            archive.extractall(replay_dir)
        fresh=subprocess.run([sys.executable,'-B','-I',str(replay_dir/'replay.py')], cwd=replay_dir,check=True,capture_output=True,text=True)
        result=json.loads(fresh.stdout)
        digest=sha256(zip_path)
        destination.parent.mkdir(exist_ok=True,parents=True)
        if destination.exists():
            require(sha256(destination)==digest,'Preserve the existing result packet and use a new output')
        else:
            tmp=destination.with_suffix('.building.zip')
            shutil.copyfile(zip_path,tmp);tmp.replace(destination)
        require(sha256(destination)==digest,'Packet checksum after copy')
        summary={'packet_filename':destination.name,'packet_sha256':digest,'bytes':destination.stat().st_size,
            'component_result_locks':{k:sha256(p/'results.lock.json') for k,p in components.items()}, 'clean_extracted_replay':'passed',
            'source_checks':source_checks,'recomputed':result,'network_upload_bytes':0,'additional_GPU_hours':0,'paid_API_calls':0}
        original_packet = ROOT/'deliverables/local_followup_20261107.zip'
        receipt = BASE/'verification.json' if destination.resolve()==original_packet else destination.with_suffix('.verification.json')
        if receipt.exists():
            require(load(receipt)==summary,'Existing packet receipt differs')
        else:
            dump(receipt,summary)
        print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'deliverables/local_followup_20261107.zip')
    build(parser.parse_args().output)
