"""Prepare the expanded contact training pool with the original frozen ESM3 encoder."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from conformation_grounding.io import ROOT, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.esm_encoder_probe import backbone, query_encode
from evaluation.pocket_family_blind_20261115 import freeze

DATA = ROOT / 'datasets/development100_20261119'
OLD = ROOT / 'experiments/e6_adapter_20261111'
EXP = ROOT / 'experiments/e6_development100_20261120'
OUT = ROOT / 'review/e6_development100_20261120'


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    import torch
    from esm.models.vqvae import StructureTokenEncoder

    for name, expected in load(DATA/'verification_inputs.lock.json')['files'].items():
        assert sha256(DATA/name) == expected
    assert load(ROOT/'review/completion_20261119/development100_coordinate_replay.json')['passed']
    members = read_jsonl(DATA/'raw_bindings.jsonl')
    questions = {r['question_id']: r for r in read_jsonl(DATA/'questions.jsonl')}
    targets = {r['question_id']: r for r in read_jsonl(DATA/'labels_private/selected_gold.jsonl')}
    older = {r['question_id']: r for r in read_jsonl(OLD/'development.jsonl')}
    assert len(members) == 100 and len(targets) == len(questions) == 1024 and set(older) <= questions.keys()
    groups = {r['group'] for r in members}
    old_roles = defaultdict(set)
    for qid, r in older.items():
        old_roles[questions[qid]['group']].add(r['split'])
    assert all(len(v)==1 for v in old_roles.values())
    roles = {g: next(iter(v)) for g,v in old_roles.items()}
    additions = sorted(groups-roles.keys(), key=digest)
    assert len(additions)==6 and Counter(roles.values())=={'train':12,'validation':3}
    for i,g in enumerate(additions):
        roles[g] = 'validation' if i==0 else 'train'

    held = read_jsonl(OLD/'evaluation_requests.jsonl')
    held_ids = {r['pair_id'] for r in held}
    release = {r['dataset_root']+'::'+r['pair_id']:r for r in read_jsonl(ROOT/'splits/release_joint_v3/members.jsonl')}
    assert held_ids <= release.keys() and not held_ids & {r['pair_id'] for r in members}
    held_pdb = {p.upper() for hid in held_ids for p in release[hid]['pdb_ids']}
    held_groups = {release[hid]['homology_component_id'] for hid in held_ids}
    held_seqs = {x for hid in held_ids for x in release[hid]['sequence_group_ids']}
    assert not groups & held_groups and not held_seqs & {r['sequence_sha256'] for r in members}
    assert not held_pdb & {Path(f['path']).stem.upper() for r in members for f in r['raw'].values()}
    assert not questions.keys() & {r['question_id'] for r in held}
    stage = load(ROOT/'resources/esm3_encoder/staging.json')
    assert sha256(ROOT/stage['path']) == stage['sha256']
    freeze(EXP/'input_protocol.json', dict(
        parent_protocol_sha256=sha256(OLD/'protocol.json'), development_lock_sha256=sha256(DATA/'verification_inputs.lock.json'),
        heldout_requests_sha256=sha256(OLD/'evaluation_requests.jsonl'), historical_rows_sha256=sha256(OLD/'development.jsonl'),
        implementation_sha256=sha256(__file__), backbone_helper_sha256=sha256(ROOT/'conformation_grounding/esm_encoder_probe.py'),
        encoder=stage['revision'], encoder_sha256=stage['sha256'], groups=roles, heldout_group_PDB_sequence_question_overlap=0,
        design='Keep all 15 historical homology-group roles. Of the six previously unseen development groups, assign the first by SHA256(group) to validation and the other five to training. New conformations of existing groups inherit the group role. Frozen 64-question diagnostic untouched.',
        representation='Original ESM3 frozen structure codes for the two query residues and their explicit CA coordinates. Reuse previously certified historical tokens. For new pairs read both complete deposited backbones. A query lacking unambiguous N,CA,C in either state is separately recorded as unsupported and is never assigned an invented token. No fitting, score-based exclusions or test-label access.',
        scheduling='Use the original fixed budget: 64 updates, two distinct question IDs per update, common schedule per seed over the resulting train pool; report realized pool and schedule coverage.'))
    torch.set_num_threads(4)
    torch.manual_seed(20261008)
    model = StructureTokenEncoder(d_model=1024,n_heads=1,v_heads=128,n_layers=2,d_out=128,n_codes=4096).eval()
    model.load_state_dict(torch.load(ROOT/stage['path'],map_location='cpu',weights_only=True),strict=True)
    model.requires_grad_(False)
    manifests = {}
    rows, checks, rejected = [], [], []
    full_check = None
    for m in members:
        qids = m['question_ids']
        if all(qid in older for qid in qids):
            for qid in qids:
                r = older[qid]
                assert r['split']==roles[m['group']] and r['change']==targets[qid]['change']
                rows.append(dict(r, block=m['group']))
            continue
        assert not any(qid in older for qid in qids)
        ds = m['dataset_root']
        if ds not in manifests:
            manifests[ds] = {v['pair_id']:v for v in read_jsonl(ROOT/ds/'data_manifest/pilot_manifest.jsonl')}
        original = manifests[ds][m['source_pair_id']]
        norm = load(ROOT/m['normalized'])
        assert sha256(ROOT/m['normalized'])==m['normalized_sha256']
        arrays = {}
        for side in 'AB':
            raw=m['raw'][side]
            assert sha256(ROOT/raw['path'])==raw['sha256']==original['raw_sha256_'+side]
            arrays[side]=backbone(ROOT/raw['path'],original['metadata_'+side]['label_chain'],len(norm['sequence']))
        valid=np.isfinite(arrays['A']).all((1,2)) & np.isfinite(arrays['B']).all((1,2))
        supported=[q for q in qids if all(valid[p-1] for p in questions[q]['query_residues'])]
        rejected.extend(dict(question_id=q,pair_id=m['pair_id'],reason='incomplete_or_ambiguous_query_backbone') for q in qids if q not in supported)
        if not supported:
            continue
        positions=sorted({p-1 for q in supported for p in questions[q]['query_residues']})
        codes={}
        for side,coords in arrays.items():
            tensor=torch.from_numpy(coords[None])
            with torch.inference_mode():
                try:
                    z,tokens=query_encode(model,tensor,positions)
                except ValueError as e:
                    if 'KNN first-node tie' not in str(e):raise
                    vectors,all_tokens=model.encode(tensor)
                    z,tokens=vectors[0,positions],all_tokens[0,positions]
                if full_check is None:
                    vectors,all_tokens=model.encode(tensor)
                    err=float((z-vectors[0,positions]).abs().max())
                    assert torch.equal(tokens,all_tokens[0,positions]) and err<1e-5
                    full_check=dict(pair_id=m['pair_id'],state=side,query_positions=len(positions),max_abs_error=err,tokens_identical=True)
            codes[side]={p+1:int(t) for p,t in zip(positions,tokens)}
        for qid in supported:
            q, gold=questions[qid],targets[qid]
            data,truth={},{}
            for s in 'AB':
                pq=q['query_residues']; names=[f"chain_1:{p}:CA" for p in pq]
                xyz=[norm['coordinates_'+s][str(p)] for p in pq]
                for p,x in zip(pq,xyz):
                    assert np.max(np.abs(arrays[s][p-1,1].astype(float)-x))<1e-4
                assert abs(math.dist(*xyz)-gold['distances'][s])<1e-4
                truth[s]=dict(answer='contact' if gold['distances'][s]<8 else 'no_contact',distance=round(gold['distances'][s],4))
                data[s]=dict(query_atoms=names,coordinates=dict(zip(names,xyz)),frozen_ESM3_query_tokens=[codes[s][p] for p in pq])
            rows.append(dict(question_id=qid,pair_id=m['pair_id'],block=m['group'],split=roles[m['group']],input=data,targets=truth,change=gold['change']))
        checks.append(dict(pair_id=m['pair_id'],supported=len(supported),states_encoded=2,source_raw_hashes={s:m['raw'][s]['sha256'] for s in 'AB'}))
        if len(checks)%10==0:print('ENCODED_NEW_PAIRS',len(checks),flush=True)
    assert len(rows)+len(rejected)==1024 and full_check
    rows.sort(key=lambda r:r['question_id'])
    write_jsonl(EXP/'development.jsonl',rows)
    write_jsonl(OUT/'unsupported.jsonl',rejected)
    write_jsonl(OUT/'encoded_pairs.jsonl',checks)
    summary=dict(admitted_pairs=len(members),admitted_questions=len(questions),encoded_pairs=len({r['pair_id'] for r in rows}),
        supported_questions=len(rows),unsupported_questions=len(rejected),prior_rows_reused=len(older),new_questions_encoded=len(rows)-len(older),
        forward_pair_count=len(checks),full_forward_check=full_check,groups_by_role=dict(Counter(roles.values())),
        questions_by_role=dict(Counter(r['split'] for r in rows)),heldout_overlap=0,development_sha256=sha256(EXP/'development.jsonl'),
        split_sha256=sha256(EXP/'input_protocol.json'),completed_training_updates=0)
    freeze(OUT/'input_summary.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
