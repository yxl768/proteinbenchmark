"""ESM3 gate geometry and pose-conditioned interface readouts on every frozen auxiliary query in scope."""
import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import time

import numpy as np

from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.week2_pocket import fit
from evaluation.auxiliary_geometry_controls import label
from evaluation.current_esm3_reconstruction import models
from evaluation.interface_maps_20261109 import CASES, TASKS

PLAN = ROOT/'experiments/contact_paper_20261109/representation_protocol.json'
DEFAULT = ROOT/'review/contact_paper_20261109/representation'


def backbone(struct, state, chain):
    seq = chain['chemical_sequence']
    geo.require(seq==struct['sequences'][chain['label_chain']], 'Source chain changed')
    xyz = np.full((len(seq),3,3),np.inf,dtype=np.float32)
    for pos in range(1,len(seq)+1):
        try:
            atoms = [geo.atom(struct,chain['label_chain'],pos,n)['xyz'] for n in ('N','CA','C')]
        except ValueError as exc:
            if str(exc) not in ('missing_or_ambiguous_query_atom','query_atom_altloc_or_occupancy'):
                raise
            continue
        xyz[pos-1] = [geo.transformed(struct,chain,p,state.get('assembly_id')) for p in atoms]
    return xyz


def decode(xyz,encoder,decoder):
    import torch
    from esm.utils.constants.esm3 import VQVAE_SPECIAL_TOKENS as S
    ok = np.isfinite(xyz).all(axis=(1,2))
    if len(xyz)>512 or ok.sum()<6:
        return None
    with torch.inference_mode():
        _,ids = encoder.encode(torch.from_numpy(xyz[None]))
        ids[0,~torch.from_numpy(ok)] = S['MASK']
        tokens = torch.cat((ids.new_tensor([[S['BOS']]]),ids,ids.new_tensor([[S['EOS']]])),dim=1)
        result = decoder.decode(tokens)['bb_pred'][0,1:-1].numpy()
    geo.require(result.shape==xyz.shape and np.isfinite(result).all(), 'Invalid decoded backbone')
    return result[:,1,:].astype(float),ids[0].numpy()


def register(chains, omitted):
    observed = [np.isfinite(c['raw']).all(axis=(1,2)) for c in chains['A']+chains['B']]
    common = set(np.flatnonzero(np.logical_and.reduce(observed))) - omitted
    ix = sorted(common)
    geo.require(len(ix)>=6,'Insufficient non-query pose anchors')
    frames, residual = {},{}
    for key,state,target,perm in [('A','A','A',(0,1)),('B','B','B',(0,1)),
                                  ('B_pose_A','B','A',(0,1)),('B_pose_A_swap','B','A',(1,0))]:
        coords,stats = [],[]
        for i,j in enumerate(perm):
            moving = chains[state][i]['decoded']
            ref = chains[target][j]['raw'][:,1,:].astype(float)
            R,t,_ = fit(ref[ix],moving[ix])
            coords.append(moving@R+t)
            stats.append(float(np.sqrt(np.mean(np.sum((coords[-1][ix]-ref[ix])**2,axis=1)))))
        frames[key],residual[key] = coords,stats
    return frames,dict(anchor_positions=[int(i)+1 for i in ix],rmsd_A=residual)


def symmetric(coords,pos):
    i,j = pos
    left,right = coords
    return min(math.dist(left[i],right[j]),math.dist(left[j],right[i]))


def run(out):
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(20261008)
    started = time.perf_counter()
    selected = [r for r in read_jsonl(CASES) if (r['pool'],r['task']) in
                [('auxiliary_development','distance'),('auxiliary_heldout','interface')]]
    geo.require(Counter(r['task'] for r in selected)=={'distance':64,'interface':19},'Cohort differs')
    groups = defaultdict(list)
    for q in selected:
        groups[q['pair_id']].append(q)
    pairs = {p['pair_id']:p for p in read_jsonl(TASKS/'pairs.jsonl') if p['pair_id'] in groups}
    enc = load(ROOT/'resources/esm3_encoder/staging.json')
    dec = load(ROOT/'resources/esm3_decoder/staging.json')['files'][0]
    for r in (enc,dec):
        with (ROOT/r['path']).open('rb') as stream:
            geo.require(hashlib.file_digest(stream,'sha256').hexdigest()==r['sha256'],'ESM3 weight changed')
    encoder,decoder = models(ROOT/enc['path'],ROOT/dec['path'])
    results,poses,inputs,structures,cache = [],{},{},{},{}
    (out/'backbones').mkdir(parents=True,exist_ok=True)
    for pid,qs in sorted(groups.items()):
        states = pairs[pid]['states']
        chains = defaultdict(list)
        task = qs[0]['task']
        for side,state in states.items():
            path = geo.safe_path(TASKS,state['path'])
            geo.require(sha256(path)==state['sha256'],'Changed CIF')
            if state['sha256'] not in structures:
                structures[state['sha256']] = geo.read_cif(path)
            struct = structures[state['sha256']]
            geo.check_state_identity(struct['doc'],state)
            for c in state['chains']:
                key = '/'.join(map(str,[state['sha256'],state.get('assembly_id'),c['label_chain'],c.get('operation_id')]))
                if key not in cache:
                    xyz = backbone(struct,state,c)
                    output = decode(xyz,encoder,decoder)
                    info = dict(pdb_id=state['pdb_id'],chain=c['label_chain'],operation=c.get('operation_id'),
                                raw_path=state['path'],length=len(xyz),observed=int(np.isfinite(xyz).all(axis=(1,2)).sum()),
                                supported=output is not None)
                    decoded = None
                    if output is not None:
                        decoded,ids = output
                        dest = out/'backbones'/(hashlib.sha256(key.encode()).hexdigest()[:18]+'.npz')
                        np.savez_compressed(dest,raw=xyz,decoded=decoded,tokens=ids)
                        info.update(file=dest.relative_to(out).as_posix(),sha256=sha256(dest))
                    inputs[key] = info
                    cache[key] = dict(raw=xyz,decoded=decoded)
                chains[side].append(cache[key])
        have = all(c['decoded'] is not None for v in chains.values() for c in v)
        if task=='interface' and have:
            omit = {p-1 for q in qs for p in q['positions']}
            frames,poses[pid] = register(chains,omit)
        for q in qs:
            r = dict(pair_id=pid,question_id=q['question_id'],task=task,tier=q['tier'],truth=q['label'],
                     deposited=q['distances_angstrom'],supported=have,predicted=None,distances=None,correct=False)
            if have and task=='distance':
                distances = {}
                for s,state in states.items():
                    ix = geo.author_groups(structures[state['sha256']],state['chains'][0]['label_chain'],q['definition'])
                    ix = [np.array(g)-1 for g in ix]
                    chain = chains[s][0]
                    if not all(np.isfinite(chain['raw'][g]).all() for g in ix):
                        r['supported'] = False
                        break
                    centers = [chain['decoded'][g].mean(axis=0) for g in ix]
                    distances[s] = math.dist(*centers)
                if r['supported']:
                    r['distances'] = distances
                    r['predicted'] = label(distances['A'],distances['B'],task,None)
            if have and task=='interface':
                idx = np.array(q['positions'])-1
                r['supported'] = all(np.isfinite(c['raw'][idx]).all() for group in chains.values() for c in group)
                if r['supported']:
                    ds = {key:symmetric(coords,idx) for key,coords in frames.items()}
                    r['distances'] = ds
                    r['predicted'] = label(ds['A'],ds['B'],task,'CA')
                    r['reuse_A_pose'] = {k:label(ds['A'],ds[k],task,'CA') for k in ('B_pose_A','B_pose_A_swap')}
            r['correct'] = r['truth']==r['predicted']
            results.append(r)
        print(pid,task,len(qs),flush=True)
    write_jsonl(out/'question_predictions.jsonl',results)
    dump(out/'inputs.json',inputs)
    dump(out/'poses.json',poses)
    stats = {}
    for task in ('distance','interface'):
        subset = [r for r in results if r['task']==task]
        stats[task] = {}
        for group in ['all','changed','stable']+sorted({r['tier'] for r in subset}):
            rows = [r for r in subset if group=='all' or group==r['tier'] or
                    group==('changed' if r['truth'] in ('increased','decreased','gained','lost') else 'stable')]
            stat = dict(questions=len(rows),pairs=len({r['pair_id'] for r in rows}),supported=sum(r['supported'] for r in rows),
                        correct=sum(r['correct'] for r in rows),truth_counts=dict(Counter(r['truth'] for r in rows)))
            if task=='interface':
                stat['reuse_A_pose_correct'] = {k:sum(r.get('reuse_A_pose',{}).get(k)==r['truth'] for r in rows)
                                                 for k in ('B_pose_A','B_pose_A_swap')}
            stats[task][group] = stat
    dump(out/'summary.json',dict(metrics=stats,encoder_forwards=sum(i['supported'] for i in inputs.values()),
         decoder_forwards=sum(i['supported'] for i in inputs.values()),seconds=time.perf_counter()-started,
         encoder_sha256=enc['sha256'],decoder_sha256=dec['sha256'],protocol_sha256=sha256(PLAN),code_sha256=sha256(__file__),
         torch=str(torch.__version__),predictions_sha256=sha256(out/'question_predictions.jsonl'),human_signatures=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    run(parser.parse_args().output)
