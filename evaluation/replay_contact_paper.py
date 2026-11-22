"""Recompute the contact-paper results in an unpacked capsule without network or model weights."""
import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256
from conformation_grounding.evaluate import score
from conformation_grounding.paper_evaluate import summarize
from conformation_grounding.prompts import parse_payload
from conformation_grounding.run import extract_json
from evaluation import interface_maps_20261109 as interface
from evaluation import interface_development_20261109 as interface_development
from evaluation import pocket_access_20261109 as pocket
from evaluation import pocket_assembly_20261109 as assembly
from evaluation import pocket_target_assemblies as target_assemblies
from evaluation.auxiliary_geometry_controls import label
from evaluation import contact_tool_review


DATA=ROOT/'review/contact_paper_20261109'


def main_contact():
    """Rebuild all formal targets from the visible coordinates, then reparse all 4,012 original answers."""
    packet=ROOT/'deliverables/formal_coordinates_20261029_v3'
    name='qwen35_9b_heldout_coordinates_20261027'
    archived=ROOT/'review/formal_heldout_scored_20261029'
    run=archived/'runs'/name
    lock=load(packet/'packet.lock.json')
    cfg=load(run/'run_config.json')
    geo.require(sha256(packet/'requests.jsonl')==lock['files']['requests.jsonl'] and
                cfg['plan_lock_sha256']==sha256(ROOT/'experiments/paper_core_v2_20261026/experiment.lock.json'),
                'Formal coordinate inputs changed')
    inputs={r['request_id']:r for r in read_jsonl(packet/'requests.jsonl')}
    responses=read_jsonl(run/'responses.jsonl')
    output={r['request_id']:r for r in responses}
    ids=cfg['selected_request_ids']
    geo.require(len(ids)==len(set(ids))==len(responses)==4012 and set(ids)==set(inputs)==set(output),
                'Formal request inventory differs')
    completion=load(run/'completion.json')
    geo.require(completion['responses_sha256']==sha256(run/'responses.jsonl') and completion['config_sha256']==sha256(run/'run_config.json'),
                'Formal generation bytes differ')
    targets=[]
    by_question=defaultdict(dict)
    for rid in ids:
        r=inputs[rid]
        response=output[rid]
        geo.require(hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']==response['prompt_sha256']
                    and extract_json(response['raw_response'])==response['prediction'],'Formal input or response parse differs')
        p=parse_payload(r['prompt'])
        a,b=p['query_atoms']
        d=math.dist(p['coordinates'][a],p['coordinates'][b])
        geo.require(p['contact_cutoff_angstrom']==8 and r['condition']=='coordinates' and r['pool']=='main_heldout',
                    'Formal task changed')
        target={k:v for k,v in r.items() if k!='prompt'}
        target.update(answer='contact' if d<8 else 'no_contact',distance_angstrom=d,atom_pair=[a,b],expected_abstain=False)
        targets.append(target)
        group=by_question[r['question_id']]
        geo.require(r['state'] not in group,'Duplicate question state')
        group[r['state']]=(target['answer'],score(response['prediction'],target,.5))
    metrics=summarize(targets,responses,True)
    expected=load(archived/'scored'/name/'metrics.json')['results']['contact/coordinates']
    fields=('pair_acc_micro','pair_acc_macro_protein','pair_acc_macro_group','pair_acc_ci95','changed_pair_acc',
            'stable_pair_acc','evidence_pair_acc_macro_protein','technical_failure_count','abstain_count','statistical_blocks','protein_pairs')
    for k in fields:
        check(metrics[k],expected[k],'9B/'+k)
    geo.require(all(set(states)=={'A','B'} for states in by_question.values()),'Incomplete formal pair')
    return dict(responses=len(ids),questions=len(by_question),correct=sum(all(s[1]['correct'] for s in pair.values()) for pair in by_question.values()),
                evidence_correct=sum(all(s[1]['evidence_correct'] for s in pair.values()) for pair in by_question.values()),
                changed_correct=sum(pair['A'][0]!=pair['B'][0] and all(s[1]['correct'] for s in pair.values()) for pair in by_question.values()),
                **{k:metrics[k] for k in fields})


def native_responses():
    packet=ROOT/'deliverables/native_evaluation_20261027'
    geo.require(sha256(packet/'requests.jsonl')==load(packet/'packet.lock.json')['files']['requests.jsonl'],
                'Native request packet changed')
    cohort={r['request_id']:r for r in read_jsonl(packet/'requests.jsonl') if r['pool']=='main_heldout'}
    base=ROOT/'review/missing_runs_20261107/native_heldout/runs'
    seen=set()
    conditions=defaultdict(lambda:defaultdict(set))
    seq_limit=0
    emitted_labels=0
    for run in sorted(base.glob('prot2chat_heldout_*')):
        cfg=load(run/'run_config.json')
        done=load(run/'completion.json')
        geo.require(done['config_sha256']==sha256(run/'run_config.json') and done['responses_sha256']==sha256(run/'responses.jsonl'),
                    'Native response archive changed')
        rows=read_jsonl(run/'responses.jsonl')
        geo.require({r['request_id'] for r in rows}==set(cfg['selected_request_ids']),'Native run scope differs')
        for r in rows:
            rid=r['request_id']
            q=cohort[rid]
            geo.require(rid not in seen and r['prompt_sha256']==q['prompt_sha256'] and isinstance(r['raw_response'],str),
                        'Missing or duplicate native original')
            seen.add(rid)
            try:
                extract_json(r['raw_response'])
            except ValueError:
                geo.require(r['prediction'] is None and r['error'] is not None,'Stored and reparsed native response differ')
            else:
                raise ValueError('The archived native run contains a parsable response')
            conditions[q['condition']][q['question_id']].add(q['state'])
            if q['condition']=='sequence_only':
                seq_limit+=int(r['usage']['output_tokens']==512)
            else:
                emitted_labels+=int(re.search(r'\b(?:no_contact|contact)\b',r['raw_response'],flags=re.I) is not None)
    geo.require(seen==set(cohort) and len(seen)==1168 and all(x=={'A','B'} for v in conditions.values() for x in v.values()),
                'Incomplete native paired denominator')
    return dict(raw_responses=len(seen),paired_questions_by_condition={k:len(v) for k,v in conditions.items()},
                parseable=0,standalone_structural_labels=emitted_labels,sequence_at_limit=seq_limit,compliant_abstentions=0)


def check(actual, expected, where):
    if isinstance(expected,dict):
        geo.require(set(actual)==set(expected),'Fields differ: '+where)
        for key,value in expected.items():
            check(actual[key],value,where+'/'+key)
    elif isinstance(expected,list):
        geo.require(len(actual)==len(expected),'Length differs: '+where)
        for i,(a,b) in enumerate(zip(actual,expected)):
            check(a,b,where+'/'+str(i))
    elif isinstance(expected,float):
        geo.require(math.isclose(actual,expected,rel_tol=1e-9,abs_tol=1e-6),'Numeric difference: '+where)
    else:
        geo.require(actual==expected,'Result differs: '+where)


def aligned_backbone(moving, target, anchors):
    """Fit a proper rotation with SciPy's vector alignment, independently of the original Kabsch routine."""
    ref=target[anchors].astype(float)
    src=moving[anchors].astype(float)
    rotation,_=Rotation.align_vectors(ref-ref.mean(0),src-src.mean(0))
    return rotation.apply(moving-src.mean(0))+ref.mean(0)


def replay_representations():
    exp=DATA/'representation'
    registry=load(exp/'inputs.json')
    predictions={q['question_id']:q for q in read_jsonl(exp/'question_predictions.jsonl')}
    selected=[q for q in read_jsonl(interface.CASES) if (q['pool'],q['task']) in
              (('auxiliary_development','distance'),('auxiliary_heldout','interface'))]
    geo.require(len(selected)==len(predictions)==len({q['question_id'] for q in selected}),'Query scope mismatch')
    by_pair=defaultdict(list)
    for q in selected:
        by_pair[q['pair_id']].append(q)
    pairs={r['pair_id']:r for r in read_jsonl(interface.TASKS/'pairs.jsonl') if r['pair_id'] in by_pair}
    structures,backbones={},{}
    counts=Counter()
    for pid,qs in by_pair.items():
        states=pairs[pid]['states']
        chains=defaultdict(list)
        for side,s in states.items():
            if s['sha256'] not in structures:
                f=interface.TASKS/s['path']
                geo.require(sha256(f)==s['sha256'],'Source structure changed')
                structures[s['sha256']]=geo.read_cif(f)
            structure=structures[s['sha256']]
            geo.check_state_identity(structure['doc'],s)
            for c in s['chains']:
                key='/'.join(map(str,[s['sha256'],s.get('assembly_id'),c['label_chain'],c.get('operation_id')]))
                if key not in backbones:
                    archive=exp/registry[key]['file']
                    geo.require(sha256(archive)==registry[key]['sha256'],'Decoded backbone hash differs')
                    with np.load(archive,allow_pickle=False) as z:
                        raw,decoded=z['raw'],z['decoded']
                        geo.require(z['tokens'].shape==(len(raw),) and np.isfinite(decoded).all(),'Invalid backbone')
                    observed=np.zeros(len(raw),dtype=bool)
                    for i in range(len(raw)):
                        try:
                            source=[geo.atom(structure,c['label_chain'],i+1,name)['xyz'] for name in ('N','CA','C')]
                        except ValueError as exc:
                            if str(exc) not in ('missing_or_ambiguous_query_atom','query_atom_altloc_or_occupancy'):
                                raise
                            continue
                        observed[i]=True
                        xyz=np.array([geo.transformed(structure,c,v,s.get('assembly_id')) for v in source],dtype=np.float32)
                        geo.require(np.array_equal(xyz,raw[i]),'Model input differs from deposited coordinates')
                    geo.require(np.array_equal(np.isfinite(raw).all(axis=(1,2)),observed),'Input mask differs')
                    backbones[key]=(raw[:,1,:],decoded,observed)
                chains[side].append(backbones[key])
        if qs[0]['task']=='interface':
            common=np.logical_and.reduce([chain[2] for group in chains.values() for chain in group])
            for q in qs:
                common[np.asarray(q['positions'])-1]=False
            anchors=np.flatnonzero(common)
            check((anchors+1).tolist(),load(exp/'poses.json')[pid]['anchor_positions'],pid+'/anchors')
            frames={}
            for key,side,target,order in [('A','A','A',(0,1)),('B','B','B',(0,1)),
                     ('B_pose_A','B','A',(0,1)),('B_pose_A_swap','B','A',(1,0))]:
                frames[key]=[aligned_backbone(chains[side][i][1],chains[target][j][0],anchors) for i,j in enumerate(order)]
        for q in qs:
            task=q['task']
            ident=q['question_id']
            record=predictions[ident]
            raw={side:geo.distance_for(q,s,structures[s['sha256']]) for side,s in states.items()}
            check(raw,record['deposited'],ident+'/deposited')
            geo.require(label(raw['A'],raw['B'],task,q.get('metric'))==record['truth']==q['label'],'Truth differs')
            distances={}
            if task=='distance':
                for side,s in states.items():
                    groups=geo.author_groups(structures[s['sha256']],s['chains'][0]['label_chain'],q['definition'])
                    x=chains[side][0][1]
                    distances[side]=math.dist(*(x[np.asarray(group)-1].mean(0) for group in groups))
            else:
                i,j=np.asarray(q['positions'])-1
                for key,(left,right) in frames.items():
                    distances[key]=min(np.linalg.norm(left[i]-right[j]),np.linalg.norm(left[j]-right[i]))
                for target in ('B_pose_A','B_pose_A_swap'):
                    pred=label(distances['A'],distances[target],task,q['metric'])
                    check(pred,record['reuse_A_pose'][target],ident+'/'+target)
                    counts[target]+=int(pred==q['label'])
            check(distances,record['distances'],ident+'/decoded')
            pred=label(distances['A'],distances['B'],task,q.get('metric'))
            check(pred,record['predicted'],ident)
            counts[task]+=int(pred==record['truth'])
    geo.require(set(backbones)==set(registry),'Unused or missing model inputs')
    summary=load(exp/'summary.json')['metrics']
    for task in ('distance','interface'):
        check(counts[task],summary[task]['all']['correct'],task)
    check({k:counts[k] for k in ('B_pose_A','B_pose_A_swap')},summary['interface']['all']['reuse_A_pose_correct'],'pose')
    return dict(model_inputs=len(backbones),raw_structures=len(structures),questions=len(selected),correct=dict(counts))


def replay_tools(temporary):
    result={}
    for track in ('archived_direct','gpu','cpu_prefix'):
        stored=DATA/track
        cmd=[sys.executable,'-B','-m','evaluation.score_contact_tools_20261109',track,'--output',str(temporary)]
        if track!='archived_direct':
            receipt=load(stored/'import_receipt.json')
            cmd.extend(['--archive',str(DATA/'received'/receipt['source_archive']),'--sha256',receipt['archive_sha256']])
        subprocess.run(cmd,cwd=ROOT,check=True)
        fresh=temporary/track
        check(read_jsonl(fresh/'questions.jsonl'),read_jsonl(stored/'questions.jsonl'),track+'/questions')
        old=load(stored/'summary.json')
        new=load(fresh/'summary.json')
        # JSONL newline conventions can differ by OS; the semantic rows were checked above.
        for name in ('cost','statistics','track','seed','n_bootstrap'):
            check(new[name],old[name],track+'/'+name)
        if track!='archived_direct':
            check(load(fresh/'agent_routes.json'),load(stored/'agent_routes.json'),track+'/tool_routes')
        result[track]={m:[metrics['correct']['successes'],metrics['evidence_correct']['successes']]
                       for m,metrics in new['statistics']['all'].items()}
    contact_tool_review.run(DATA,temporary/'tool_review')
    check(read_jsonl(temporary/'tool_review/agent_evidence_review.jsonl'),
          read_jsonl(DATA/'tool_review/agent_evidence_review.jsonl'),'18 AI-reviewed questions')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,help='Write a verification receipt outside the capsule.')
    args=p.parse_args()
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        pocket.run(work/'pocket')
        assembly.run(work/'assembly_access',work/'pocket')
        target_assemblies.run(work/'target_assemblies',work/'pocket',work/'assembly_access')
        interface.run(work/'interface')
        interface_development.run(work/'interface_development')
        for folder,names in [('pocket',['pairs','measurements']),('assembly_access',['pairs']),
                             ('target_assemblies',['pairs']),('interface',['pairs']),('interface_development',['candidate_review','maps'])]:
            for stem in names:
                name=stem+'.jsonl'
                check(read_jsonl(work/folder/name),read_jsonl(DATA/folder/name),folder+'/'+name)
        result=dict(main_contact=main_contact(),native=native_responses(),pocket=load(work/'pocket/summary.json')['conditions'],
                    first_assembly_pairs=load(work/'assembly_access/summary.json')['paired_supported'],
                    target_assembly_pairs=load(work/'target_assemblies/summary.json')['paired_supported'],
                    interface_questions=load(work/'interface/summary.json')['frozen_questions'],
                    new_development_dimers=load(work/'interface_development/summary.json')['selected_blocks'],
                    representations=replay_representations(),tool_scores=replay_tools(work))
    if args.report:
        dump(args.report,result)
    print(result,flush=True)


if __name__=='__main__':
    main()
