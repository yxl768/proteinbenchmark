"""Freeze matched native QA on the two longest common observed segments of human IDH3."""
from collections import Counter
from copy import deepcopy
from itertools import groupby
from pathlib import Path
import hashlib
import inspect
from zipfile import ZipFile, ZIP_DEFLATED

from conformation_grounding.io import ROOT, load, read_jsonl, sha256, write_jsonl
from evaluation import native_cdk2_packet_20261117 as original
from evaluation import native_partial_geometry_20261121 as observed
from evaluation import native_rearranged_evidence_20261121 as evidence
from evaluation.native_family_packet_20261115 import freeze


NAME='native_idh_core_qa_20261121'
EXP,OUT=(ROOT/d/NAME for d in ('experiments','review'))
MODEL=ROOT/'experiments/evolllama_native_20261115/model_manifest.json'
JOB='pb_idhcore21_'


def core_case():
    selected=[r for r in read_jsonl(evidence.OUT/'pair_evidence.jsonl') if r['diffraction']['decision']=='distinct' and r['family_clear']]
    assert len(selected)==1
    item,=selected
    source={r['pdb']:r for r in read_jsonl(observed.OUT/'observed_atoms.jsonl')}
    states={}
    for side in 'AB':
        pdb=item[side]
        path=ROOT/source[pdb]['path']
        assert sha256(path)==source[pdb]['sha256'] and not source[pdb]['qualified_native_state']
        states[side]=observed.geometry.state(path,max_chains=12)
    questions=[q for q in read_jsonl(observed.OUT/'observed_contact_questions.jsonl') if q['pair_id'].endswith('/'+item['A']+'_'+item['B'])]
    assert len({q['question_id'] for q in questions})==len(questions)==9
    case=dict(group=item['system'],pair_id=questions[0]['pair_id'],questions=deepcopy(questions),states=states)
    roles=questions[0]['sequences']
    spans={}
    for role,seq in roles.items():
        copies=[c for st in states.values() for c in st['chains'] if c['sequence']==seq]
        assert len(copies)==2 and len(states['A']['chains'])==len(states['B']['chains'])==2
        positions=sorted(set.intersection(*(set(c['backbone']) for c in copies)))
        runs=[[p for _,p in group] for _,group in groupby(enumerate(positions),lambda v:v[1]-v[0])]
        chosen=min(runs,key=lambda v:(-len(v),v[0]))
        start,end=chosen[0],chosen[-1]
        assert end-start+1==len(chosen)
        spans[role]=dict(start=start,end=end,original_length=len(seq),length=len(chosen),original_sequence_sha256=original.digest(seq))
        for c in copies:
            c['sequence']=seq[start-1:end]
            c['sequence_sha256']=original.digest(c['sequence'])
            c['ca']={i-start+1:c['ca'][i] for i in chosen}
            c['backbone']={i-start+1:c['backbone'][i] for i in chosen}
    for q in case['questions']:
        original_positions=list(q['positions'])
        assert q['sequences']==roles
        for i,role in enumerate('XY'):
            start,end=spans[role]['start'],spans[role]['end']
            assert start<=original_positions[i]<=end
            q['positions'][i]=original_positions[i]-start+1
        q['sequences']={k:roles[k][v['start']-1:v['end']] for k,v in spans.items()}
    freeze(OUT/'residue_mapping.json',dict(regions=spans,source_pair=[item['A'],item['B']],
        full_chains_per_state=2,queries=[dict(id=q['question_id'],original=p['positions'],input=q['positions'],change=p['change'])
            for q,p in zip(case['questions'],questions,strict=True)]))
    return case,sum(v['length'] for v in spans.values())


def build():
    freeze(EXP/'selection.json',dict(code_sha256=sha256(__file__),source_geometry=sha256(observed.OUT/'observed_contact_questions.jsonl'),
        source_independence=sha256(evidence.OUT/'pair_evidence.jsonl'),source_atoms=sha256(observed.OUT/'observed_atoms.jsonl'),
        qualification='Supplementary observed-segment native input. Pair must meet original distinct-diffraction and native-family criteria. Independently for each partner take the longest contiguous stretch with unique occupancy-one N/CA/C/O in both deposited states and all copies; break ties by lower starting position. Keep two real chains with their relative experimental pose, and the same regions in each state. No filling or joining gaps. Include all original interface questions with positions retained; report coverage and original numbering. Do not add a full-assembly result. Freeze prior to model generations.'))
    case,count=core_case()
    # Reuse the historical matched two-chain preparation and its oracle, changing only the length assertion and shard assignment.
    body=inspect.getsource(original.build)
    body=body[body.index('    prefix=templates()'):body.index('    runner=(ROOT/')]
    assert body.count('558')==3 and body.count('shard=0')==1
    body=body.replace('558','residue_count').replace('shard=0','shard=shard_by_question[q["question_id"]]')
    parallel={q['question_id']:i%3 for i,q in enumerate(sorted(case['questions'],key=lambda q:q['question_id']))}
    environment=dict(original.__dict__,EXP=EXP,OUT=OUT,shard_by_question=parallel)
    exec(compile('def prepare(case,residue_count):\n'+body,'<matched two-chain preparation>','exec'),environment)
    environment['prepare'](case,count)
    req=read_jsonl(EXP/'requests.jsonl')
    assert Counter(r['shard'] for r in req)=={0:33,1:33,2:33}
    checks=load(OUT/'qa_preflight.json')
    assert checks['passed'] and all(r['official_encoder_forward'] for r in checks['official_encoder_audit'])
    preflight={q['request_id']:q for q in checks['rows']}
    projection_rows=sum(r['projection_fusion'] for r in req)
    assert projection_rows==81
    plan=dict(questions=9,requests=99,conditions=original.COND,requests_per_shard={str(i):33 for i in range(3)},
        question_counts=dict(Counter(q['change'] for q in case['questions'])),complete_experimental_assembly=False,scope='Native two-chain inference on matched contiguous observed segments, separate from full-assembly results.',
        native_rows_per_state=count,model='EvoLlama official ProteinMPNN, ESM2, fusion and LLM',model_manifest_sha256=sha256(MODEL),
        eligibility=sha256(EXP/'selection.json'),number_mapping=sha256(OUT/'residue_mapping.json'),reference_template=sha256(original.__file__),
        effective_preparer=hashlib.sha256(body.encode()).hexdigest(),input_audit_sha256=sha256(OUT/'qa_preflight.json'),
        request_sha256=sha256(EXP/'requests.jsonl'),private_target_sha256=sha256(EXP/'targets_private.jsonl'),
        score_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),projection_rows=projection_rows,seed=20261115,
        max_input_tokens=4096,max_new_tokens=256,do_sample=False,dtype='float32')
    freeze(EXP/'protocol.json',plan)
    freeze(EXP/'units.json',[dict(unit=str(i),name=JOB+str(i),runner='worker.py',cpus=24,memory='48G',wall='06:00:00',
        python='native_evolllama_20261115/env/bin/python') for i in range(3)])
    files={'protocol.json':EXP/'protocol.json','requests.jsonl':EXP/'requests.jsonl','units.json':EXP/'units.json',
           'worker.py':ROOT/'cluster/native_idh_core_worker_20261121.py','model_manifest.json':MODEL,
           'engine.py':ROOT/'cluster/native_extension_cpu_20261117.py','shared_loader.py':ROOT/'cluster/evolllama_native_cpu_v2_20261115.py',
           'dispatch.py':ROOT/'cluster/followup_dispatch_20261120.py','collect.py':ROOT/'cluster/native_idh_core_collect_20261121.py'}
    for r in req:
        assert preflight[r['request_id']]['max_source_distance_error']<.002
        files.update({x['path']:EXP/x['path'] for x in r['pdb_files']})
    freeze(EXP/'packet.lock.json',dict(files={n:sha256(p) for n,p in files.items()},no_private_targets=True))
    files['packet.lock.json']=EXP/'packet.lock.json'
    archive=ROOT/'deliverables'/(NAME+'.zip')
    if not archive.exists():
        with ZipFile(archive,'x',ZIP_DEFLATED) as z:
            for name,p in sorted(files.items()):z.write(p,name)
    with ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==set(files)
        assert all(hashlib.sha256(z.read(n)).hexdigest()==sha256(p) for n,p in files.items())
    result=dict(archive=archive.relative_to(ROOT).as_posix(),sha256=sha256(archive),bytes=archive.stat().st_size,
        requests=len(req),questions=9,models_at_freeze=0,projection_rows=projection_rows,native_residues_per_state=count)
    freeze(OUT/'packet_receipt.json',result)
    print('NATIVE_CORE_PACKET',result,flush=True)


if __name__=='__main__':
    build()
