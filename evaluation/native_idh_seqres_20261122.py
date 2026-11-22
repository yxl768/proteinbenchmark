"""Two full IDH3 sequences and a common experimentally observed backbone mask in the native model."""
from collections import Counter
from copy import deepcopy
import hashlib
import inspect
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from conformation_grounding.io import ROOT, load, read_jsonl, sha256
from cluster.native_seqres_input_20261122 import ONE, parse_seqres_pdb
from evaluation import native_cdk2_packet_20261117 as templates
from evaluation import native_partial_geometry_20261121 as observed
from evaluation import package_native_contact_readout_20261120 as options
from evaluation.native_family_packet_20261115 import freeze


NAME='native_idh_seqres_20261122'
EXP,OUT=(ROOT/d/NAME for d in ('experiments','review'))
MANIFEST=ROOT/'experiments/evolllama_native_20261115/model_manifest.json'
PARSER=ROOT/'cluster/native_seqres_input_20261122.py'
THREE={v:k for k,v in ONE.items()}


def with_seqres(text,mapping,state):
    lines=[]
    for m,c in zip(mapping.values(),state['chains'],strict=True):
        seq=c['sequence'];chain=m['pdb_chain'];start=m['pdb_residue_numbers'][0]
        assert len(seq)==m['residues']
        lines.append(f'REMARK 950 SEQRES_START {chain} {start}')
        for i in range(0,len(seq),13):
            letters=' '.join(THREE[v] for v in seq[i:i+13])
            lines.append(f'SEQRES {i//13+1:3} {chain} {len(seq):4}  {letters}')
    return '\n'.join(lines)+'\n'+text


def load_case():
    directory=ROOT/'review/native_rearranged_evidence_20261121'
    item,=[r for r in read_jsonl(directory/'pair_evidence.jsonl') if r['family_clear'] and r['diffraction']['decision']=='distinct']
    raw={r['pdb']:r for r in read_jsonl(observed.OUT/'observed_atoms.jsonl')}
    qs=[q for q in read_jsonl(observed.OUT/'observed_contact_questions.jsonl') if q['pair_id']==item['system']+'/'+item['A']+'_'+item['B']]
    assert len(qs)==9 and (item['A'],item['B'])==('5GRI','5YVT')
    states={};masks={};coverage={}
    for side in 'AB':
        pdb=item[side];path=ROOT/raw[pdb]['path'];assert sha256(path)==raw[pdb]['sha256']
        states[side]=observed.geometry.state(path,max_chains=12)
        assert len(states[side]['chains'])==2
        assert observed.atom_witnesses(path,states[side])==raw[pdb]['atom_table_check']
    for i,role in enumerate('XY'):
        a,b=[st['chains'][i] for st in states.values()]
        assert a['sequence']==b['sequence']==qs[0]['sequences'][role]
        shared=set(a['backbone'])&set(b['backbone']);size=len(a['sequence'])
        assert all(q['positions'][i] in shared for q in qs)
        masks[role]=[j in shared for j in range(1,size+1)]
        coverage[role]=dict(length=size,common=len(shared),A=len(a['backbone']),B=len(b['backbone']),
            masked_positions=[j for j in range(1,size+1) if j not in shared])
        for c in (a,b):
            c['backbone']={j:c['backbone'][j] for j in sorted(shared)}
            c['ca']={j:c['ca'][j] for j in sorted(shared)}
    mask=masks['X']+masks['Y']
    assert len(mask)==693 and sum(mask)>571 and not all(mask)
    freeze(OUT/'coordinate_support.json',dict(source={p:raw[p]['sha256'] for p in (item['A'],item['B'])},
        independent_domain_record=sha256(directory/'pair_evidence.jsonl'),chains=coverage,full_rows=len(mask),
        observed_rows=sum(mask),masked_rows=len(mask)-sum(mask),common_mask=mask,
        queries=[dict(id=q['question_id'],positions=q['positions'],source_distances=q['distances']) for q in qs]))
    return dict(pair_id=qs[0]['pair_id'],group=item['system'],states=states,questions=qs),mask


def validate_parser(mask):
    """Use a fully observed prior control to check numeric equivalence at the parser boundary."""
    util,encoder=templates.official_encoder();ctx=encoder.forward.__globals__
    previous=ROOT/'experiments/native_idh_core_qa_20261121'
    ctl=next(r for r in read_jsonl(previous/'requests.jsonl') if r['condition']=='paired')
    old=previous/ctl['pdb_files'][0]['path'];standard,=util.parse_PDB(str(old),ca_only=False)
    assert standard['seq']==ctl['sequences'][0]
    chains=sorted(k[10:] for k in standard if k.startswith('seq_chain_'))
    states={'chains':[{'sequence':standard['seq_chain_'+c]} for c in chains]}
    maps={c:dict(pdb_chain=c,pdb_residue_numbers=[1,len(row['sequence'])],residues=len(row['sequence'])) for c,row in zip(chains,states['chains'])}
    control=OUT/'parser_control.pdb';control.parent.mkdir(parents=True,exist_ok=True)
    data=with_seqres(old.read_text(),maps,states).encode()
    if control.exists():assert control.read_bytes()==data
    else:control.write_bytes(data)
    converted,=parse_seqres_pdb(str(control));assert {k:v for k,v in standard.items() if k!='name'}=={k:v for k,v in converted.items() if k!='name'}
    with torch.inference_mode(): expected=encoder([str(old)])['representation']
    ctx['parse_PDB']=parse_seqres_pdb
    with torch.inference_mode(): actual=encoder([str(control)])['representation']
    assert torch.equal(expected,actual)
    freeze(OUT/'parser_control.json',dict(original=sha256(old),with_SEQRES=sha256(control),rows=len(standard['seq']),
        identical_features=True,max_absolute_difference=float((expected-actual).abs().max()),parser_sha256=sha256(PARSER)))
    class Source:
        parse_PDB=staticmethod(parse_seqres_pdb)
        tied_featurize=staticmethod(util.tied_featurize)
    return Source,encoder


def once(body,old,new):
    assert body.count(old)==1,old
    return body.replace(old,new)


def build():
    freeze(EXP/'eligibility.json',dict(builder=sha256(__file__),parser_sha256=sha256(PARSER),
        paired_core=sha256(ROOT/'experiments/native_idh_core_qa_20261121/protocol.json'),
        five_option_reference=sha256(ROOT/'experiments/native_idh_choice_20261122/plan.json'),
        selection='All nine IDH3 questions. Keep both complete deposited sequences, full original residue indices and the biological assembly pose. Supply only occupancy-one, unique N/CA/C/O common to both states. At other positions preserve the sequence and pass an explicit absent-coordinate row to the unmodified official ProteinMPNN featurizer. The weights, sequence encoding, fusion and LLM are unchanged. Require exact agreement on a fully observed control, zero masked structure representations, actual cross-chain neighbors, SE(3) and identifier invariance, and independent coordinate agreement for each question. This additional input contract is reported separately from the complete-measured-backbone and contiguous-region experiments.'))
    case,mask=load_case()
    support=load(OUT/'coordinate_support.json');qshard={s:i%3 for i,s in enumerate(sorted(q['question_id'] for q in case['questions']))}
    body=inspect.getsource(templates.build);body=body[body.index('    prefix=templates()'):body.index('    runner=(ROOT/')]
    assert body.count('558')==3;body=body.replace('558','693')
    body=once(body,'util,encoder=official_encoder()','util,encoder=validate_parser(common_mask)')
    body=once(body,'raw=st.make_pdb_string().encode()','raw=with_seqres(st.make_pdb_string(),mapping,state).encode()')
    body=once(body,'tensor[2].all()','tensor[2][0].bool().tolist()==common_mask')
    body=once(body,'assembly_checks.append(dict(',"assert (encoded['representation'][0,~tensor[2][0].bool()]==0).all()\n            assembly_checks.append(dict(")
    body=once(body,'masked_rows=0','masked_rows=common_mask.count(False)')
    body=once(body,'shard=0','shard=qshard[q["question_id"]]')
    env=dict(templates.__dict__,EXP=EXP,OUT=OUT,validate_parser=validate_parser,common_mask=mask,with_seqres=with_seqres,qshard=qshard)
    exec(compile('def prepare(case):\n'+body,'<full SEQRES and matched natural mask>','exec'),env);env['prepare'](case)
    free=read_jsonl(EXP/'requests.jsonl');checks=load(OUT/'qa_preflight.json')
    ob=inspect.getsource(options.build);ob=ob[ob.index('    parsed={}'):ob.index('    assert len(requests)==208')]+"    return requests,gold,checks,files\n"
    # The parent QA manifest is written below, so only read its frozen request and answer hashes here.
    ob=once(ob,"['protocol.json','requests.jsonl','targets_private.jsonl']","['eligibility.json','requests.jsonl','targets_private.jsonl']")
    env=dict(options.__dict__,NAME=NAME+'_choices',EXP=EXP,OUT=OUT,PARENTS=[NAME],TEXT=options.TEXT.replace('the complete protein blocks','the supplied two-chain protein blocks'))
    exec(compile('def prepare():\n'+ob,'<same five-option protocol>','exec'),env);choices,gold,cc,unused=env['prepare']()
    choices=[dict(r,shard=qshard[r['question_id']]) for r in choices]
    freeze(EXP/'choices.jsonl',choices,True);freeze(EXP/'choice_targets_private.jsonl',gold,True);freeze(OUT/'choice_geometry.json',cc)
    assert len(free)==99 and len(choices)==72 and len({r['request_id'] for r in free+choices})==171
    assert all(max(r['max_source_distance_error'] for r in rs)<.002 for rs in (checks['rows'],cc))
    plan=dict(questions=9,free=99,options=72,per_shard={str(k):v for k,v in Counter(r['shard'] for r in free+choices).items()},
        full_rows=693,common_rows=sum(mask),mask_sha256=sha256(OUT/'coordinate_support.json'),parser_control=sha256(OUT/'parser_control.json'),
        mask_bits_sha256=hashlib.sha256(bytes(mask)).hexdigest(),official_source_sha256={f:sha256(ROOT/'resources/native_multichain_20261115/evolllama/upstream'/f) for f in ('src/model/protein_mpnn_utils.py','src/model/structure_encoder.py','src/model/core.py','src/model/projection.py')},
        reference_geometry_sha256=sha256(OUT/'choice_geometry.json'),requests_sha256=sha256(EXP/'requests.jsonl'),choices_sha256=sha256(EXP/'choices.jsonl'),
        free_labels=sha256(EXP/'targets_private.jsonl'),choice_labels=sha256(EXP/'choice_targets_private.jsonl'),model_manifest_sha256=sha256(MANIFEST),
        eligibility=sha256(EXP/'eligibility.json'),transform_sha256=templates.digest(body),choice_template_sha256=templates.digest(ob),
        free_scorer=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),max_free_tokens=256,max_choice_tokens=1,device='cpu',dtype='float32')
    assert plan['per_shard']=={'0':57,'1':57,'2':57};freeze(EXP/'protocol.json',plan)
    freeze(EXP/'units.json',[dict(unit=str(j),name='pb_idhmask22_'+str(j),runner='worker.py',python='native_evolllama_20261115/env/bin/python',cpus=24,memory='48G',wall='04:00:00') for j in range(3)])
    files={n:EXP/n for n in ('protocol.json','requests.jsonl','choices.jsonl','units.json')}
    for row in free+choices:
        for f in row['pdb_files']:files[f['path']]=EXP/f['path']
    files.update({'input_parser.py':PARSER,'model_manifest.json':MANIFEST,'worker.py':ROOT/'cluster/native_idh_mask_worker_20261122.py',
        'shared_loader.py':ROOT/'cluster/evolllama_native_cpu_v2_20261115.py','dispatch.py':ROOT/'cluster/followup_dispatch_20261120.py'})
    freeze(EXP/'packet.lock.json',dict(files={n:sha256(p) for n,p in files.items()},private_labels_absent=True));files['packet.lock.json']=EXP/'packet.lock.json'
    archive=ROOT/'deliverables'/(NAME+'.zip')
    if not archive.exists():
        with ZipFile(archive,'x',ZIP_DEFLATED) as z:
            for n,p in sorted(files.items()):z.write(p,n)
    with ZipFile(archive) as z:assert z.testzip() is None and set(z.namelist())==set(files) and all(hashlib.sha256(z.read(n)).hexdigest()==sha256(p) for n,p in files.items())
    receipt=dict(bytes=archive.stat().st_size,archive=archive.relative_to(ROOT).as_posix(),sha256=sha256(archive),full_rows=693,common_rows=support['observed_rows'],free=99,options=72)
    freeze(OUT/'packet_receipt.json',receipt);print('SEQRES_PACKET',receipt,flush=True)


if __name__=='__main__':build()
