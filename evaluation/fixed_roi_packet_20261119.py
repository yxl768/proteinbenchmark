"""Freeze full target-chain coordinate and numeric-fact QA for six new families."""
import json
import math
from zipfile import ZipFile,ZIP_DEFLATED
import gemmi
import numpy as np
from Bio.SeqUtils import seq1
from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from conformation_grounding.week2_pocket import RADII
from evaluation.strict_fixed_site_20261119 import original,site_match
from evaluation.md_reaudit_pockets_20261114 import digest
from evaluation.pocket_family_blind_20261115 import freeze

NAME='fixed_roi_blind_qa_20261119'
EXP,OUT=[ROOT/d/NAME for d in ['experiments','review']]
CONDITIONS=['full_atoms','facts','swapped_facts','se3_full_atoms','sequence','missing_B_facts']
FIELDS=['aperture_A','aperture_B','delta_aperture','volume_A','volume_B','delta_volume','reachable_A','reachable_B']
BASE=ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json'

RULES='''Measure the same fixed geometric site in states A and B. Report only the primary target-chain, local-anchor metrics defined below. No biological opening, ligand affinity, absolute open/closed or assembly-wide conclusion is requested. Return only one JSON object with exactly these eight keys: aperture_A, aperture_B, delta_aperture, volume_A, volume_B, delta_volume, reachable_A, reachable_B. Distances are in Angstrom, volumes in Angstrom cubed, and reachable values are integer counts. Round each non-null distance or volume to three decimal places. Deltas are B minus A. A measurement or delta requiring unavailable geometry must be JSON null. Identical sequences do not determine conformation.
The aperture is the Euclidean distance between the two fixed patch C-alpha centroids. For the volume/reachability calculation, use all supplied target-chain polymer heavy atoms, remove all nonpolymer atoms as obstacles, and treat the reference ligand query locations only as fixed query points. Radii are C=1.70,N=1.55,O=1.52,S=1.80 A. Fit the target C-alpha onto the site-reference state using the supplied local anchor sequence positions, row-vector convention x@rotation+translation. Never move the reference query locations separately. The fixed ROI is a 6 A sphere about their centroid. Primary grid spacing=0.5 A, probe=1.4 A. Bound all protein/query coordinates and center +/-6 by margin max(7,max_atom_radius+probe+2*sqrt(3)*spacing), floor/ceil bounds relative to center. A voxel is free when every atom-center distance >=atom_radius+probe+sqrt(3)*spacing/2. Use six-neighbor flood from the exterior. volume is exterior-connected voxel centers in the fixed sphere times spacing^3. Query locations use nearest grid point, with ties to even; reachable is their exterior-connected integer count. All supplied integer coordinates are in0.001A. Each atom table row is element x y z; CA_rows maps sequence positions to1-based atom rows. No atoms in the target chains are cropped or reconstructed. Other assembly/probe/grid checks belong to the external sensitivity audit, not these requested primary values.
'''


def compact(x):return json.dumps(x,separators=(',',':'),allow_nan=False)


def encoded_chain(state):
    xyz=np.array([p for p,e in state['inv']['atoms']]);elements=[e for p,e in state['inv']['atoms']]
    scaled=np.rint(xyz*1000).astype(int)
    assert np.max(np.abs(scaled/1000-xyz))<1e-9
    raw=[(list(a.pos),a.element.name) for chain in state['st'][0] for r in chain
         if chain.name in state['author_chain'] and r.subchain==state['label'] and r.entity_type==gemmi.EntityType.Polymer
         for a in r if a.element.name not in ('H','D')]
    assert len(raw)==len(xyz),'Coordinate condition requires every deposited target heavy atom'
    assert sorted((e,*v) for v,e in raw)==sorted((e,*v) for v,e in state['inv']['atoms'])
    ca={}
    for i,m in enumerate(state['inv']['metadata'],1):
        if m['atom_name']=='CA' and m['sequence_position'] in state['inv']['ca']:
            assert m['sequence_position'] not in ca;ca[m['sequence_position']]=i
    return dict(scaled=scaled,elements=elements,CA_rows=ca,sequence=seq1(''.join(state['seq']))),dict(
        raw_target_heavy_atoms=len(raw),serialized_heavy_atoms=len(xyz),cropped_atoms=0,reconstructed_atoms=0,
        coordinate_quantization_max_error_A=float(np.max(np.abs(scaled/1000-xyz))),
        raw_path=state['file'].relative_to(ROOT).as_posix(),raw_sha256=sha256(state['file']))


def build_case(case,index):
    spec=case['candidate'];row=case['geometry'];assert case['admitted'] and case['independent_aperture']['passed']
    states={}
    for side,p,ch in [('R',spec['holo'],spec['holo_chain']),('T',spec['apo'],spec['apo_chain'])]:
        states[side]=original.state(p,ch);states[side]['author_chain']={ch}
    enc={};audit={}
    for side,state in states.items():enc[side],audit[side]=encoded_chain(state)
    assert enc['R']['sequence']==enc['T']['sequence']
    ligand=[r for chain in states['R']['st'][0] for r in chain if site_match(chain,r,spec['ligand_instance'])]
    assert len(ligand)==1
    points=np.array([list(a.pos) for a in ligand[0] if a.element.name not in ('H','D')])
    assert len(points)==row['ligand_atom_count']
    primary,=[m for m in case['measurements'] if m['alignment']=='local_anchor' and m['R_env']==m['T_env']=='chain' and m['spacing']==.5 and m['probe']==1.4]
    truth={s:dict(aperture=row['aperture'][s],volume=primary[s]['connected_A3'],reachable=len(primary[s]['endpoints'])) for s in ['R','T']}
    qid='roi_'+digest(spec['site_sampling_sha256'])[:20]
    order=('R','T') if int(digest(qid)[-1],16)%2 else ('T','R')
    requests=[];targets=[]
    for condition in CONDITIONS:
        perm=order[::-1] if condition=='swapped_facts' else order
        mapping=dict(zip(['A','B'],perm));reverse={v:k for k,v in mapping.items()}
        expected={}
        for label,side in mapping.items():
            absent=condition=='sequence' or (condition=='missing_B_facts' and label=='B')
            for metric,value in truth[side].items():expected[metric+'_'+label]=None if absent else value
        for metric in ['aperture','volume']:
            a,b=expected[metric+'_A'],expected[metric+'_B']
            expected['delta_'+metric]=None if a is None or b is None else b-a
        info=dict(patches=row['aperture_patches'],site_reference=reverse['R'],local_anchor_CA_positions=row['fits']['local_anchor']['positions'])
        if condition=='sequence':body='Only full amino acid sequences are available.\nA='+enc['R']['sequence']+'\nB='+enc['T']['sequence']+'\n'+compact(info)
        elif condition in ['facts','swapped_facts','missing_B_facts']:
            values={label:truth[side] for label,side in mapping.items() if not(condition=='missing_B_facts' and label=='B')}
            body='Derived primary measurements, not coordinate input.\n'+compact(info)+'\nPrimary='+compact(values)
            if condition=='missing_B_facts':body+='\nState B geometry and both deltas are unavailable.'
        else:
            Q=np.array([[0,1,0],[-1,0,0],[0,0,1]]) if condition=='se3_full_atoms' else np.eye(3,dtype=int)
            shift=np.array([12000,-9000,7000]) if condition=='se3_full_atoms' else np.zeros(3,dtype=int)
            points_scaled=np.rint(points*1000).astype(int)@Q+shift
            assert np.max(np.abs(np.rint(points*1000)/1000-points))<1e-9
            body='Complete deposited target-chain polymer heavy atoms in each state.\n'+compact(info)
            body+='\nQuery_locations_milliangstrom='+compact(points_scaled.tolist())
            for label,side in mapping.items():
                e=enc[side];coords=e['scaled']@Q+shift
                # This is an integer rigid transform, with no interpolation or atom completion.
                assert np.array_equal((coords-shift)@Q.T,e['scaled'])
                lines=[' '.join([element,*map(str,v)]) for element,v in zip(e['elements'],coords)]
                body+='\nSTATE '+label+'\nSequence='+e['sequence']+'\nCA_rows='+compact(e['CA_rows'])+'\nAtoms:\n'+'\n'.join(lines)
        prompt=RULES+body
        meta=dict(request_id=digest(qid+'|'+condition)[:24],question_id=qid,pair_id=qid,group=spec['conservative_family'],
            task='fixed_roi_continuous',condition=condition,shard=index)
        requests.append(dict(**meta,prompt=prompt,prompt_sha256=digest(prompt)))
        targets.append(dict(**meta,expected=expected,mapping=mapping,source_site=spec['site_sampling_sha256']))
    return requests,targets,dict(question_id=qid,family=spec['conservative_family'],states=audit,
        source_site=spec['site_sampling_sha256'],source_parent_cohort=spec['parent_cohort'],
        strict_opening_classification=row['classification'],source_crypticity=spec.get('source_crypticity'),primary_metrics=truth)


def main():
    parent=ROOT/'experiments/fixed_roi_blind_20261119/qualified_cases.json';cases=load(parent);assert len(cases)==6
    req=[];tar=[];aud=[]
    for i,case in enumerate(cases):
        r,t,a=build_case(case,i);req.extend(r);tar.extend(t);aud.append(a)
    tokenizer=ROOT/'resources/qwen35_27b_20261027/tokenizer.json'
    assert sha256(tokenizer)==load(BASE)['files']['tokenizer.json']['sha256']
    tok=Tokenizer.from_file(str(tokenizer));lengths={r['request_id']:len(tok.encode(r['prompt'],add_special_tokens=False).ids) for r in req}
    config_path=ROOT/'resources/fixed_roi_blind_qa_20261119/config.json'
    assert sha256(config_path)==load(BASE)['files']['config.json']['sha256']
    assert load(config_path)['text_config']['max_position_embeddings']==262144
    assert max(lengths.values())+64<=131072
    runner=ROOT/'cluster/fixed_roi_blind_cpu_20261119.py';oldrunner=ROOT/'cluster/pocket_qa_chunked_v2_20261114.py'
    freeze(EXP/'protocol.json',dict(
        date='2026-11-19',model='Qwen3.5-9B',base_revision=load(ROOT/'experiments/pocket_qa_20261114/protocol.json')['base_revision'],
        source_qualified_cases_sha256=sha256(parent),original_MD_sha256=sha256(ROOT/'同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md'),
        selection='All six chemical-state/whole-atom/family-qualified biological reference sites from the frozen continuous cohort; one pair and one site per conservative family. Source and stable-aperture selection are adaptive and disclosed. No prior LLM QA, training or development protein in any selected family; family isolation includes all long partners and official ECOD. This is a model-blind extension, not label-blind sampling.',
        task='Continuous primary chain-only fixed-ROI numeric geometry. All original chain/assembly/probe/grid/MC sensitivity results remain available in the separate raw audit. None of these pairs is a strict more-open positive. No functional opening or assembly-wide metric is asked.',
        fields=FIELDS,conditions=CONDITIONS,questions=6,families=6,requests=36,shards=6,
        max_input_tokens=131072,max_new_tokens=256,
        context='Newly frozen task uses a131072token input ceiling because full deposited-chain prompts exceed the old49152limit. Exact pinned checkpoint configSHA confirms native max_position_embeddings262144; no RoPE/config/weight change. All six families and all conditions share this ceiling, actual input tokens and costs reported. Do not pool with old shorter-context question scores.',
        checkpoint_config_sha256=sha256(config_path),
        input='Every deposited target-chain polymer heavy atom, exact0.001A integer coordinates, complete sequences and fixed query points/patches/anchors. No crop, sequence trimming, reconstruction or silent input truncation. Derived facts, sequence and missing evidence are distinct conditions. PDB names and apo/holo identities are absent from prompts.',
        controls='Same-question sequence; fact-state swap; integer90degree SE3 with query points; missingB. Six new geometry questions, not36independent samples. Previously completed native multimodal and old strict opening panels are separate.',
        scoring='One strict JSON object with exactly the eight named keys. Boolean/nonfinite values rejected. Absolute aperture tolerance0.1A; delta_aperture tolerance0.02A. Per-state volume tolerance=max(1A3,2percent reference); delta_volume tolerance=max(1A3,2percent maximum of the two true primary volumes). Endpoint counts exact integers. Missing/sequence quantities require null. Report every component and complete correctness, fixed denominator6 per condition, family macro descriptive only. No answer extraction/repair or output-selected retry.',
        execution='CPUFP32,32threads,96GB,SDPA,greedy,batch1; six one-family shards, at most2concurrent,6hourwall. Verified built-in1024token prefill chunks retain all tokens; independent unscored full-versus-chunked cache checks before scored generation.',
        private_targets_in_packet=False,training_updates=0,parent_runner_sha256=sha256(oldrunner),
        implementation_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in [runner,ROOT/'evaluation/fixed_roi_packet_20261119.py']}))
    write_jsonl(EXP/'requests.jsonl',req);write_jsonl(EXP/'targets_private.jsonl',tar)
    dump(EXP/'input_audit.json',dict(passed=True,cases=aud,prompt_tokens=lengths,max_prompt_tokens_without_chat=max(lengths.values()),tokenizer_sha256=sha256(tokenizer)))
    packet=OUT/'packet';packet.mkdir(parents=True,exist_ok=True)
    for src,name in [(runner,'runner.py'),(oldrunner,'parent_runner.py'),(BASE,'base.lock.json'),(EXP/'requests.jsonl','requests.jsonl'),(EXP/'protocol.json','protocol.json')]:
        p=packet/name
        if p.exists():assert p.read_bytes()==src.read_bytes()
        else:p.write_bytes(src.read_bytes())
    freeze(packet/'amendment.json',dict(purpose='Reuse the verified chunked CPU execution path for a separate newly frozen numeric task; no retry or change to old questions.',
        runner_sha256=sha256(runner),parent_runner_sha256=sha256(oldrunner),prefill_chunk_size=1024,all_tokens_preserved=True))
    freeze(packet/'packet.lock.json',dict(base_revision=load(EXP/'protocol.json')['base_revision'],runner_sha256=sha256(runner),
        requests_sha256=sha256(packet/'requests.jsonl'),protocol_sha256=sha256(packet/'protocol.json'),
        files={p.relative_to(packet).as_posix():sha256(p) for p in packet.rglob('*') if p.is_file() and p.name!='packet.lock.json'},private_gold_included=False))
    archive=ROOT/'deliverables/fixed_roi_blind_qa_20261119.zip'
    if not archive.exists():
        with ZipFile(archive,'w',ZIP_DEFLATED) as z:
            for p in sorted(packet.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(packet).as_posix())
    with ZipFile(archive) as z:
        assert z.testzip() is None
        assert {n:z.read(n) for n in z.namelist()}=={p.relative_to(packet).as_posix():p.read_bytes() for p in packet.rglob('*') if p.is_file()}
    result=dict(requests=len(req),families=6,max_prompt_tokens_without_chat=max(lengths.values()),bytes=archive.stat().st_size,sha256=sha256(archive),private_gold_included=False)
    dump(OUT/'packet_receipt.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
