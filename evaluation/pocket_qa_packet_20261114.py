"""Freeze full-deposited-heavy-atom and derived-fact QA for three audited pocket pairs."""
import hashlib
import json
import math
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree
from tokenizers import Tokenizer
from conformation_grounding.io import ROOT, load, dump, sha256, read_jsonl, write_jsonl
from conformation_grounding.week2_pocket import fit, RADII
from evaluation.strict_pocket_audit_20261114 import positives
from evaluation.crossfamily_pockets_20261110 import state
from evaluation.pocket_composite_20261110 import obstructions

EXP=ROOT/'experiments/pocket_qa_20261114'
CONDITIONS=['full_atoms','facts','swapped_facts','se3_full_atoms','sequence','missing_B_facts']
BASE=ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json'


def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def compact(x):return json.dumps(x,separators=(',',':'),ensure_ascii=True,allow_nan=False)


RULES='''Compare the same fixed pocket in states A and B. This is relative geometric opening, not binding affinity or a universal absolute open/closed label. Return only one JSON object with exactly these keys: more_open (A, B, or insufficient_evidence), aperture_A, aperture_B (Angstrom), volume_A, volume_B (Angstrom cubed), reachable_A, reachable_B (integer counts). Report primary chain-only, local-anchor values for volume and reachable. Use null for a state's unavailable measurements. Never infer a conformation from sequence alone.
The aperture is the distance between mean C-alpha positions of the two fixed patches. All present local atoms have passed independent completeness checks. A strict more-open label requires: aperture difference >0.5 A; every primary volume comparison in all chain/assembly and local/global alignment combinations has a difference >=50 A^3 and >=20% of the larger volume; every volume, endpoint-count, and Monte Carlo free-volume difference at all six grid/probe combinations has the same strict sign as the aperture (no zero endpoint differences). Otherwise more_open=insufficient_evidence. Missing either state's geometry means insufficient_evidence.
Full-atom method: remove all nonpolymer atoms as obstacles. Keep every supplied deposited polymer heavy atom and every supplied assembly copy. Radii C=1.70,N=1.55,O=1.52,S=1.80 A. Reference ligand atoms specify fixed query locations, not obstacles. Fit moving target C-alpha to the site-reference state using the supplied local or global common positions, row-vector convention x@rotation+translation. Use the same fixed 6 A sphere about ligand centroid. For grid spacings 0.5 and 0.75 A and probe radii 1.2,1.4,1.6 A, bound all protein/query coordinates and center +/-6 by margin max(7,max_atom_radius+probe+2*sqrt(3)*spacing); floor/ceil bounds relative to center. A voxel is free when every atom-center distance >=atom_radius+probe+sqrt(3)*spacing/2. Six-neighbor flood from the exterior. Volume is count of exterior-connected voxel centers in the fixed sphere times spacing^3. Query locations use nearest grid point (ties to even). Primary spacing=0.5 A, probe=1.4 A. Compare chain with chain and every target-containing assembly pair. For the independent continuous free-volume trend, NumPy default_rng(20261110) draws (70000,3) uniform[-6,6], keeps inside the sphere and the first32768; multiply the fraction clearing every uninflated atom radius+probe by 4*pi*6^3/3. Global/local fits and all assemblies are sensitivity conditions, not separately counted questions.
'''


def compress_environment(s):
    """Losslessly represent repeated homomer copies by rigid operators, never drop them."""
    xyz=np.array([v for v,e in s['inv']['atoms']]);elements=[e for v,e in s['inv']['atoms']]
    quantized=np.rint(xyz*1000).astype(int)
    assert np.max(np.abs(quantized/1000-xyz))<1e-9
    env={};counts={};max_error=0.
    for name,(xx,rr) in obstructions(s).items():
        assert len(xx)%len(xyz)==0
        operators=[]
        for start in range(0,len(xx),len(xyz)):
            part=xx[start:start+len(xyz)]
            assert np.array_equal(rr[start:start+len(xyz)],np.array([RADII[e] for e in elements]))
            rot,tr,_=fit(part,xyz)
            rot=np.round(rot,12);tr=np.round(tr,12)
            err=float(np.max(np.abs(xyz@rot+tr-part)));assert err<1e-7
            max_error=max(max_error,err)
            operators.append(dict(rotation=rot.tolist(),translation=tr.tolist()))
        env[name]=operators;counts[name]=len(xx)
    ca_rows={}
    for i,m in enumerate(s['inv']['metadata']):
        if m['atom_name']=='CA' and m['sequence_position'] in s['inv']['ca']:
            assert m['sequence_position'] not in ca_rows
            ca_rows[m['sequence_position']]=i+1
    # Coordinate rows are 1-indexed; element and every deposited atom are retained.
    lines=[' '.join([e,*map(str,v)]) for e,v in zip(elements,quantized)]
    return dict(atom_rows=lines,ca_row=ca_rows,environments=env,sequence=seq1(''.join(s['seq']))),dict(
        deposited_target_heavy_atoms=len(xyz),environment_heavy_atom_counts=counts,
        coordinate_quantization_error_A=float(np.max(np.abs(quantized/1000-xyz))),
        assembly_reconstruction_max_error_A=max_error)


def build_case(case,index):
    spec,row=case['spec'],case['row'];pair=spec['holo']+'_'+spec['apo']
    audits={a['pair_id']:a for a in read_jsonl(ROOT/'review/remaining_tasks_20261114/strict_pockets/cases.jsonl')}
    aud=audits[pair];assert aud['all_original_checks_pass'] and aud['all_neighbor_thresholds_pass']
    physical={k:state(spec[p],spec[c]) for k,p,c in [('R','holo','holo_chain'),('T','apo','apo_chain')]}
    encoded={};atom_audits={}
    for k,s in physical.items():encoded[k],atom_audits[k]=compress_environment(s)
    assert encoded['R']['sequence']==encoded['T']['sequence']
    targets=[]
    tree=cKDTree(np.array([v for v,e in physical['R']['inv']['atoms']]))
    for chain in physical['R']['st'][0]:
        for res in chain:
            if res.name not in spec['ligand'].split(','):continue
            aa=[a for a in res if a.element.name not in ('H','D')]
            if aa and min(tree.query([list(a.pos) for a in aa])[0])<=4:targets.extend([list(a.pos) for a in aa])
    assert len(targets)==row['ligand_atom_count']
    primary=[m for m in case['measurements'] if m['alignment']=='local_anchor' and m['R_env']==m['T_env']=='chain' and m['spacing']==.5 and m['probe']==1.4]
    assert len(primary)==1;primary=primary[0]
    truth={k:dict(aperture=row['aperture'][k],volume=primary[k]['connected_A3'],reachable=len(primary[k]['endpoints'])) for k in ('R','T')}
    # Opaque names and a fixed hash permutation, not source apo/holo names.
    order=('R','T') if int(digest(pair)[-1],16)%2 else ('T','R')
    qid='pocket_'+digest(pair)[:16];requests=[];private=[]
    for condition in CONDITIONS:
        perm=order[::-1] if condition=='swapped_facts' else order
        mapping=dict(zip(('A','B'),perm));reverse={v:k for k,v in mapping.items()}
        expected={}
        for label,side in mapping.items():
            absent=condition=='sequence' or (condition=='missing_B_facts' and label=='B')
            for metric,v in truth[side].items():expected[metric+'_'+label]=None if absent else v
        expected['more_open']='insufficient_evidence' if condition in ('sequence','missing_B_facts') else reverse[row['classification'][0]]
        info=dict(patches=row['aperture_patches'],site_reference=reverse['R'],primary=dict(alignment='local_anchor',environment='chain',spacing=.5,probe=1.4))
        if condition=='sequence':
            body='Only amino-acid sequences are available. A='+encoded['R']['sequence']+'\nB='+encoded['T']['sequence']
        elif condition.endswith('facts') or condition=='facts':
            values={label:truth[side] for label,side in mapping.items() if not(condition=='missing_B_facts' and label=='B')}
            table=[]
            if condition!='missing_B_facts':
                for m in case['measurements']:
                    table.append([m['alignment'],m['spacing'],m['probe'],m[mapping['A']+'_env'],m[mapping['B']+'_env'],
                        *[value for label,side in mapping.items() for value in (m[side]['connected_A3'],len(m[side]['endpoints']),m[side]['mc_free_A3'])]])
            body='Derived geometric measurements, not coordinate input.\n'+compact(info)+'\nPrimary='+compact(values)
            body+='\nSensitivity columns: alignment,spacing,probe,A_env,B_env,A_volume,A_reachable,A_mc_free,B_volume,B_reachable,B_mc_free\n'+compact(table)
            if condition=='missing_B_facts':body+='\nState B geometry and pairwise sensitivities are unavailable.'
        else:
            # Integer orthogonal transform preserves deposited coordinate precision.
            Q=np.array([[0,1,0],[-1,0,0],[0,0,1]]) if condition=='se3_full_atoms' else np.eye(3,dtype=int)
            shift=np.array([12000,-9000,7000]) if condition=='se3_full_atoms' else np.zeros(3,dtype=int)
            target_scaled=np.rint(np.array(targets)*1000).astype(int)@Q+shift
            body='Full deposited polymer-heavy-atom input. All coordinate-table integers are in 0.001 A; operator translations are in A. Each atom row is: element x y z. Row numbering starts at1. No cutoff or atom truncation.\n'+compact(info)
            body+='\nQuery_locations_milliangstrom='+compact(target_scaled.tolist())
            body+='\nAlignment_CA_positions='+compact({k:v['positions'] for k,v in row['fits'].items()})
            for label,side in mapping.items():
                data=encoded[side];operators={}
                for name,ops in data['environments'].items():
                    operators[name]=[]
                    for op in ops:
                        rr=np.array(op['rotation']);tt=np.array(op['translation']);rot=Q.T@rr@Q
                        tr=tt@Q+shift/1000-(shift/1000)@rot
                        operators[name].append(dict(rotation=np.round(rot,12).tolist(),translation=np.round(tr,12).tolist()))
                coords=[]
                for line in data['atom_rows']:
                    e,*v=line.split();x=np.array(list(map(int,v)))@Q+shift
                    coords.append(' '.join([e,*map(str,x)]))
                body+='\nSTATE '+label+'\nSequence='+data['sequence']+'\nCA_rows='+compact(data['ca_row'])+'\nAssembly_operators='+compact(operators)+'\nAtoms:\n'+'\n'.join(coords)
        prompt=RULES+body
        meta=dict(request_id=digest(qid+'|'+condition)[:24],question_id=qid,pair_id=pair,group=aud['pfam_group'],task='strict_pocket',condition=condition,shard=index)
        requests.append(dict(**meta,prompt=prompt,prompt_sha256=digest(prompt)))
        private.append(dict(**meta,expected=expected,mapping=mapping,source_pair=pair))
    return requests,private,dict(pair_id=pair,group=aud['pfam_group'],atoms=atom_audits)


def main():
    assert load(ROOT/'review/remaining_tasks_20261114/strict_pockets/summary.json')['passed']
    req=[];tar=[];aud=[]
    for i,c in enumerate(positives()):
        r,t,a=build_case(c,i);req+=r;tar+=t;aud.append(a)
    tokpath=ROOT/'resources/qwen35_27b_20261027/tokenizer.json'
    assert sha256(tokpath)==load(BASE)['files']['tokenizer.json']['sha256']
    tok=Tokenizer.from_file(str(tokpath));lengths={r['request_id']:len(tok.encode(r['prompt'],add_special_tokens=False).ids) for r in req}
    assert max(lengths.values())+64<=49152
    protocol=dict(date='2026-11-14',model='Qwen3.5-9B',base_revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',
        selection='All three independently audited strict positives; two Pfam groups, two TAF1 pairs share one structure. Curation-selected diagnostic, not a newly blind population test.',
        conditions=CONDITIONS,questions=3,families=2,requests=len(req),max_input_tokens=49152,max_new_tokens=256,
        raw_input='Every deposited target polymer heavy atom, exact 0.001 A coordinates, all target-containing assembly copies encoded by verified rigid transforms. No per-state pocket picking, cropping, or silent truncation. Ligand query points are not obstacles.',
        input_controls='All atoms and derived facts separate; 90-degree rigid rotation and integer translation; swapped facts, sequence, missing B facts. Coordinate-text QA is not native multichain encoder-to-LLM QA.',
        scoring='Strict JSON with exactly seven keys. Label exact; apertures within0.1 A, primary connected volumes within max(1 A3,2% reference), endpoint integer counts exact. Missing evidence requires nulls and insufficient_evidence. Report components and complete answer separately. Two-family macro descriptive, no confidence interval. Missing/invalid outputs remain in denominator.',
        execution='CPU FP32, batch1, greedy, SDPA, three one-pair shards. Fixed condition order, no answer-dependent stopping. All evaluative targets remain local.',
        source_audit_sha256=sha256(ROOT/'review/remaining_tasks_20261114/strict_pockets/cases.jsonl'))
    pp=EXP/'protocol.json'
    if pp.exists():assert load(pp)==protocol
    else:dump(pp,protocol)
    write_jsonl(EXP/'requests.jsonl',req);write_jsonl(EXP/'targets_private.jsonl',tar)
    dump(EXP/'input_audit.json',dict(passed=True,cases=aud,prompt_tokens=lengths,max_prompt_tokens_without_chat=max(lengths.values()),tokenizer_sha256=sha256(tokpath)))
    runner=ROOT/'cluster/pocket_qa_cpu_20261114.py'
    if not runner.exists():print('BUILT_INPUTS',max(lengths.values()),len(req));return
    lock=dict(base_revision=protocol['base_revision'],requests_sha256=sha256(EXP/'requests.jsonl'),runner_sha256=sha256(runner),protocol_sha256=sha256(pp),evaluator_labels_in_packet=False)
    dump(EXP/'packet.lock.json',lock)
    archive=ROOT/'deliverables/pocket_qa_20261114.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for p,n in [(runner,'runner.py'),(EXP/'requests.jsonl','requests.jsonl'),(pp,'protocol.json'),(EXP/'packet.lock.json','packet.lock.json'),(BASE,'base.lock.json')]:z.write(p,n)
    print(dict(requests=len(req),max_tokens=max(lengths.values()),archive_sha256=sha256(archive),bytes=archive.stat().st_size))


if __name__=='__main__':main()
