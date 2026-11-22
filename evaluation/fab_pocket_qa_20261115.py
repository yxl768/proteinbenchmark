"""Freeze and audit the new Fab pocket QA; preserve the earlier pocket definitions."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from Bio.SeqUtils import seq1
from tokenizers import Tokenizer

from conformation_grounding.io import ROOT, load, dump, read_jsonl, write_jsonl, sha256
from conformation_grounding.week2_pocket import RADII, fit
from evaluation.pocket_atom_audit_20261113 import atoms
from evaluation.strict_pocket_audit_20261114 import chemical_sequence
from evaluation.pocket_qa_packet_20261114 import RULES, CONDITIONS, compact, digest
from evaluation.pocket_composite_20261110 import grid

EXP = ROOT / 'experiments/fab_pocket_qa_20261115'
OUT = ROOT / 'review/fab_pocket_qa_20261115'
SOURCE = ROOT / 'review/md_reaudit_20261114/apobind_expansion'
AUDIT = ROOT / 'review/md_reaudit_20261114/fab_pocket_audit/summary.json'
BASE = ROOT / 'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json'
PAIR = '4YHM_4YHL'


def immutable(path, value):
    if path.exists():
        assert load(path) == value, 'Frozen file differs: ' + str(path)
    else:
        dump(path, value)


def source():
    audit = load(AUDIT)
    assert audit['passed'] and audit['pair_id'] == PAIR and audit['exact_chemical_sequences_both_partners']
    assert audit['complete_local_atoms_all_partners'] and audit['all_threshold_neighbors_pass']
    row, = [r for r in read_jsonl(SOURCE / 'cases.jsonl') if r['classification'] != 'evidence_insufficient']
    measurements = [m for m in read_jsonl(SOURCE / 'measurements.jsonl') if m['candidate_id'] == row['candidate']['physical_sampling_sha256']]
    assert len(measurements) == 24
    states = {}
    for side in ('R', 'T'):
        p = ROOT / row['provenance'][side]['path']
        assert sha256(p) == row['provenance'][side]['sha256'] == audit['source_sha256'][side]
        aa = atoms(p)
        chains = {}
        for label, canonical in [('A', 'X'), ('B', 'Y')]:
            rr = [a for a in aa if a['label_asym_id'] == label and a['label_seq_id'].isdigit()]
            xyz = np.array([a['xyz'] for a in rr])
            integer = np.rint(xyz * 1000).astype(int)
            assert np.max(abs(integer / 1000 - xyz)) < 1e-9
            ca = {int(a['label_seq_id']): i + 1 for i, a in enumerate(rr) if a['label_atom_id'] == 'CA'}
            assert len(ca) == sum(a['label_atom_id'] == 'CA' for a in rr)
            chains[canonical] = dict(sequence=seq1(''.join(chemical_sequence(p, label))),
                ca_row=ca, elements=[a['type_symbol'] for a in rr], milli_xyz=integer.tolist(),
                provenance=[dict(position=int(a['label_seq_id']), atom=a['label_atom_id'], source_chain=label,
                    author_chain=a['auth_asym_id'], author_residue=a['auth_seq_id']) for a in rr])
        states[side] = chains
        if side == 'R':
            query = [a['xyz'] for a in aa if a['label_comp_id'] == '4CC' and not a['label_seq_id'].isdigit()]
    assert len(query) == 35
    assert {k: v['sequence'] for k, v in states['R'].items()} == {k: v['sequence'] for k, v in states['T'].items()}
    return row, measurements, states, np.rint(np.array(query) * 1000).astype(int)


def build():
    row, measurements, states, query = source()
    primary, = [m for m in measurements if m['alignment'] == 'local_anchor' and m['R_env'] == m['T_env'] == 'chain' and m['spacing'] == .5 and m['probe'] == 1.4]
    truth = {k: dict(aperture=row['aperture'][k], volume=primary[k]['connected_A3'], reachable=len(primary[k]['endpoints'])) for k in ('R', 'T')}
    order = ('R', 'T') if int(digest(PAIR)[-1], 16) % 2 else ('T', 'R')
    requests, targets = [], []
    for index, condition in enumerate(CONDITIONS):
        perm = order[::-1] if condition == 'swapped_facts' else order
        mapping = dict(zip(('A', 'B'), perm)); reverse = {v: k for k, v in mapping.items()}
        info = dict(patches=row['aperture_patches'], target_chain='X', partner_chain='Y',
            site_reference=reverse['R'], primary=dict(alignment='local_anchor', environment='chain', spacing=.5, probe=1.4))
        expected = {}
        for label, side in mapping.items():
            absent = condition == 'sequence' or (condition == 'missing_B_facts' and label == 'B')
            for metric, value in truth[side].items(): expected[metric + '_' + label] = None if absent else value
        expected['more_open'] = 'insufficient_evidence' if condition in ('sequence', 'missing_B_facts') else reverse['R']
        if condition == 'sequence':
            body = 'Only amino-acid sequences are available.\n' + compact({label: {c: v['sequence'] for c, v in states[side].items()} for label, side in mapping.items()})
        elif condition in ('facts', 'swapped_facts', 'missing_B_facts'):
            values = {label: truth[side] for label, side in mapping.items() if not (condition == 'missing_B_facts' and label == 'B')}
            table = []
            if condition != 'missing_B_facts':
                for m in measurements:
                    table.append([m['alignment'], m['spacing'], m['probe'], m[mapping['A'] + '_env'], m[mapping['B'] + '_env'],
                        *[v for side in mapping.values() for v in (m[side]['connected_A3'], len(m[side]['endpoints']), m[side]['mc_free_A3'])]])
            body = 'Derived geometric measurements, not coordinate input.\n' + compact(info) + '\nPrimary=' + compact(values)
            body += '\nSensitivity columns: alignment,spacing,probe,A_env,B_env,A_volume,A_reachable,A_mc_free,B_volume,B_reachable,B_mc_free\n' + compact(table)
            if condition == 'missing_B_facts': body += '\nState B geometry and pairwise sensitivities are unavailable.'
        else:
            q = np.array([[0,1,0],[-1,0,0],[0,0,1]]) if condition == 'se3_full_atoms' else np.eye(3, dtype=int)
            shift = np.array([12000,-9000,7000]) if condition == 'se3_full_atoms' else np.zeros(3, dtype=int)
            body = ('Full deposited polymer-heavy-atom input. Every deposited heavy atom of both chains is included. '
                'The two chains are in one shared coordinate frame. Environment chain uses X alone; assembly_1 uses X and Y together, once each, with identity operators. '
                'All alignment positions and aperture patches refer to chain X. Apply its fitted rigid transform jointly to BOTH chains; never fit Y separately. '
                'Coordinate integers are in 0.001 A. Each atom row is element x y z; CA_rows are 1-indexed within that chain. '
                'Remote unobserved atoms are not imputed; local atom completeness was verified. No atom truncation.\n' + compact(info))
            body += '\nQuery_locations_milliangstrom=' + compact((query @ q + shift).tolist())
            body += '\nAlignment_CA_positions=' + compact({k: v['positions'] for k, v in row['fits'].items()})
            for label, side in mapping.items():
                body += '\nSTATE ' + label
                for chain, data in states[side].items():
                    body += '\nCHAIN ' + chain + '\nSequence=' + data['sequence'] + '\nCA_rows=' + compact(data['ca_row']) + '\nAtoms:\n'
                    xyz = np.array(data['milli_xyz']) @ q + shift
                    body += '\n'.join(' '.join([e, *map(str, x)]) for e, x in zip(data['elements'], xyz))
        prompt = RULES + body
        qid = 'pocket_' + digest(PAIR)[:16]
        # Different long prompts have separate allocations; all six remain one biological pair.
        shard = 0 if condition in ('full_atoms', 'facts', 'swapped_facts') else 1
        meta = dict(request_id=digest(qid + '|' + condition)[:24], question_id=qid, pair_id=PAIR,
            group='CATH:2.60.40.10', task='strict_pocket', condition=condition, shard=shard)
        requests.append(dict(**meta, prompt=prompt, prompt_sha256=digest(prompt)))
        targets.append(dict(**meta, expected=expected, mapping=mapping))
    tokpath = ROOT / 'resources/qwen35_27b_20261027/tokenizer.json'
    assert sha256(tokpath) == load(BASE)['files']['tokenizer.json']['sha256']
    tok = Tokenizer.from_file(str(tokpath))
    lengths = {r['condition']: len(tok.encode(r['prompt'], add_special_tokens=False).ids) for r in requests}
    assert max(lengths.values()) + 64 <= 196608, lengths
    protocol = dict(date='2026-11-15', model='Qwen3.5-9B', base_revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',
        selection='The sole newly passing APObind expansion pair after independent Fab/partner/family audit; one pair and one conservative immunoglobulin group. Not a new blind holdout.',
        parent_protocol_sha256=sha256(ROOT/'experiments/pocket_qa_20261114/protocol.json'),
        parent_rules_sha256=digest(RULES), conditions=CONDITIONS, questions=1, families=1, requests=6,
        max_input_tokens=196608, max_new_tokens=256, input_token_lengths_without_chat_template=lengths,
        representation='Every deposited heavy atom in both heteromer partners, lossless 0.001 A integers. Shared frame; anonymous chain X/Y; identity H1L1 assembly. Full chemical sequences equal in both states. Unobserved remote atoms remain unobserved.',
        change_from_parent='Heteromer X/Y atom tables replace homomer-copy compression. Input ceiling increased from49152 to196608 solely to retain the complete deposited complex; same greedy256-token output budget and frozen geometric thresholds/scorer. No new adapter or training.',
        source_sha256=row['provenance'], fab_audit_sha256=sha256(AUDIT),
        source_measurements_sha256=sha256(SOURCE/'measurements.jsonl'),
        script_sha256=sha256(__file__), source_pair=PAIR, input_scope='Explicit coordinate text, not native structural-encoder LLM.',
        scientific_limitations='One curated engineered Fab pair. Family independent of prior pocket groups; train/dev family disjointness not established. Relative geometry, not absolute biological open/closed state or binding affinity.',
        scorer_sha256=sha256(ROOT/'evaluation/score_pocket_qa_20261114.py'))
    immutable(EXP/'protocol.json', protocol)
    for name, data in [('requests.jsonl', requests), ('targets_private.jsonl', targets)]:
        path = EXP/name
        if path.exists(): assert read_jsonl(path) == data
        else: write_jsonl(path, data)
    dump(OUT/'atom_provenance_private.json', states)
    print('FROZEN_FAB_REQUESTS', len(requests), lengths, flush=True)


def decode(prompt):
    lines = prompt.splitlines()
    info = json.loads(next(s for s in lines if s.startswith('{"patches"')))
    query = np.array(json.loads(next(s.split('=',1)[1] for s in lines if s.startswith('Query_locations_milliangstrom='))))/1000
    anchors = json.loads(next(s.split('=',1)[1] for s in lines if s.startswith('Alignment_CA_positions=')))
    states = {}
    for block in prompt.split('\nSTATE ')[1:]:
        label = block.splitlines()[0]; chains = {}
        for part in block.split('\nCHAIN ')[1:]:
            rr = part.splitlines(); chain = rr[0]
            ca = json.loads(next(s.split('=',1)[1] for s in rr if s.startswith('CA_rows=')))
            data = rr[rr.index('Atoms:')+1:]
            xyz = np.array([list(map(int, s.split()[1:])) for s in data])/1000
            radius = np.array([RADII[s.split()[0]] for s in data])
            chains[chain] = dict(xyz=xyz, radius=radius, ca={int(k): xyz[v-1] for k, v in ca.items()},
                elements=[s.split()[0] for s in data])
        assert set(chains) == {'X','Y'}
        states[label] = dict(chains=chains, ca=chains['X']['ca'], env={
            'chain': (chains['X']['xyz'], chains['X']['radius']),
            'assembly_1': (np.vstack([chains[c]['xyz'] for c in ('X','Y')]), np.concatenate([chains[c]['radius'] for c in ('X','Y')]))})
    assert set(states) == {'A','B'}
    return info, query, anchors, states


def one_grid(args):
    key, xyz, radii, query, spacing, probe = args
    rng = np.random.default_rng(20261110); v = rng.uniform(-6,6,(70000,3)); mc = v[(v*v).sum(1)<=36][:32768]
    return key, grid(xyz, radii, query, spacing, probe, mc)


def audit():
    protocol = load(EXP/'protocol.json'); assert protocol['script_sha256'] == sha256(__file__)
    assert protocol['fab_audit_sha256'] == sha256(AUDIT)
    row, old, raw, original_query = source()
    targets = {r['request_id']: r for r in read_jsonl(EXP/'targets_private.jsonl')}
    records = []
    for request in read_jsonl(EXP/'requests.jsonl'):
        assert digest(request['prompt']) == request['prompt_sha256']
        assert not any(name in request['prompt'] for name in ('4YHM','4YHL','aDabi','holo','apo','CATH:'))
        if request['condition'] not in ('full_atoms','se3_full_atoms'): continue
        info, query, anchors, states = decode(request['prompt'])
        t = targets[request['request_id']]; truth = t['expected']; reference=info['site_reference']; moving='B' if reference=='A' else 'A'
        q = np.array([[0,1,0],[-1,0,0],[0,0,1]]) if request['condition']=='se3_full_atoms' else np.eye(3,dtype=int)
        shift = np.array([12000,-9000,7000]) if request['condition']=='se3_full_atoms' else np.zeros(3,dtype=int)
        assert np.max(abs(query-(original_query@q+shift)/1000))<1e-9
        for label, side in t['mapping'].items():
            for chain, got in states[label]['chains'].items():
                assert got['elements'] == raw[side][chain]['elements']
                assert np.max(abs(got['xyz']-(np.array(raw[side][chain]['milli_xyz'])@q+shift)/1000))<1e-9
        apertures = {s: math.dist(*[np.mean([state['ca'][p] for p in patch],axis=0) for patch in info['patches']]) for s,state in states.items()}
        assert all(abs(v-truth['aperture_'+s])<1e-7 for s,v in apertures.items())
        jobs=[]
        for alignment, positions in anchors.items():
            rot,tr,_=fit(np.array([states[reference]['ca'][p] for p in positions]),np.array([states[moving]['ca'][p] for p in positions]))
            for label,state in states.items():
                for env,(xyz,radii) in state['env'].items():
                    xx=xyz if label==reference else xyz@rot+tr
                    for spacing in (.5,.75):
                        for probe in (1.2,1.4,1.6): jobs.append(((label,alignment,env,spacing,probe),xx,radii,query,spacing,probe))
        values={}
        with ProcessPoolExecutor(max_workers=4) as pool:
            for i,(key,result) in enumerate(pool.map(one_grid,jobs),1):
                values[key]=result
                if i%8==0: print('FAB_INPUT_GRIDS',request['condition'],i,'/',len(jobs),flush=True)
        sign=1 if apertures['B']>apertures['A'] else -1
        for alignment in anchors:
            for env in ('chain','assembly_1'):
                for spacing in (.5,.75):
                    for probe in (1.2,1.4,1.6):
                        a,b=[values[s,alignment,env,spacing,probe] for s in ('A','B')]
                        delta=b['connected_A3']-a['connected_A3']
                        assert all(sign*x>0 for x in (delta,len(b['endpoints'])-len(a['endpoints']),b['mc_free_A3']-a['mc_free_A3']))
                        if spacing==.5 and probe==1.4:
                            assert abs(delta)>=50 and abs(delta)/max(a['connected_A3'],b['connected_A3'])>=.2
        for label in states:
            v=values[label,'local_anchor','chain',.5,1.4]
            assert abs(v['connected_A3']-truth['volume_'+label])<=max(1,.02*truth['volume_'+label])
            assert len(v['endpoints'])==truth['reachable_'+label]
        assert abs(apertures['A']-apertures['B'])>.5 and truth['more_open']==('B' if sign==1 else 'A')
        records.append(dict(request_id=request['request_id'],condition=request['condition'],passed=True,grid_calls=len(jobs),
            all_deposited_partner_atoms_exact=True,apertures=apertures,primary={s:values[s,'local_anchor','chain',.5,1.4] for s in states}))
        write_jsonl(OUT/'input_audit_records.jsonl',records)
        write_jsonl(OUT/(request['condition']+'_audit_measurements.jsonl'),[dict(state=k[0],alignment=k[1],environment=k[2],spacing=k[3],probe=k[4],**v) for k,v in values.items()])
    assert len(records)==2
    dump(OUT/'input_audit.json',dict(passed=True,requests_sha256=sha256(EXP/'requests.jsonl'),protocol_sha256=sha256(EXP/'protocol.json'),
        raw_prompts_audited=2,total_grid_calls=sum(r['grid_calls'] for r in records),source_fab_independent_audit_sha256=sha256(AUDIT),
        scope='Decoded every serialized atom, both chains and the rigid-transform control; recomputed all sensitivity conditions with unchanged rules.',script_sha256=sha256(__file__)))
    print('FAB_SERIALIZED_INPUT_AUDIT_PASSED',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['build','audit']);args=parser.parse_args()
    build() if args.mode=='build' else audit()
