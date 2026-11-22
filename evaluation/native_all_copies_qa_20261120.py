"""Original eleven native QA conditions for complete assemblies with repeated partners."""
import copy
from collections import Counter
from itertools import product
import json
from math import dist

import gemmi
import torch
from tokenizers import Tokenizer
from conformation_grounding.io import ROOT, sha256
from evaluation.evolllama_input_audit_20261115 import official_encoder
from evaluation.native_cdk2_packet_20261117 import COND, digest, templates
from evaluation.native_family_packet_20261115 import freeze
from evaluation.native_qa_applicability_20261113 import write_assembly
from evaluation.score_remaining_qa_20261113 import score_row


def assembly_blocks(case, exp, out):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261115)
    util, encoder = official_encoder()
    blocks, checks = {}, []
    for side, state in case['states'].items():
        assert sha256(ROOT/state['source_path']) == state['sha256']
        path = out/'bases'/(side+'.pdb')
        write_assembly(state, path)
        seq = ''.join(c['sequence'] for c in state['chains'])
        assert len(seq) == 804 and sorted(map(len, (c['sequence'] for c in state['chains']))) == [108,108,294,294]
        for variant in ('normal','anon','renumber','se3','same_rename'):
            structure = gemmi.read_structure(str(path))
            mapping, by_role, seen, offset = {}, {'X': [], 'Y': []}, Counter(), 0
            increment = 100 if variant == 'renumber' else 0
            for i, (chain, record) in enumerate(zip(structure[0], state['chains'],strict=True)):
                role, = [r for r,s in case['questions'][0]['sequences'].items() if s == record['sequence']]
                seen[role] += 1
                alias = 'Z'+str(i+1) if variant == 'anon' else role+str(seen[role])
                if variant in ('anon','same_rename'):
                    chain.name = chr(75+i)
                for residue in chain:
                    residue.seqid = gemmi.SeqId(residue.seqid.num+increment,' ')
                    if variant == 'se3':
                        for atom in residue:
                            x,y,z = atom.pos
                            atom.pos = gemmi.Position(-y+11,x-7,z+3)
                n = len(record['sequence'])
                mapping[alias] = dict(pdb_chain=chain.name,residues=n,pdb_residue_numbers=[1+increment,n+increment],
                                      embedding_rows_1_based=[offset+1,offset+n])
                by_role[role].append(alias)
                offset += n
            assert seen == {'X':2,'Y':2} and offset == len(seq)
            raw = structure.make_pdb_string().encode()
            f = 'inputs/'+digest(raw)[:24]+'.pdb'
            saved = exp/f
            saved.parent.mkdir(parents=True,exist_ok=True)
            if saved.exists(): assert saved.read_bytes() == raw
            else: saved.write_bytes(raw)
            blocks[side,variant] = (dict(path=f,sha256=digest(raw)),mapping,by_role,seq,gemmi.read_structure(str(saved))[0],increment)
            if variant == 'normal':
                protein, = util.parse_PDB(str(saved),ca_only=False)
                chains = sorted(k[10:] for k in protein if k.startswith('seq_chain_'))
                assert protein['seq'] == seq and len(chains) == 4
                t = util.tied_featurize([copy.deepcopy(protein)],torch.device('cpu'),{protein['name']:(chains,[])},None,None,None,None,None,ca_only=False)
                assert t[2].all() and t[0].shape == (1,804,4,3) and t[5].unique().tolist() == [1,2,3,4]
                with torch.inference_mode(): encoded = encoder([str(saved)])
                assert encoded['attention_mask'].all() and tuple(encoded['representation'].shape) == (1,804,128)
                checks.append(dict(state=side,source_sha256=state['sha256'],joint_pdb_sha256=digest(raw),
                    chain_lengths=[len(c['sequence']) for c in state['chains']],official_encoder_forward=True,masked_rows=0,truncated_rows=0))
    return blocks, checks


def measure(q, source, block):
    _, mapping, roles, _, model, increment = block
    coords, groups = {}, []
    for role, position in zip('XY',q['positions'],strict=True):
        num = position+increment
        group = []
        for alias in roles[role]:
            key = f'{alias}:{num}:CA'
            residue, = [r for r in model[mapping[alias]['pdb_chain']] if r.seqid.num == num]
            atom, = [a for a in residue if a.name == 'CA']
            coords[key] = list(atom.pos)
            group.append(key)
        groups.append(group)
    candidates = [(dist(coords[a],coords[b]),[a,b]) for a,b in product(*groups)]
    assert len(candidates)==4
    d,w = min(candidates)
    error = abs(d-q['distances'][source])
    assert error < .002
    return dict(distance=d,witness=w,answer='contact' if d<8 else 'no_contact'),dict(coordinates=coords,query_groups=groups),error


def prepare(case, exp, out):
    blocks, audits = assembly_blocks(case,exp,out)
    tokenizer = Tokenizer.from_file(str(ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json'))
    prefixes = templates()
    requests, targets, checks = [], [], []
    for q in case['questions']:
        for c in COND:
            single = c[-1] if c.startswith('single_') else None
            sources = 'BA' if c=='swapped' else 'AA' if c=='identical_A' else 'AB'
            files,seqs,maps,queries,states,visible,errors = [],[],[],{},{},{},[]
            for label,source in zip('AB',sources,strict=True):
                variant = {'anonymous':'anon','renumber':'renumber','se3':'se3'}.get(c,'normal')
                if c=='identical_A' and label=='B': variant='same_rename'
                block=blocks[source,variant]
                states[label],visible[label],error = measure(q,source,block)
                errors.append(error)
                if (single and label!=single) or (c=='missing' and label=='B'): continue
                display = 'S' if single else label
                queries[display] = visible[label]['query_groups']
                maps.append(dict(state=display,chain_map=block[1]))
                seqs.append(block[3])
                if c not in ('sequence','facts'): files.append(block[0])
            data=dict(structure_blocks_in_order=maps,query_groups=queries,structure_evidence_supplied=bool(files),distinct_chains_required=False)
            if c=='facts': data['measured_facts']={s:dict(distance=round(v['distance'],4),witness=v['witness']) for s,v in states.items()}
            if c=='missing': data['missing_states']=['B']
            prompt=prefixes[c]+'Data: '+json.dumps(data,separators=(',',':'))
            meta=dict(request_id=digest(exp.name+'|'+q['question_id']+'|'+c)[:24],question_id=q['question_id'],pair_id=q['pair_id'],
                      group=q['group'],task=q['task'],condition=c,shard=0)
            req=dict(**meta,prompt=prompt,prompt_sha256=digest(prompt),sequences=seqs,sequence_sha256=[digest(s) for s in seqs],
                     pdb_files=files,projection_fusion=bool(files),chain_count=4)
            labels=tuple(v['answer']=='contact' for v in states.values())
            change={(False,False):'absent',(True,True):'retained',(True,False):'lost',(False,True):'gained'}[labels]
            assert change==q['change']
            target=dict(**meta,side=single,states=states,visible=visible[single] if single else visible,insufficient=c in ('sequence','missing'),change=change)
            answer={}
            for side in ([single] if single else 'AB'):
                suffix='' if single else '_'+side
                unknown=c=='sequence' or (c=='missing' and side=='B')
                for key in ('answer','distance','witness'):
                    answer[key+suffix]=('insufficient_evidence' if key=='answer' else None) if unknown else states[side][key]
            if not single: answer['change']='insufficient_evidence' if target['insufficient'] else change
            raw=json.dumps(answer)
            n=len(tokenizer.encode(raw,add_special_tokens=False).ids)
            assert n+1<=256 and score_row(req,target,dict(raw_response=raw,output_tokens=n))['complete_answer_correct']
            assert not score_row(req,target,dict(raw_response='Explanation '+raw,output_tokens=n+1))['complete_answer_correct']
            bound=sum(map(len,seqs))+len(tokenizer.encode(prompt,add_special_tokens=False).ids)+128
            assert bound+256<=4096
            checks.append(dict(request_id=meta['request_id'],oracle_tokens=n,input_bound=bound,max_source_distance_error=max(errors)))
            requests.append(req); targets.append(target)
    assert len(requests)==len({r['request_id'] for r in requests})==66
    assert all(len({r['prompt_sha256'] for r in requests if r['condition']==c})==6 for c in COND)
    for q in case['questions']:
        assert len({r['prompt'] for r in requests if r['question_id']==q['question_id'] and r['condition'].startswith('single_')})==1
    freeze(exp/'requests.jsonl',requests,True)
    freeze(exp/'targets_private.jsonl',targets,True)
    freeze(out/'qa_preflight.json',dict(questions=6,conditions=11,rows=checks,official_encoder_audit=audits,passed=True))
