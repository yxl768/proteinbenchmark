"""Freeze a copy-invariant four-chain evaluation from the published apo/holo pair."""
from collections import Counter,defaultdict
import hashlib
import importlib.util
import itertools
import json
from math import dist
from zipfile import ZIP_DEFLATED,ZipFile

from Bio.PDB import PDBParser
import gemmi
from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation.native_family_packet_20261115 import freeze
from evaluation.native_glycine_provenance_20261122 import NAME,EXP,OUT
from evaluation.native_idh_seqres_20261122 import with_seqres
from evaluation.native_partial_geometry_20261121 import atom_witnesses,geometry
from evaluation.native_qa_applicability_20261113 import write_assembly
from evaluation.package_native_contact_readout_20261120 import LABELS,digest
from evaluation.score_remaining_qa_20261113 import score_row


MANIFEST=ROOT/'experiments/evolllama_native_20261115/model_manifest.json'
SOURCE=ROOT/'review/native_metabolic_common_20261122'
FREE=('paired','swapped','sequence','facts','renumber','anonymous')
CHOICE=('native_AB','swapped','sequence','text_facts')
CHANGE={(False,True):'gained',(True,False):'lost',(True,True):'retained',(False,False):'absent'}


def stable_bytes(path,payload):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():assert path.read_bytes()==payload,path
    else:path.write_bytes(payload)


def prepare_inputs(qs,proof):
    index={r['pdb']:r for r in read_jsonl(SOURCE/'observed_atoms.jsonl')}
    states={}
    for side,pdb in zip('AB',proof['primary']):
        path=ROOT/index[pdb]['path'];assert sha256(path)==index[pdb]['sha256']
        state=geometry.state(path);states[side]=state
        assert atom_witnesses(path,state)==index[pdb]['atom_table_check']
        assert len(state['chains'])==4 and [q['sequence'] for q in state['chains']]==[qs[0]['sequences'][role] for role in 'XXYY']
    masks={};coverage={}
    for role in 'XY':
        seq=qs[0]['sequences'][role]
        copies=[c for s in states.values() for c in s['chains'] if c['sequence']==seq]
        common=set.intersection(*(set(c['backbone']) for c in copies))
        assert len(copies)==4 and all(q['positions']['XY'.index(role)] in common for q in qs)
        coverage[role]=dict(length=len(seq),all_copies_in_both=len(common),observed_by_copy=[len(c['backbone']) for c in copies],
            masked_positions=[i for i in range(1,len(seq)+1) if i not in common])
        masks[role]=[i in common for i in range(1,len(seq)+1)]
        for c in copies:c['backbone']={j:c['backbone'][j] for j in sorted(common)}
    mask=sum((masks[r] for r in 'XXYY'),[])
    previous=ROOT/'cluster/native_seqres_input_20261122.py';old=previous.read_text()
    assert old.count('len(starts)==2')==1
    parser=EXP/'input_parser.py'
    stable_bytes(parser,old.replace('len(starts)==2','len(starts) in (2,4)').encode())
    spec=importlib.util.spec_from_file_location('verified_parser',parser);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    from cluster.native_seqres_input_20261122 import parse_seqres_pdb
    control=ROOT/'review/native_idh_seqres_20261122/parser_control.pdb'
    assert mod.parse_seqres_pdb(control)==parse_seqres_pdb(control)
    files={};maps={};models={}
    for side,st in states.items():
        base=OUT/'bases'/(side+'.pdb');write_assembly(st,base)
        for variant in ('normal','renumber','anonymous'):
            s=gemmi.read_structure(str(base));mp={};offset=0
            for i,c in enumerate(st['chains']):
                ch=s[0][i];n=len(c['sequence'])
                alias=('Z'+str(i+1) if variant=='anonymous' else ('X' if i<2 else 'Y')+str(i%2+1))
                if variant=='anonymous':ch.name=chr(75+i)
                inc=100 if variant=='renumber' else 0
                if inc:
                    for res in ch:res.seqid=gemmi.SeqId(res.seqid.num+inc,' ')
                mp[alias]=dict(pdb_chain=ch.name,residues=n,pdb_residue_numbers=[1+inc,n+inc],embedding_rows_1_based=[offset+1,offset+n]);offset+=n
            raw=with_seqres(s.make_pdb_string(),mp,st).encode()
            rel='inputs/'+hashlib.sha256(raw).hexdigest()[:24]+'.pdb';path=EXP/rel;stable_bytes(path,raw)
            files[side,variant]=dict(path=rel,sha256=sha256(path));maps[side,variant]=mp
            models[side,variant]=PDBParser(QUIET=True).get_structure('four',str(path))[0]
            rec,=mod.parse_seqres_pdb(path);seq=''.join(c['sequence'] for c in st['chains'])
            assert rec['seq']==seq and len(seq)==1824 and list(mp.values())[-1]['embedding_rows_1_based'][-1]==1824
    freeze(OUT/'coordinate_support.json',dict(full_positions=len(mask),observed=sum(mask),missing=len(mask)-sum(mask),copies=4,roles=coverage,
        ordered_raw_coordinates=[s['sha256'] for s in states.values()],full_observed_two_chain_parser_regression=sha256(control),
        previous_parser=sha256(previous),four_chain_parser=sha256(parser),same_two_chain_result=True))
    return mask,files,maps,models,seq


def geometry_target(q,mp,model,shift):
    groups=[[],[]];xyz={};names=list(mp)
    for i,alias in enumerate(names):
        role=i//2;pos=q['positions'][role]+shift;tag=f'{alias}:{pos}:CA'
        groups[role].append(tag)
        xyz[tag]=[float(x) for x in model[mp[alias]['pdb_chain']][pos]['CA'].get_coord()]
    d,w=min((dist(xyz[x],xyz[y]),[x,y]) for x,y in itertools.product(*groups))
    return dict(answer='contact' if d<8 else 'no_contact',distance=d,witness=w),dict(coordinates=xyz,query_groups=groups)


def main():
    proof=load(OUT/'provenance.json')
    assert proof['family_clear'] and proof['independent_datasets_from_crystal_forms'] and proof['chemical_constructs_and_stoichiometry_equal']
    source=SOURCE/'observed_contact_questions.jsonl'
    qs=sorted((r for r in read_jsonl(source) if r['pair_id'].endswith('/1WYT_1WYU')),key=lambda q:q['question_id'])
    assert Counter(q['change'] for q in qs)==dict(gained=3,retained=3,absent=3)
    mask,files,maps,models,seq=prepare_inputs(qs,proof)
    tok=Tokenizer.from_file(str(ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json'))
    rows=[];gold=[];checked=[]
    for j,q in enumerate(qs):
        for mode,conditions in [('json',FREE),('choice',CHOICE)]:
            for cond in conditions:
                variant=cond if cond in ('renumber','anonymous') else 'normal'
                order='BA' if cond=='swapped' else 'AB'
                states={};visible={};mp=maps['A',variant];assert mp==maps['B',variant]
                idx=100 if cond=='renumber' else 0
                for out,side in zip('AB',order):
                    states[out],visible[out]=geometry_target(q,mp,models[side,variant],idx)
                    err=abs(states[out]['distance']-q['distances'][side]);assert err<.002
                    checked.append(dict(question_id=q['question_id'],side=side,variant=variant,source_distance=q['distances'][side],
                        exported_distance=states[out]['distance'],error=err))
                transition=CHANGE[tuple(states[k]['distance']<8 for k in 'AB')]
                assert order=='BA' or transition==q['change']
                paired=cond in ('native_AB','paired','renumber','anonymous','swapped')
                facts=cond in ('facts','text_facts')
                ab=[files[s,variant] for s in order] if paired else []
                # Compact map preserves all four copies and full ESM/LLM context.
                mapspec=' '.join(f"{a}=chain {m['pdb_chain']} rows {m['embedding_rows_1_based'][0]}-{m['embedding_rows_1_based'][1]}" for a,m in mp.items())
                names=list(mp);p1,p2=q['positions']
                base=(f'Blocks in state A,B order. {mapspec}. Positions use deposited sequence numbering plus {idx}. '
                      f'Minimum CA distance in angstrom over every {names[0]}/{names[1]} residue {p1+idx} to {names[2]}/{names[3]} residue {p2+idx}. Contact if <8.')
                if cond=='sequence':base+=' Only identical sequences supplied. Return insufficient_evidence for labels and null for missing measures.'
                if facts:
                    base='Measured minimum C-alpha distances in angstrom. Contact if <8. '+ ' '.join(
                        f"{s} {states[s]['distance']:.3f} at "+','.join(states[s]['witness'])+'.' for s in 'AB')
                kind='insufficient_evidence' if cond=='sequence' else transition
                for perm in ((0,1) if mode=='choice' else (-1,)):
                    opts={}
                    if mode=='choice':
                        rot=(int(digest(q['question_id'])[:8],16)+2*perm)%5
                        opts=dict(zip('ABCDE',LABELS[rot:]+LABELS[:rot]))
                        prompt=base+' How does contact change A to B? '+' '.join(k+'='+v+'.' for k,v in opts.items())+' Reply with one uppercase letter.'
                        limit=1
                    else:
                        prompt=base+' Output JSON only with answer_A,answer_B (contact/no_contact), distance_A,distance_B, witness_A,witness_B (two "copy:number:CA" strings), change (gained/lost/retained/absent).'
                        limit=160
                    rid=digest('|'.join(map(str,[NAME,q['question_id'],mode,cond,perm])))[:24]
                    seqs=[] if facts else [seq,seq]
                    estimated=len(tok.encode(prompt,add_special_tokens=False).ids)+sum(map(len,seqs))+95+limit
                    assert estimated<=4096,(cond,estimated)
                    row=dict(request_id=rid,question_id=q['question_id'],pair_id=q['pair_id'],group=q['group'],task='heterointerface',mode=mode,
                        condition=cond,permutation=perm,options=opts,shard=j%3,prompt=prompt,prompt_sha256=digest(prompt),pdb_files=ab,sequences=seqs,
                        sequence_sha256=[digest(t) for t in seqs],chain_count=4,max_new_tokens=limit)
                    truth=dict(request_id=rid,task='heterointerface',condition=cond,side=None,states=states,visible=visible,
                        insufficient=cond=='sequence',change=transition,expected=kind)
                    if mode=='json':
                        obj={'change':kind}
                        for s in 'AB':
                            for k,v in states[s].items():obj[k+'_'+s]=('insufficient_evidence' if k=='answer' else None) if cond=='sequence' else v
                        assert score_row(row,truth,dict(raw_response=json.dumps(obj),output_tokens=1))['complete_answer_correct']
                    rows.append(row);gold.append(truth)
    assert len(rows)==len({r['request_id'] for r in rows})==126
    freeze(EXP/'requests.jsonl',rows,True);freeze(EXP/'targets_private.jsonl',gold,True);freeze(OUT/'geometry_validation.json',checked)
    official=load(ROOT/'experiments/native_idh_seqres_20261122/protocol.json')['official_source_sha256']
    protocol=dict(builder=sha256(__file__),provenance=sha256(OUT/'provenance.json'),coordinate_support=sha256(OUT/'coordinate_support.json'),
        sources=sha256(source),scorer=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),official_source=official,model=sha256(MANIFEST),
        questions=9,json=54,choice=72,free_conditions=list(FREE),choice_conditions=list(CHOICE),positions=len(mask),common=sum(mask),
        per_shard={str(k):sum(r['shard']==k for r in rows) for k in range(3)},geometry=sha256(OUT/'geometry_validation.json'),
        mask_bits_sha256=hashlib.sha256(bytes(mask)).hexdigest(),requests=sha256(EXP/'requests.jsonl'),gold=sha256(EXP/'targets_private.jsonl'),
        selection_used_model_answers=False,registration='Supplementary four-chain native inference. Both full assemblies use the same full sequences and a common across-all-copies mask. No substituted coordinates. Compare unrestricted JSON and free single-letter accuracy against separately reported conditional five-choice scores. Cohort chosen by independent primary publication following the unchanged shared-HKL screen.')
    freeze(EXP/'protocol.json',protocol)
    freeze(EXP/'units.json',[dict(unit=str(k),name='pb_gly22_'+str(k),runner='worker.py',python='native_evolllama_20261115/env/bin/python',cpus=24,memory='60G',wall='04:00:00') for k in range(3)])
    selected={p['path']:EXP/p['path'] for p in files.values()}
    selected.update({n:EXP/n for n in ('requests.jsonl','protocol.json','input_parser.py','units.json')})
    selected.update({'model_manifest.json':MANIFEST,'worker.py':ROOT/'cluster/native_glycine_assembly_worker_20261122.py',
        'dispatch.py':ROOT/'cluster/followup_dispatch_20261120.py','shared_loader.py':ROOT/'cluster/evolllama_native_cpu_v2_20261115.py'})
    freeze(EXP/'packet.lock.json',dict(files={n:sha256(p) for n,p in selected.items()},private_labels_absent=True))
    selected['packet.lock.json']=EXP/'packet.lock.json';archive=ROOT/'deliverables'/(NAME+'.zip')
    if not archive.exists():
        with ZipFile(archive,'x',ZIP_DEFLATED) as z:
            for n,p in sorted(selected.items()):z.write(p,n)
    with ZipFile(archive) as z:assert z.testzip() is None and set(z.namelist())==set(selected) and all(hashlib.sha256(z.read(n)).hexdigest()==sha256(p) for n,p in selected.items())
    receipt=dict(archive=archive.relative_to(ROOT).as_posix(),bytes=archive.stat().st_size,sha256=sha256(archive),questions=9,requests=len(rows),positions=len(mask),common=sum(mask))
    freeze(OUT/'packet_receipt.json',receipt);print('GLYCINE_PACKET',receipt)


if __name__=='__main__':main()
