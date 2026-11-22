"""Freeze missing native controls without replacing any historical responses."""
import copy
import hashlib
import json
import math
from itertools import product
from zipfile import ZipFile, ZIP_DEFLATED
import base64

import gemmi

from conformation_grounding.io import ROOT, load, dump, read_jsonl, write_jsonl, sha256

EXP = ROOT / 'experiments/native_extension_qa_20261117'
PARENTS = ['native_extension_qa_base_20261117']
CONDITIONS = ['paired', 'single_A', 'single_B', 'facts', 'swapped', 'se3', 'identical_A', 'missing']


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def freeze(path, value, lines=False):
    if path.exists():
        assert (read_jsonl(path) if lines else load(path)) == value, path
    elif lines:
        write_jsonl(path, value)
    else:
        dump(path, value)


def main():
    requests, targets, checks = [], [], []
    qi = 0
    parent_hashes = {}
    for parent in PARENTS:
        old = ROOT / 'experiments' / parent
        parent_hashes[parent] = {n:sha256(old/n) for n in ['requests.jsonl','targets_private.jsonl','protocol.json','packet.lock.json']}
        paired = [r for r in read_jsonl(old/'requests.jsonl') if r['condition']=='paired']
        truth = {r['request_id']:r for r in read_jsonl(old/'targets_private.jsonl')}
        for base in paired:
            bt = truth[base['request_id']]
            bd = json.loads(base['prompt'].split('Data: ',1)[1])
            conditions = CONDITIONS
            for condition in conditions:
                r = copy.deepcopy(base)
                t = copy.deepcopy(bt)
                data = copy.deepcopy(bd)
                sources = ['B','A'] if condition=='swapped' else ['A','A'] if condition=='identical_A' else ['A','B']
                shown = ['A','B']
                if condition.startswith('single_'):
                    sources = [condition[-1]]
                    shown = ['S']
                    t['side'] = condition[-1]
                if condition=='missing':
                    sources, shown = ['A'], ['A']
                    t['insufficient'] = True
                files, sequences, blocks, visible = [], [], [], {}
                for label, source in zip(shown,sources):
                    ix = 0 if source=='A' else 1
                    block = copy.deepcopy(bd['structure_blocks_in_order'][ix])
                    block['state'] = label
                    st = gemmi.read_structure(str(old/base['pdb_files'][ix]['path']))
                    if condition=='se3':
                        for chain in st[0]:
                            for residue in chain:
                                for atom in residue:
                                    x,y,z = atom.pos
                                    atom.pos = gemmi.Position(-y+11, x-7, z+3)
                    if condition=='identical_A' and label=='B':
                        for i,(alias,mapping) in enumerate(block['chain_map'].items()):
                            mapping['pdb_chain'] = chr(75+i)
                            st[0][i].name = chr(75+i)
                    raw = st.make_pdb_string().encode()
                    file = 'inputs/'+hashlib.sha256(raw).hexdigest()[:24]+'.pdb'
                    p = EXP/file
                    p.parent.mkdir(parents=True,exist_ok=True)
                    if p.exists():
                        assert p.read_bytes()==raw
                    else:
                        p.write_bytes(raw)
                    check_st = gemmi.read_structure(str(p))[0]
                    groups = copy.deepcopy(bd['query_groups'][source])
                    coordinates = {}
                    for alias,mapping in block['chain_map'].items():
                        chain = check_st[mapping['pdb_chain']]
                        assert len(chain)==mapping['residues']
                        for residue in chain:
                            for atom in residue:
                                if atom.name=='CA':
                                    key=alias+':'+str(residue.seqid.num)+':CA'
                                    if any(key in g for g in groups):coordinates[key]=list(atom.pos)
                    d,w = min((math.dist(coordinates[a],coordinates[b]),[a,b]) for a,b in product(*groups)
                              if base['task']!='homointerface' or a.split(':')[0]!=b.split(':')[0])
                    assert abs(d-bt['states'][source]['distance'])<.002
                    target_side = t['side'] if t['side'] else label
                    t['states'][target_side]=dict(distance=d,witness=w,answer='contact' if d<8 else 'no_contact')
                    v = dict(coordinates=coordinates,query_groups=groups)
                    if base['task']=='homointerface':v['distinct_chains_required']=True
                    visible[target_side]=v
                    blocks.append(block)
                    sequences.append(base['sequences'][ix])
                    if condition!='facts':files.append(dict(path=file,sha256=sha256(p)))
                t['visible'] = visible[t['side']] if t['side'] else visible
                if not t['side']:
                    labels=tuple(t['states'][s]['answer'] for s in ('A','B'))
                    t['change']={('contact','contact'):'retained',('no_contact','no_contact'):'absent',('contact','no_contact'):'lost',('no_contact','contact'):'gained'}[labels]
                data['structure_blocks_in_order'] = blocks
                data['query_groups'] = {label:copy.deepcopy(bd['query_groups'][source]) for label,source in zip(shown,sources)}
                data['structure_evidence_supplied'] = condition!='facts'
                if condition=='missing':data['missing_states']=['B']
                if condition=='facts':
                    data['measured_facts']={s:dict(distance=round(t['states'][s]['distance'],4),witness=t['states'][s]['witness']) for s in ('A','B')}
                prefix = base['prompt'].split('Data: ',1)[0]
                if condition.startswith('single_'):
                    prefix=('For the supplied single state, compute the minimum CA distance over the two query atom groups. '
                            + ('Only pairs on different chains are allowed. ' if base['task']=='homointerface' else '')
                            + 'A contact means distance strictly less than 8 angstrom. Return only one JSON object with exactly '
                              '{"answer":"contact|no_contact|insufficient_evidence","distance":number|null,"witness":[atom_id,atom_id]|null}. '
                              'Use exact atom identifiers and the chain-to-embedding-row map. No other state, coordinates or measured distances are provided in text. ')
                if condition=='facts':prefix += 'No native structure is supplied in this condition. Use measured_facts as the explicit numeric evidence. '
                if condition=='missing':prefix += 'Only state A structure is supplied; state B evidence is absent. Keep A evidence and abstain on undetermined B and change fields. '
                prompt = prefix+'Data: '+json.dumps(data,separators=(',',':'))
                if condition=='paired':
                    # Preserve the existing paired prompt exactly, allowing explicit cross-batch verification.
                    prompt = base['prompt']
                meta = dict(request_id=digest('native_extension_qa_20261117|'+base['question_id']+'|'+condition)[:24],
                            question_id=base['question_id'],pair_id=base['pair_id'],group=base['group'],task=base['task'],condition=condition,shard=qi%3)
                r.update(meta,prompt=prompt,prompt_sha256=digest(prompt),pdb_files=files,sequences=sequences,
                         sequence_sha256=[digest(s) for s in sequences],projection_fusion=condition!='facts',
                         chain_count=len(blocks[0]['chain_map']))
                t.update(meta)
                requests.append(r);targets.append(t)
                checks.append(dict(request_id=r['request_id'],source_states=sources,shown_states=shown,geometry_checked=True,
                                   source_request_id=base['request_id'],source_packet=parent))
            if len(conditions)>2:
                singles=[r for r in requests if r['question_id']==base['question_id'] and r['condition'].startswith('single_')]
                assert singles[0]['prompt']==singles[1]['prompt'],'Single-state text leaked state identity'
            qi+=1
    assert qi==9 and len(requests)==72
    # Add the three complementary conditions from the separately audited new base packet.
    base_dir=ROOT/'experiments/native_extension_qa_base_20261117'
    base_targets={r['request_id']:r for r in read_jsonl(base_dir/'targets_private.jsonl')}
    for r in read_jsonl(base_dir/'requests.jsonl'):
        if r['condition']=='paired':continue
        requests.append(r);targets.append(base_targets[r['request_id']])
        for f in r['pdb_files']:
            p=EXP/f['path'];p.parent.mkdir(parents=True,exist_ok=True);raw=(base_dir/f['path']).read_bytes()
            if p.exists():assert p.read_bytes()==raw
            else:p.write_bytes(raw)
        checks.append(dict(request_id=r['request_id'],geometry_checked=True,source_packet=base_dir.name))
    assert len(requests)==len(targets)==99 and len({r['request_id'] for r in requests})==99
    freeze(EXP/'requests.jsonl',requests,True)
    freeze(EXP/'targets_private.jsonl',targets,True)
    freeze(EXP/'preflight.json',checks)
    protocol=dict(date='2026-11-17',requests=99,questions=9,conditions=CONDITIONS+['sequence','renumber','anonymous'],
        per_scope='9 questions from one newly added native-panel family x11 conditions. Family already present in historical geometric benchmark; not a family-blind test.',
        sampling='All questions in both frozen parent packets; no outcome selection or prompt search. Existing paired prompt preserved byte-for-byte.',
        conditions_by_scope={'new_native_family':CONDITIONS+['sequence','renumber','anonymous']},
        single='Same question text for A and B; only one whole-assembly structure block, independent generation calls; pairing remains evaluator-side.',
        identical='Two copies of A; B PDB chains independently renamed to K onward, query mapping synchronized. A-A is an artificial invariance control, not a natural stable pair.',
        se3='Whole assembly (-y+11,x-7,z+3), determinant+1. All chains transformed together. Native feature tolerance remains0.002.',
        facts='Measured numbers and witnesses plus official non-fusion sequence projection; no native structure. Separate ablation.',
        missing='State A only, absent B; no deleted-atom model path and no imputation.',
        requests_per_shard={str(i):sum(r['shard']==i for r in requests) for i in range(3)},
        parent_hashes=parent_hashes,targets_private_sha256=sha256(EXP/'targets_private.jsonl'),
        scientific_scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),
        model_manifest_sha256=sha256(ROOT/'experiments/evolllama_native_20261115/model_manifest.json'),
        max_input_tokens=4096,max_new_tokens=256,seed=20261115,device='cpu',dtype='float32',do_sample=False,batch=1,
        training=False,output_repair=False,family_blind_test=False,script_sha256=sha256(__file__))
    freeze(EXP/'protocol.json',protocol)
    payload={EXP/'requests.jsonl':'requests.jsonl',EXP/'protocol.json':'protocol.json',
             ROOT/'cluster/native_extension_cpu_20261117.py':'runner.py',
             ROOT/'cluster/evolllama_native_cpu_v2_20261115.py':'shared_loader.py',
             ROOT/'experiments/evolllama_native_20261115/model_manifest.json':'model_manifest.json'}
    for r in requests:
        for f in r['pdb_files']:payload[EXP/f['path']]=f['path']
    freeze(EXP/'packet.lock.json',dict(files={n:sha256(p) for p,n in payload.items()}))
    payload[EXP/'packet.lock.json']='packet.lock.json'
    archive=ROOT/'deliverables/native_extension_qa_20261117.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for p,n in payload.items():z.write(p,n)
    code=('import base64,hashlib,io,pathlib,zipfile,subprocess\n'
          +'b=base64.b64decode('+repr(base64.b64encode(archive.read_bytes()).decode())+')\n'
          +'assert hashlib.sha256(b).hexdigest()=='+repr(sha256(archive))+'\n'
          +"p=pathlib.Path.home()/'native_extension_qa_20261117';p.mkdir(exist_ok=True)\n"
          +'z=zipfile.ZipFile(io.BytesIO(b));assert set(z.namelist())=='+repr(set(payload.values()))+'\n'
          +'for n in z.namelist():\n q=p/n\n if q.exists():assert q.read_bytes()==z.read(n)\n else:q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(z.read(n))\n'
          +"subprocess.check_call([str(pathlib.Path.home()/'native_evolllama_20261115/env/bin/python'),str(p/'runner.py'),'submit'])\n")
    (ROOT/'deliverables/ne.py').write_text(code,encoding='utf-8',newline='\n')
    print(dict(requests=len(requests),shards=protocol['requests_per_shard'],bytes=archive.stat().st_size,sha256=sha256(archive)))


if __name__=='__main__':main()
