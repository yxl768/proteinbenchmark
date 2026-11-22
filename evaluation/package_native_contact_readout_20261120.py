"""Freeze the same heterointerface questions under a one-token response contract."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from math import dist
from zipfile import ZIP_DEFLATED, ZipFile
from Bio.PDB import PDBParser
from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation.native_family_packet_20261115 import freeze

NAME='native_contact_readout_20261120'
EXP,OUT=ROOT/'experiments'/NAME,ROOT/'review'/NAME
PARENTS=['native_completion_20261116','native_cdk2_qa_20261117']
LABELS=['gained','lost','retained','absent','insufficient_evidence']
TEXT=('Two protein states A and B are compared. A contact is a minimum C-alpha distance strictly below 8 angstroms '
      'between any listed X-copy and Y-copy atoms. What happens to the contact from state A to state B? '
      'Gained means absent then present. Lost means present then absent. Retained means present in both. '
      'Absent means absent in both. Choose insufficient_evidence when either structure is unavailable and no distances are given. '
      'Chain maps locate the atoms in the complete protein blocks. ')


def digest(s):return hashlib.sha256(s.encode()).hexdigest()


def minimum(model,data,side):
    chainmap=next(x['chain_map'] for x in data['structure_blocks_in_order'] if x['state']==side)
    xyz=[]
    for atoms in data['query_groups'][side]:
        coords=[]
        for a in atoms:
            role,num,atom=a.split(':')
            coords.append(model[chainmap[role]['pdb_chain']][int(num)][atom].get_coord())
        xyz.append(coords)
    return min(dist(x,y) for x in xyz[0] for y in xyz[1])


def build():
    parsed={};files={};requests=[];gold=[];checks=[];parents={};units={}
    tokpath=ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json'
    tok=Tokenizer.from_file(str(tokpath))
    for label in 'ABCDE':
        for spell in (label,' '+label):
            ids=tok.encode(spell,add_special_tokens=False).ids
            assert len(ids)==1 and tok.decode(ids)==spell
    for name in PARENTS:
        source=ROOT/'experiments'/name
        rows=read_jsonl(source/'requests.jsonl')
        targets={p['request_id']:p for p in read_jsonl(source/'targets_private.jsonl')}
        parents[name]={f:sha256(source/f) for f in ['protocol.json','requests.jsonl','targets_private.jsonl']}
        paired=sorted((r for r in rows if r['condition']=='paired' and r['task']=='heterointerface'),key=lambda r:r['question_id'])
        for q in paired:
            target=targets[q['request_id']]
            m=json.loads(q['prompt'].split('Data: ',1)[1])
            f=q['pdb_files'];seq=q['sequences']
            assert len(f)==len(seq)==2 and seq[0]==seq[1]
            group=q['group'];unit=units.setdefault(group,'g'+str(len(units)))
            distances=[]
            for i,side in enumerate('AB'):
                p=source/f[i]['path'];assert sha256(p)==f[i]['sha256']
                files[f[i]['path']]=p
                if f[i]['path'] not in parsed:parsed[f[i]['path']]=PDBParser(QUIET=True).get_structure('entire',str(p))[0]
                value=minimum(parsed[f[i]['path']],m,side)
                assert abs(value-target['states'][side]['distance'])<.003 and abs(value-8)>=.998
                distances.append(value)
            forward={(False,True):'gained',(True,False):'lost',(True,True):'retained',(False,False):'absent'}
            assert forward[tuple(x<8 for x in distances)]==target['change']
            for condition in ('native_AB','swapped','sequence','text_facts'):
                order=[1,0] if condition=='swapped' else [0,1]
                blocks=[dict(state=b,chain_map=deepcopy(m['structure_blocks_in_order'][idx]['chain_map'])) for b,idx in zip('AB',order)]
                data=dict(blocks=blocks,query_groups={b:m['query_groups']['AB'[i]] for b,i in zip('AB',order)})
                chosen=[f[j] for j in order] if condition in ('native_AB','swapped') else []
                sequences=[seq[j] for j in order] if condition!='text_facts' else []
                if condition=='text_facts':data=dict(minimum_distance_angstroms={b:round(distances[i],3) for b,i in zip('AB',order)})
                else:data['structure_evidence_supplied']=bool(chosen)
                valid='insufficient_evidence' if condition=='sequence' else forward[tuple(distances[i]<8 for i in order)]
                rotation=int(digest(q['question_id'])[:8],16)%len(LABELS)
                for permutation in (0,1):
                    offset=(rotation+2*permutation)%5
                    options=dict(zip('ABCDE',LABELS[offset:]+LABELS[:offset]))
                    prefix=TEXT+'Evidence '+json.dumps(data,separators=(',',':'))+'. Options '
                    prompt=prefix+' '.join(k+' = '+v+'.' for k,v in options.items())+' Reply with exactly one uppercase letter.'
                    ident=digest('|'.join([NAME,q['question_id'],condition,str(permutation)]))[:24]
                    r=dict(request_id=ident,question_id=q['question_id'],pair_id=q['pair_id'],group=group,unit=unit,
                        condition=condition,permutation=permutation,options=options,prompt=prompt,prompt_sha256=digest(prompt),
                        pdb_files=chosen,sequences=sequences,sequence_sha256=[digest(s) for s in sequences],chain_count=q['chain_count'])
                    assert len(tok.encode(prompt,add_special_tokens=False).ids)+sum(map(len,sequences))+128<4096
                    requests.append(r);gold.append(dict(request_id=ident,expected=valid))
            checks.append(dict(question_id=q['question_id'],family=group,physical_distances=distances,
                original_class=target['change'],max_source_distance_error=max(abs(d-target['states'][s]['distance']) for s,d in zip('AB',distances))))
    assert len(requests)==208==len({r['request_id'] for r in requests}) and len(checks)==26 and len(units)==3
    freeze(EXP/'requests.jsonl',requests,True);freeze(EXP/'targets_private.jsonl',gold,True)
    freeze(OUT/'coordinate_validation.json',checks)
    plan=dict(original_plan_sha256=sha256(ROOT/'同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md'),parents=parents,
        questions=26,previously_measured_heterocomplexes=3,requests=208,conditions=['native_AB','swapped','sequence','text_facts'],
        model_manifest_sha256=sha256(ROOT/'experiments/evolllama_native_20261115/model_manifest.json'),tokenizer_sha256=sha256(tokpath),
        requests_sha256=sha256(EXP/'requests.jsonl'),private_labels_sha256=sha256(EXP/'targets_private.jsonl'),
        coordinate_validation_sha256=sha256(OUT/'coordinate_validation.json'),
        scientific_scope='Prospective diagnostic on previously tested questions after failed multivariate JSON output. No new independent complexes. Position numbering defaults to the official generation path.',
        metrics='Report independent rows and pairs by condition and group, greedy single output token decoded literally as A..E or space plus one letter, exact category accuracy over every request, restricted-choice accuracy from logsumexp of two first-token scores per letter, exact fraction of total vocabulary mass in all ten accepted tokens. Report category agreement under complete option-position rotation and correct in both permutations. The restricted measure and single-letter experiment do not establish correct distance/witness JSON outputs.',
        numeric='Reference path is official CPU FP32 generation, one token per prompt, no sampling. A CPU layer-streamed implementation may additionally run with the same original weights and native embeddings; document numeric validation and report installation or implementation independently until equivalence is tested.',
        runner_sha256=sha256(ROOT/'cluster/native_contact_readout_20261120.py'),options=LABELS,permutations_per_request=2,selection_used_model_output=False)
    freeze(EXP/'plan.json',plan)
    units=[dict(unit=u,group=g,requests=sum(r['unit']==u for r in requests),name='pb_nread20_'+u,runner='worker.py',
        python='native_evolllama_20261115/env/bin/python',cpus=24,memory='48G',wall='06:00:00') for g,u in units.items()]
    freeze(EXP/'units.json',units)
    files.update({n:EXP/n for n in ('requests.jsonl','plan.json','units.json')})
    files.update({'worker.py':ROOT/'cluster/native_contact_readout_20261120.py','shared_loader.py':ROOT/'cluster/evolllama_native_cpu_v2_20261115.py',
        'dispatch.py':ROOT/'cluster/followup_dispatch_20261120.py','model_manifest.json':ROOT/'experiments/evolllama_native_20261115/model_manifest.json'})
    freeze(EXP/'packet.lock.json',dict(files={n:sha256(p) for n,p in files.items()},no_private_targets=True))
    files['packet.lock.json']=EXP/'packet.lock.json'
    path=ROOT/'deliverables'/(NAME+'.zip')
    if not path.exists():
        with ZipFile(path,'x',ZIP_DEFLATED) as z:
            for n,p in sorted(files.items()):z.write(p,n)
    with ZipFile(path) as z:
        assert z.testzip() is None and set(z.namelist())==files.keys()
        assert all(hashlib.sha256(z.read(n)).hexdigest()==sha256(p) for n,p in files.items())
    receipt=dict(bytes=path.stat().st_size,sha256=sha256(path),questions=26,conditions=4,model_generations_at_freeze=0,
        per_group=dict(Counter(r['group'] for r in requests)),source_error_max=max(c['max_source_distance_error'] for c in checks))
    freeze(OUT/'packet_receipt.json',receipt);print(receipt)


if __name__=='__main__':build()
