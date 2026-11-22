"""Freeze and score one anonymous MD contact question per independently selected protein."""
from collections import defaultdict
import hashlib
import json
from math import dist
from pathlib import Path
import re
import shutil
from statistics import mean
import sys
from zipfile import ZIP_DEFLATED, ZipFile

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.pocket_family_blind_20261115 import freeze

NAME='atlas_contact_qa_20261121'
EXP,OUT=(ROOT/folder/NAME for folder in ('experiments','review'))
PANEL=ROOT/'review/atlas_family_panel_20261121'
SELECTION=ROOT/'experiments/atlas_family_panel_20261121/selected.json'
LABELS=('absent','retained','gained','lost','insufficient_evidence')
TEXT={'absent':'noncontact in both frames','retained':'contact in both frames','gained':'noncontact in A and contact in B',
      'lost':'contact in A and noncontact in B','insufficient_evidence':'insufficient frame-specific information'}


def digest(s):return hashlib.sha256(s.encode()).hexdigest()


def build():
    primary=PANEL/'questions_and_fixed_answers.jsonl';summary=load(PANEL/'summary.json')
    assert summary['completed_proteins']==50 and summary['fixed_correct']==summary['questions']==503
    selected={r['id']:r for r in load(SELECTION)};assert sha256(SELECTION)==summary['selected_sha256']
    by_protein=defaultdict(list)
    for q in read_jsonl(primary):by_protein[q['protein']].append(q)
    protocol=EXP/'design.json'
    freeze(protocol,dict(panel=sha256(primary),panel_registration=sha256(SELECTION),panel_summary=sha256(PANEL/'summary.json'),
        study='One question per one of the 50 registered proteins. Choose the lowest fixed salted hash of question_id per protein regardless of class. Use the same permuted A-E options for all three conditions of that protein. Supply the same full sequence and positions; vary only two C-alpha coordinates per frame versus numeric distances versus sequence only. Grade sequence-only as insufficient evidence. Primary strict free-greedy letter parsed from at most eight actual tokens, secondary option-restricted first-token readout. Family-isolated simulation diagnostic, no parameter updates.'))
    prompts=[];targets=[];chosen=[]
    for protein,possible in sorted(by_protein.items()):
        q=min(possible,key=lambda r:digest('ATLAS-independent-protein-v1|'+r['question_id']))
        p=selected[protein];qid=q['question_id'];a,b=q['positions_1based'];chosen.append(dict(protein=protein,question_id=qid))
        labels=sorted(LABELS,key=lambda label:digest('ATLAS-option-v1|'+qid+'|'+label));order=dict(zip('ABCDE',labels))
        options='\n'.join(letter+'. '+TEXT[label] for letter,label in order.items())
        coord=[[tuple(round(float(x),5) for x in atom) for atom in q['coordinates_'+s]] for s in ('A','B')]
        ds=[dist(*block) for block in coord];outcome={(False,False):'absent',(True,True):'retained',(False,True):'gained',(True,False):'lost'}
        assert all(d<7 or d>9 for d in ds) and outcome[tuple(d<7 for d in ds)]==q['change']
        assert all(abs(d-v)<.0001 for d,v in zip(ds,q['independent_distance_Angstrom']))
        for condition in ('coordinates','distances','sequence'):
            if condition=='coordinates':
                facts='\n'.join('Frame '+s+' C-alpha coordinates (angstroms): '+str(a)+' '+str(c[0])+', '+str(b)+' '+str(c[1])+'.' for s,c in zip('AB',coord))
            elif condition=='distances':
                facts='\n'.join('Frame '+s+' C-alpha separation (angstroms): '+format(d,'.5f')+'.' for s,d in zip('AB',ds))
            else:facts='Only the sequence and positions are available.'
            prompt=(f'Two frames A and B have this identical protein sequence: {p["sequence"]}\n'
                f'Use C-alpha atoms at 1-based positions {a} and {b}. Distances below 7 angstroms are definitely in contact and above 9 angstroms are definitely noncontact.\n'
                +facts+'\nWhich description follows from the supplied input?\n'+options+'\nRespond with exactly one letter A, B, C, D or E.')
            rid=digest('atlas-md-qa|'+qid+'|'+condition)[:24];truth='insufficient_evidence' if condition=='sequence' else q['change']
            prompts.append(dict(request_id=rid,prompt=prompt,prompt_sha256=digest(prompt)))
            targets.append(dict(request_id=rid,question_id=qid,protein=protein,condition=condition,
                simulation_change=q['change'],truth=truth,correct_letter=next(k for k,v in order.items() if v==truth),options=order))
    assert len({r['request_id'] for r in prompts})==150 and len(chosen)==50
    freeze(EXP/'selected_questions.json',chosen)
    for name,records in [('requests',prompts),('targets_private',targets)]:
        path=EXP/(name+'.jsonl')
        if path.exists():assert read_jsonl(path)==records
        else:write_jsonl(path,records)
    model_lock=ROOT/'review/md_reaudit_20261114/compositional_qa_v2/received_complete_20261115/base.lock.json'
    files={'runner.py':ROOT/'cluster/atlas_contact_20261121.py','base.lock.json':model_lock,'requests.jsonl':EXP/'requests.jsonl'}
    base_protocol=load(ROOT/'experiments/strict_transfer_20261121/protocol.json')
    assert sha256(model_lock)==base_protocol['files']['base.lock.json']
    freeze(EXP/'protocol.json',dict(design_sha256=sha256(protocol),selected_questions_sha256=sha256(EXP/'selected_questions.json'),
        target_commitment_sha256=sha256(EXP/'targets_private.jsonl'),model_revision=base_protocol['base_revision'],model='Qwen3.5-9B',
        dtype='float32',do_sample=False,max_new_tokens=8,requests=150,proteins=50,conditions=['coordinates','distances','sequence'],
        files={n:sha256(p) for n,p in files.items()}))
    files['protocol.json']=EXP/'protocol.json';archive=OUT/(NAME+'.zip');OUT.mkdir(exist_ok=True,parents=True)
    if not archive.is_file():
        with ZipFile(archive,'x',ZIP_DEFLATED) as z:
            for n,p in files.items():z.write(p,NAME+'/'+n)
    with ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())=={NAME+'/'+n for n in files}
        for n,p in files.items():assert z.read(NAME+'/'+n)==p.read_bytes()
    freeze(OUT/'packet_receipt.json',dict(name=archive.name,bytes=archive.stat().st_size,sha256=sha256(archive),
        actual_outputs_at_freeze=0,answer_key_uploaded=False))
    print('ATLAS_PACKET',archive,archive.stat().st_size,sha256(archive),flush=True)


def score(archive_name,size,checksum):
    from tokenizers import Tokenizer
    assert Path(archive_name).name==archive_name and re.fullmatch(r'atlas_contact_results_\d{8}_\d{6}\.zip',archive_name)
    path=OUT/'received'/archive_name;path.parent.mkdir(exist_ok=True,parents=True)
    if not path.is_file():
        candidates=[p for p in (Path.home()/'Downloads').iterdir() if p.is_file() and p.stat().st_size==size]
        shutil.copyfile(next(p for p in candidates if sha256(p)==checksum),path)
    assert path.stat().st_size==size and sha256(path)==checksum
    p=load(EXP/'protocol.json');assert sha256(EXP/'targets_private.jsonl')==p['target_commitment_sha256']
    assert sha256(EXP/'requests.jsonl')==p['files']['requests.jsonl']
    req={r['request_id']:r for r in read_jsonl(EXP/'requests.jsonl')};truth={r['request_id']:r for r in read_jsonl(EXP/'targets_private.jsonl')}
    tokfile=ROOT/'resources/qwen35_27b_20261027/tokenizer.json';lock=load(ROOT/'review/md_reaudit_20261114/compositional_qa_v2/received_complete_20261115/base.lock.json')
    assert sha256(tokfile)==lock['files']['tokenizer.json']['sha256'];tok=Tokenizer.from_file(str(tokfile))
    rows=[];seen=set()
    with ZipFile(path) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        get=lambda n:json.loads(z.read(n));assert get('protocol.json')==p
        sub=get('submission.json');assert sub['protocol_sha256']==sha256(EXP/'protocol.json')
        jobs={}
        for name in sorted(n for n in z.namelist() if n.startswith('results/runtime-')):
            r=get(name)
            assert name=='results/runtime-'+r['job']+'.json' and r['dtype']=='float32' and r['base_revision']==p['model_revision'] and r['runner_sha256']==p['files']['runner.py']
            assert r['protocol_sha256']==sub['protocol_sha256'] and r['transformers']=='5.19.0'
            for c in 'ABCDE':assert r['option_token_ids'][c]==[tok.encode(s,add_special_tokens=False).ids[0] for s in (c,' '+c)]
            jobs[r['job']]=r
        for name in sorted(n for n in z.namelist() if n.startswith('results/responses/')):
            r=get(name);rid=r['request_id'];assert name=='results/responses/'+rid+'.json' and rid not in seen;seen.add(rid)
            assert r['job'] in jobs and r['protocol_sha256']==sub['protocol_sha256'] and r['runner_sha256']==p['files']['runner.py']
            assert 0<r['input_tokens']<=2048 and 0<len(r['output_ids'])<=8 and tok.decode(r['output_ids'],skip_special_tokens=True)==r['text']
            assert r['first_top_token']==r['output_ids'][0] and r['prompt_sha256']==req[rid]['prompt_sha256']==digest(req[rid]['prompt'])
            opts=r['option_probabilities'];assert set(opts)==set('ABCDE') and all(len(v)==2 and min(v)>=0 for v in opts.values())
            probs={c:sum(v) for c,v in opts.items()};mass=sum(probs.values());assert 0<mass<=1.00001 and max(map(max,opts.values()))<=r['first_top_probability']+.000001
            pred=re.fullmatch(r'\s*([A-E])\s*[.]?\s*',r['text']);gold=truth[rid]['correct_letter'];best=max(probs,key=probs.get)
            rows.append(dict(truth[rid],free_answer=r['text'],free_valid=bool(pred),free_correct=bool(pred and pred[1]==gold),
                restricted_answer=best,restricted_correct=best==gold,option_mass=mass,token_probabilities=opts,input_tokens=r['input_tokens'],
                output_tokens=len(r['output_ids']),seconds=r['elapsed_seconds']))
        complete=('results/complete.json' in z.namelist()) and seen==set(req)
        if complete:assert get('results/complete.json')['protocol_sha256']==sub['protocol_sha256']
    by_cond={}
    for cond in p['conditions']:
        part=[r for r in rows if r['condition']==cond]
        by_cond[cond]=dict(n=len(part),proteins=len({r['protein'] for r in part}),free_correct=sum(r['free_correct'] for r in part),
            restricted_correct=sum(r['restricted_correct'] for r in part),valid=sum(r['free_valid'] for r in part),
            by_truth={c:dict(n=len(s),free_correct=sum(v['free_correct'] for v in s)) for c in sorted({r['truth'] for r in part}) for s in [[v for v in part if v['truth']==c]]},
            mean_option_mass=mean(r['option_mass'] for r in part) if part else None)
    folder=OUT/'scored'/path.stem
    write_jsonl(folder/'rows.jsonl',rows);summary=dict(complete=complete,job=sub['job'],responses=len(rows),by_condition=by_cond,
        input_tokens=sum(r['input_tokens'] for r in rows),output_tokens=sum(r['output_tokens'] for r in rows),elapsed_seconds=sum(r['seconds'] for r in rows),
        archive=path.relative_to(ROOT).as_posix(),archive_sha256=checksum,rows=(folder/'rows.jsonl').relative_to(ROOT).as_posix(),rows_sha256=sha256(folder/'rows.jsonl'))
    dump(folder/'summary.json',summary)
    latest=OUT/'latest_verified.json'
    if latest.is_file():
        old=load(latest);prior={r['request_id']:r for r in read_jsonl(ROOT/old['rows'])}
        current={r['request_id']:r for r in rows};assert all(current[i]==r for i,r in prior.items())
    dump(latest,summary);print('ATLAS_SCORED',summary['job'],len(rows),by_cond,flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:build()
    else:score(sys.argv[1],int(sys.argv[2]),sys.argv[3])
