"""Freeze a separate 80-request ATCase extension with the unchanged interface QA template."""
from zipfile import ZipFile,ZIP_DEFLATED
from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,dump,load,read_jsonl,write_jsonl,sha256
from evaluation.remaining_qa_packet_20261111 import build_question,geometry,digest

EXP=ROOT/'experiments/atcase_qa_20261113'


def main():
    questions=read_jsonl(ROOT/'review/remaining_tasks_20261113/atcase/questions_private.jsonl')
    assert len(questions)==10 and {q['group'] for q in questions}=={'E_coli_ATCase'}
    previous=load(ROOT/'experiments/remaining_qa_20261111/protocol.json')
    tokpath=ROOT/'resources/qwen35_27b_20261027/tokenizer.json'
    base=ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json'
    assert sha256(tokpath)==load(base)['files']['tokenizer.json']['sha256']
    tokenizer=Tokenizer.from_file(str(tokpath));requests=[];targets=[];maximum=0
    for q in questions:
        for side in ('A','B'):
            _,d,_=geometry(q,side);assert abs(d-q['distances'][side])<.002
        for condition in previous['conditions']:
            text,target=build_question(q,condition);rid=digest(q['question_id']+'|'+condition)[:24]
            n=len(tokenizer.encode(text,add_special_tokens=False).ids);maximum=max(maximum,n)
            assert n+40<=4096
            meta=dict(request_id=rid,question_id=q['question_id'],pair_id=q['pair_id'],group=q['group'],task=q['task'],condition=condition)
            requests.append(dict(**meta,prompt=text,prompt_sha256=digest(text)));targets.append(dict(**meta,**target))
    protocol=dict(date='2026-11-13',model=previous['model'],base_revision=previous['base_revision'],
        task='heterointerface',conditions=previous['conditions'],requests=len(requests),questions=len(questions),families=1,
        selection='All ten questions from the SHA-selected 2AT1/3AT1 full A6B6 ATCase assembly pair. Distinct new external family; not a newly blind large-sample test.',
        question_source_sha256=sha256(ROOT/'review/remaining_tasks_20261113/atcase/questions_private.jsonl'),
        original_template_sha256=sha256(ROOT/'evaluation/remaining_qa_packet_20261111.py'),
        scoring=previous['scoring'],max_input_tokens=4096,max_new_tokens=256,dtype='float32',device='cpu',
        input='Explicit query coordinates for all native X and Y chain copies. Full sequences supplied to the sequence control. No chain collapse; no omitted copy at the queried residues.',
        distinction='Coordinate-text LLM QA, separate from the native ProteinMPNN encoder/readout. Not a pretrained native-multichain protein-LLM result.')
    pp=EXP/'protocol.json'
    if pp.exists():assert load(pp)==protocol
    else:dump(pp,protocol)
    write_jsonl(EXP/'requests.jsonl',requests);write_jsonl(EXP/'targets_private.jsonl',targets);write_jsonl(EXP/'questions_private.jsonl',questions)
    dump(EXP/'preflight_audit.json',dict(passed=True,geometry_checks=20,requests=len(requests),max_prompt_tokens_without_chat=maximum,tokenizer_sha256=sha256(tokpath)))
    runner=ROOT/'cluster/atcase_qa_cpu_20261113.py'
    lock=dict(base_revision=protocol['base_revision'],requests_sha256=sha256(EXP/'requests.jsonl'),runner_sha256=sha256(runner),protocol_sha256=sha256(pp),evaluator_labels_in_packet=False)
    dump(EXP/'packet.lock.json',lock)
    files={runner:'runner.py',EXP/'requests.jsonl':'requests.jsonl',pp:'protocol.json',EXP/'packet.lock.json':'packet.lock.json',base:'base.lock.json'}
    archive=ROOT/'deliverables/atcase_qa_20261113.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for path,name in files.items():z.write(path,name)
    print(dict(requests=len(requests),max_tokens=maximum,archive_sha256=sha256(archive),bytes=archive.stat().st_size))


if __name__=='__main__':main()
