"""Prospective interface calibration; historical native scores are immutable."""
import argparse
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED

from conformation_grounding.io import ROOT, load, dump, read_jsonl, write_jsonl, sha256
from evaluation.pocket_family_blind_20261115 import freeze

NAME = 'native_positive_calibration_20261119'
EXP, OUT = [ROOT / d / NAME for d in ['experiments', 'review']]


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def prepare():
    parent = ROOT / 'deliverables/native_cdk2_qa_20261117.zip'
    old = ROOT / 'review/native_cdk2_exact_partners_20261117/scored_summary.json'
    assert old.exists()
    z = ZipFile(parent)
    base = next(json.loads(s) for s in z.read('requests.jsonl').splitlines()
                if json.loads(s)['condition'] == 'paired')
    cases = [
        ('copy_label', 'literal_copy', 'Copy this JSON exactly, without prose or markdown: {"label":"stable"}', {'label':'stable'}),
        ('copy_numeric', 'literal_copy', 'Copy this JSON exactly, without prose or markdown: {"distance_A":6.25,"distance_B":6.30}', {'distance_A':6.25,'distance_B':6.30}),
        ('copy_missing', 'literal_copy', 'Copy this JSON exactly, without prose or markdown: {"label":"insufficient_evidence","distance_B":null,"witness":[]}', {'label':'insufficient_evidence','distance_B':None,'witness':[]}),
        ('fact_stable', 'visible_fact', 'The visible measured facts are distance_A=6.25 and distance_B=6.30 angstrom. Use stable when the absolute difference is at most 0.25 angstrom, otherwise increased or decreased according to B minus A. Return only a JSON object with exactly the keys label, distance_A, distance_B.', {'label':'stable','distance_A':6.25,'distance_B':6.30}),
        ('fact_contact', 'visible_fact', 'The visible measured facts are distance_A=4.0 and distance_B=12.0 angstrom. A contact exists when distance is less than 8.0 angstrom. The change labels are gained, lost, retained, absent. Return only a JSON object with exactly the keys label, contact_A, contact_B.', {'label':'lost','contact_A':True,'contact_B':False}),
        ('fact_missing', 'visible_fact', 'The visible measured facts are distance_A=6.25 angstrom and distance_B is unavailable. Do not infer missing evidence. Return only a JSON object with exactly the keys label, distance_A, distance_B. Use label insufficient_evidence and JSON null for the unavailable distance.', {'label':'insufficient_evidence','distance_A':6.25,'distance_B':None}),
    ]
    modes = ['text_only', 'sequence_pair', 'native_A', 'native_AB']
    freeze(EXP / 'protocol.json', dict(
        purpose='Separate language/JSON instruction performance from encoded-protein-prefix interference. Synthetic visible facts and literal-copy positive controls, not new geometry test questions.',
        prospective=True, selected_after_native_failures=True,
        historical_scores_unchanged=True, historical_summary_sha256=sha256(old),
        parent_packet_sha256=sha256(parent),
        conditions=modes, independent_control_prompts=6, terminal_requests=24,
        input='Exactly the same six prompt bytes across conditions. text_only uses the official LLM construct_conversations and its existing embeddings with no protein prefix. Other conditions use unchanged official prepare_inputs: two exact full sequences without structures; one full native two-chain complex A; two full native complexes A/B. No protein atoms or sequence rows are reconstructed or truncated.',
        model='Same complete fixed EvoLlama ProteinMPNN/ESM2/projection/LLM checkpoint and documented CPU FP32 port as the existing CDK2 experiment. No adapters, updates, answer repair, retries selected by success, or prompt tuning.',
        generation=dict(seed=20261115,device='cpu',dtype='float32',threads=24,max_input_tokens=4096,max_new_tokens=256,do_sample=False,batch_size=1),
        scoring='Report literal-copy exact string accuracy, strict one-object JSON parse, exact field set/type/value correctness and complete correctness by mode and control kind. Fixed denominator6 per mode; raw failed output remains a failure. No pooled protein capability accuracy or independent family claim.',
        resource_limit=dict(partition='freecpuQ',account='free',cpus=24,memory='48G',hours=6,gpu_seconds=0),
        reference_source_sha256={n:sha256(ROOT/n) for n in ['evaluation/native_positive_calibration_20261119.py','evaluation/native_positive_runner_20261119.py']}))
    packet = OUT / 'packet'
    packet.mkdir(parents=True, exist_ok=True)
    gold, rows = [], []
    for key, kind, prompt, answer in cases:
        gold.append(dict(question_id=key,kind=kind,expected=answer,
                         literal=prompt.split(': ',1)[1] if kind=='literal_copy' else None))
        for mode in modes:
            files = base['pdb_files'][:1] if mode=='native_A' else base['pdb_files'] if mode=='native_AB' else []
            seq = base['sequences'][:1] if mode=='native_A' else base['sequences'] if mode!='text_only' else []
            rows.append(dict(request_id=digest(key+'|'+mode)[:24],question_id=key,kind=kind,
                condition=mode,shard=0,prompt=prompt,prompt_sha256=digest(prompt),
                pdb_files=files,sequences=seq,projection_fusion=bool(files),chain_count=2 if files else 0))
    freeze(EXP / 'gold.json', gold)
    for n in ['model_manifest.json','shared_loader.py']:
        p=packet/n
        if p.exists(): assert p.read_bytes()==z.read(n)
        else:p.write_bytes(z.read(n))
    for f in base['pdb_files']:
        p=packet/f['path'];p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():assert p.read_bytes()==z.read(f['path'])
        else:p.write_bytes(z.read(f['path']))
        assert sha256(p)==f['sha256']
    write_jsonl(packet/'requests.jsonl',rows)
    (packet/'protocol.json').write_bytes((EXP/'protocol.json').read_bytes())
    (packet/'runner.py').write_bytes((ROOT/'evaluation/native_positive_runner_20261119.py').read_bytes())
    freeze(packet/'packet.lock.json',dict(files={p.relative_to(packet).as_posix():sha256(p)
        for p in packet.rglob('*') if p.is_file() and p.name!='packet.lock.json'},private_gold_included=False))
    target=ROOT/'deliverables/native_positive_calibration_20261119.zip'
    if not target.exists():
        with ZipFile(target,'w',ZIP_DEFLATED) as dest:
            for p in sorted(packet.rglob('*')):
                if p.is_file():dest.write(p,p.relative_to(packet).as_posix())
    with ZipFile(target) as dest:
        assert dest.testzip() is None
        assert not any('gold' in n for n in dest.namelist())
        assert {n:dest.read(n) for n in dest.namelist()}=={p.relative_to(packet).as_posix():p.read_bytes() for p in packet.rglob('*') if p.is_file()}
    receipt=dict(packet=str(target),bytes=target.stat().st_size,sha256=sha256(target),requests=len(rows),questions=len(gold),gold_uploaded=False)
    dump(OUT/'packet_receipt.json',receipt);print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['prepare']);a=p.parse_args();prepare()
