"""Reuse the original two-chain free-response QA protocol on the audited yeast pair."""
from collections import Counter
import hashlib
import inspect
import json
from zipfile import ZIP_DEFLATED,ZipFile
from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation import native_cdk2_packet_20261117 as old
from evaluation.native_family_packet_20261115 import freeze

NAME='native_stable_qa_20261120'
EXP=ROOT/'experiments'/NAME
OUT=ROOT/'review'/NAME
SOURCE=ROOT/'review/native_stable_interface_controls_20261120'


def build(job_name='pb_stable20_yeast',worker='native_stable_free_20261120.py',extra_plan=None,assembly_preparer=None):
    case,=read_jsonl(SOURCE/'qualified_stable_cases.jsonl')
    family,=[r for r in read_jsonl(SOURCE/'family_audit.jsonl') if r['accepted']]
    assert family['pair_id']==case['pair_id']
    assert Counter(q['change'] for q in case['questions'])=={'retained':3,'absent':3}
    totals={sum(len(c['sequence']) for c in st['chains']) for st in case['states'].values()}
    assert len(totals)==1
    residues=totals.pop()
    template=inspect.getsource(old.build)
    code=template[template.index('    prefix=templates()'):template.index('    runner=(ROOT/')]
    for src,dst,n in [('558','397',3),('==99==','==66==',1),(')==9 for c',')==6 for c',1),('dict(questions=9,conditions=11','dict(questions=6,conditions=11',1)]:
        assert code.count(src)==n,(src,code.count(src))
        code=code.replace(src,dst)
    body='def prepare(case):\n'+code
    if assembly_preparer is None:
        assert residues==397 and all(len(st['chains'])==2 for st in case['states'].values())
        namespace=dict(old.__dict__,EXP=EXP,OUT=OUT)
        exec(compile(body,'<original paired-native QA generator, same prompts>','exec'),namespace)
        namespace['prepare'](case)
    else:
        body=inspect.getsource(inspect.getmodule(assembly_preparer))
        assembly_preparer(case,EXP,OUT)
    rs=read_jsonl(EXP/'requests.jsonl')
    audit=load(OUT/'qa_preflight.json')
    plan=dict(questions=6,requests=66,conditions=old.COND,requests_per_shard={'0':66},group=case['group'],original_case=case['pair_id'],
        scope='Six naturally stable interface measurements from a complete two-chain yeast complex with matching deposited constructs. New to the five-family native panel. One CATH superfamily overlaps the wider historical benchmark. Only retained and absent are evaluated. No new gain/loss or family-blind transfer claim.',
        frozen_question_source_sha256=sha256(SOURCE/'qualified_stable_cases.jsonl'),family_audit_sha256=sha256(SOURCE/'family_audit.jsonl'),wider_overlap=family['wider_benchmark_overlap'],
        parent_generator_sha256=sha256(old.__file__),derived_preparation_sha256=hashlib.sha256(body.encode()).hexdigest(),
        request_sha256=sha256(EXP/'requests.jsonl'),private_target_sha256=sha256(EXP/'targets_private.jsonl'),
        reference_scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),max_new_tokens=256,max_input_tokens=4096,
        dtype='float32',do_sample=False,input_path='Original complete biological assemblies and official ProteinMPNN+ESM2 fusion in EvoLlama.',
        reference_model_manifest_sha256=sha256(ROOT/'experiments/evolllama_native_20261115/model_manifest.json'),
        full_backbone_residues_each_state=residues,A_B_question_conditions=old.COND)
    if extra_plan:plan.update(extra_plan)
    freeze(EXP/'protocol.json',plan)
    freeze(EXP/'units.json',[dict(unit='0',name=job_name,runner='worker.py',cpus=24,memory='48G',wall='06:00:00',python='native_evolllama_20261115/env/bin/python')])
    files={'plan.json':EXP/'protocol.json','protocol.json':EXP/'protocol.json','units.json':EXP/'units.json','requests.jsonl':EXP/'requests.jsonl',
        'worker.py':ROOT/'cluster'/worker,'engine.py':ROOT/'cluster/native_extension_cpu_20261117.py',
        'shared_loader.py':ROOT/'cluster/evolllama_native_cpu_v2_20261115.py','dispatch.py':ROOT/'cluster/followup_dispatch_20261120.py',
        'model_manifest.json':ROOT/'experiments/evolllama_native_20261115/model_manifest.json'}
    for r in rs:
        for f in r['pdb_files']:files[f['path']]=EXP/f['path']
    freeze(EXP/'packet.lock.json',dict(files={n:sha256(p) for n,p in files.items()},no_private_targets=True))
    files['packet.lock.json']=EXP/'packet.lock.json';archive=ROOT/'deliverables'/(NAME+'.zip')
    if not archive.exists():
        with ZipFile(archive,'x',ZIP_DEFLATED) as z:
            for n,p in sorted(files.items()):z.write(p,n)
    with ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==set(files)
        for n,p in files.items():assert hashlib.sha256(z.read(n)).hexdigest()==sha256(p)
    receipt=dict(archive_sha256=sha256(archive),bytes=archive.stat().st_size,requests=len(rs),questions=6,conditions=11,
        max_recomputed_distance_error=max(r['max_source_distance_error'] for r in audit['rows']),model_outputs_at_freeze=0)
    freeze(OUT/'packet_receipt.json',receipt);print(receipt)


if __name__=='__main__':build()
