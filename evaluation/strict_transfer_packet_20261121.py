"""Freeze the historical, E6-unseen strict pocket panel and independently locked LoRA weights."""
from collections import Counter
import hashlib
import json
from zipfile import ZIP_DEFLATED,ZipFile

from conformation_grounding.io import ROOT, load, read_jsonl, sha256, write_jsonl
from evaluation.guide_reaudit_metrics_20261121 import ARCHIVE,ARCHIVE_SHA
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_transfer_20261121'
EXP,OUT=(ROOT/p/NAME for p in ('experiments','review'))
SOURCES=('pocket_qa_20261114','fab_pocket_qa_20261115')


def build():
    assert sha256(ARCHIVE)==ARCHIVE_SHA
    held=ROOT/'review/e6_heldout_family_audit_20261121/summary.json';audit=load(held)
    assert audit['complete'] and all(audit['overlap_by_panel']['historical_strict/'+k]==[] for k in ('Fab','PF00068','PF00439'))
    rows=[];sources={}
    for source in SOURCES:
        folder=ROOT/'experiments'/source;lock=load(folder/'packet.lock.json');p=load(folder/'protocol.json')
        assert sha256(folder/'requests.jsonl')==lock['requests_sha256'] and sha256(folder/'protocol.json')==lock['protocol_sha256']
        for r in read_jsonl(folder/'requests.jsonl'):
            assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
            rows.append(dict(r,source=source,max_input_tokens=p['max_input_tokens']))
        sources[source]=dict(requests_sha256=lock['requests_sha256'],protocol_sha256=lock['protocol_sha256'],
            target_sha256=sha256(folder/'targets_private.jsonl'))
    assert len({r['request_id'] for r in rows})==24 and len({r['question_id'] for r in rows})==4 and len({r['group'] for r in rows})==3
    assert set(Counter(r['condition'] for r in rows).values())=={4}
    EXP.mkdir(exist_ok=True,parents=True)
    req=EXP/'requests.jsonl'
    if not req.exists():write_jsonl(req,rows)
    assert read_jsonl(req)==rows
    ref='e6_development100_20261120'
    units=load(ROOT/'experiments'/ref/'units.json'); arms=load(ROOT/'experiments'/ref/'plan.json')['arms']
    ckpts=[dict(id='base',task=0,path=None,sha256=None)]
    with ZipFile(ARCHIVE) as z:
        for u in units:
            path='units/'+u['unit']+'/results/'+u['arm']+'/seed_'+str(u['seed'])
            done=json.loads(z.read(ref+'/'+path+'/trained.json'))
            h=hashlib.sha256(z.read(ref+'/'+path+'/adapter.pt')).hexdigest()
            assert h==done['checkpoint_sha256'] and done['updates']==64
            ckpts.append(dict(id=u['arm']+'_'+str(u['seed']),task=arms.index(u['arm']),path=path+'/adapter.pt',sha256=h))
    sources_on_disk={'runner.py':ROOT/'cluster/strict_transfer_20261121.py',
                     'prefill_validation.py':ROOT/'cluster/fab_pocket_retry2_20261115.py',
                     'requests.jsonl':req,'base.lock.json':ROOT/'review/md_reaudit_20261114/compositional_qa_v2/received_complete_20261115/base.lock.json'}
    protocol=dict(scope='Retrospective contact-to-strict-pocket transfer in three historical strict families, all isolated from the actual E6 training and validation pool on available annotations. All 4 original strict questions and all 6 conditions; do not interpret as new all-history-discovery families.',
        files={n:sha256(p) for n,p in sources_on_disk.items()},sources=sources,base_revision=lock['base_revision'],checkpoints=ckpts,
        heldout_audit_sha256=sha256(held),original_training_archive_sha256=ARCHIVE_SHA,
        long_conditions=['full_atoms','se3_full_atoms'],sampled_conditions=['facts','sequence'],
        sampling_seeds=[7,17,27],greedy_responses=312,sampling_responses=24,
        generation='All frozen prompts unchanged. Qwen3.5-9B and adapters in FP32 on freecpuQ, greedy, maximum 256 new tokens. Separate three-sample diagnostic on the original base and compact facts/sequence for every pair (temperature 0.7, top_p 0.9, top_k 0). Matched estimates and macro summaries across 3 families, no population interval.')
    freeze(EXP/'protocol.json',protocol)
    OUT.mkdir(exist_ok=True,parents=True)
    archive=OUT/(NAME+'.zip');members=sources_on_disk|{'protocol.json':EXP/'protocol.json'}
    if not archive.exists():
        with ZipFile(archive,'x',ZIP_DEFLATED) as z:
            for k,p in members.items():z.write(p,NAME+'/'+k)
    with ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())=={NAME+'/'+k for k in members}
        for k,p in members.items():assert z.read(NAME+'/'+k)==p.read_bytes()
    freeze(OUT/'packet_receipt.json',dict(file=archive.name,sha256=sha256(archive),bytes=archive.stat().st_size,greedy_expected=312,sampled_expected=24,labels_in_packet=False))
    print(archive,sha256(archive),archive.stat().st_size)


if __name__=='__main__':build()
