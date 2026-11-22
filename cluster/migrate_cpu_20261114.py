"""Move only unfinished inference to measured faster free CPU nodes.

No scientific runner, frozen request, model parameter, or score is changed.
New jobs depend on the old attempts ending; receipts are saved before cancellation.
"""
import hashlib,json,shlex,subprocess
from pathlib import Path
from datetime import datetime,timezone

HOME=Path.home()
OUT=HOME/'remaining_monitor_20261113'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x)+'\n');tmp.replace(p)
def queue(job):
    r=subprocess.run(['squeue','-h','-j',job,'-o','%i|%T|%N'],capture_output=True,text=True,check=True)
    return r.stdout.strip()
def submit(root,runner,node,old,name,log):
    args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal',
        '--nodes=1','--ntasks=1','--cpus-per-task=32','--mem=96G','--time=06:00:00',
        '--array=0','--signal=USR1@60','--nodelist='+node,'--dependency=afterany:'+old,
        '--job-name='+name,'--chdir='+str(root),'--output='+str(root/log),
        '--wrap='+shlex.join([str(HOME/'proteinvlm_smoke/.venv/bin/python'),'-B',str(runner),'run'])]
    reply=subprocess.check_output(args,text=True).strip()
    assert reply.split(';')[0].isdecimal()
    return dict(job=reply,command=args,expected_gpu_seconds=0,previous_attempt=old,
        node=node,submitter_sha256=sha(Path(__file__)),time_utc=datetime.now(timezone.utc).isoformat(),
        reason='Execution-time-only CPU relocation; all previous evidence retained; no response-content selection.')

def main():
    receipt_path=OUT/'cpu_migration_20261114.json'
    assert not receipt_path.exists(),'Already migrated; inspect saved receipt before any retry'
    record=dict(time_utc=datetime.now(timezone.utc).isoformat(),pocket=None,e6=None)
    source=HOME/'pocket_qa_chunked_v2_20261114'
    for shard in (1,2):
        p=source/'results'/str(shard)
        assert read(p/'status.json')['status']=='completed'
        assert read(p/'completion.json')['actual_files']==6
        assert read(p/'prefill_validation.json')['passed']
    old='20546454';s=read(source/'results/0/status.json')
    if s['status']!='completed':
        assert s['job']==old and queue(old),'Expected pocket attempt is not active'
        target=HOME/'pocket_qa_chunked_v2_migrate_20261114'
        assert not target.exists(),'Separate migration directory already exists'
        target.mkdir()
        for name in ('runner.py','requests.jsonl','protocol.json','packet.lock.json','base.lock.json','amendment.json'):
            (target/name).write_bytes((source/name).read_bytes())
        assert sha(target/'runner.py')=='ed53592c3896700364dd86d931ed36f7b94511eebda65c15c0a2247715d1c333'
        for name,key in (('requests.jsonl','requests_sha256'),('protocol.json','protocol_sha256')):
            assert sha(target/name)==read(target/'amendment.json')[key]
        r=submit(target,target/'runner.py','node0878',old,'pb_pocket_chunked_v2_20261114','slurm.%A_%a.log')
        r.update(source_directory=str(source),old_status=s,old_completed_responses=len(list((source/'results/0/responses').glob('*.json'))),
            selection='Shards1,2 from original v2; entire shard0 from this migration. Old shard0 is retained as a discarded operational attempt.',
            runner_sha256=sha(target/'runner.py'),amendment_sha256=sha(target/'amendment.json'))
        save(target/'submission.json',r);record['pocket']=r;save(receipt_path,record)
        subprocess.run(['scancel',old],check=True)
        r['cancellation_requested']=True;save(receipt_path,record)
        print('POCKET_MIGRATION_SUBMITTED',r['job'],flush=True)
    base=HOME/'e6_four_arms_20261111';p=base/'results/single_state'
    for arm in ('paired','paired_plus_invariance','paired_plus_evidence'):
        assert read(base/'results'/arm/'status.json')['status']=='completed'
    old='20546370';s=read(p/'status.json')
    if s['status']!='completed':
        assert s['job']==old and queue(old),'Expected E6 attempt is not active'
        oldreceipt=read(base/'continuation_submission.json');assert oldreceipt['job'].split(';')[0]==old
        runner=base/'e6_continue_20261113.py'
        assert sha(runner)=='6cad2ceb77b53516fde3d2040e5a00a8ae44ce54ef45df58717fd849951b874a'
        assert sha(base/'continuation_protocol.json')=='12bcb2eaf51771ab5397472f8fd880e7e3f01e072e3dd7e9d8082b69d770ba08'
        trained=read(p/'seed_27/trained.json');assert trained['updates']==64
        assert trained['checkpoint_sha256']=='82d5ee2f9208281256494cc54d633330393def368d47c7aad36cc8518449625b'
        checkpoint=p/'seed_27/adapter.pt'
        assert sha(checkpoint)==trained['checkpoint_sha256']
        save(base/'submission_history/continuation_20546370.json',oldreceipt)
        r=submit(base,runner,'node0885',old,'pb_e6_continue_20261113','continuation.%A_%a.log')
        r.update(original_job=read(base/'submission.json')['job'].split(';')[0],protocol_sha256=sha(base/'continuation_protocol.json'),
            old_status=s,existing_seed27_responses=len(list((p/'seed_27/responses').glob('*.json'))),
            selection='Reuse every verified existing response; load the final unchanged adapter; evaluate only missing requests.')
        save(base/'continuation_submission.json',r);record['e6']=r;save(receipt_path,record)
        subprocess.run(['scancel',old],check=True)
        r['cancellation_requested']=True;save(receipt_path,record)
        print('E6_MIGRATION_SUBMITTED',r['job'],flush=True)
    save(receipt_path,record)
    print('MIGRATION_RECEIPT',sha(receipt_path),flush=True)

if __name__=='__main__':main()
