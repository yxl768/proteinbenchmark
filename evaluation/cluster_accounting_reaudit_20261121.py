"""Reconcile allocation seconds with Slurm for the strict-transfer, gate and native inference runs."""
from collections import defaultdict
from zipfile import ZipFile
import json
from conformation_grounding.io import ROOT,dump,load,sha256


def run():
    folder=ROOT/'review/strict_transfer_20261121'
    receipt=load(folder/'latest_verified.json');native=load(ROOT/'review/native_idh_core_qa_20261121/latest_verified.json')
    gate=load(ROOT/'review/tocopherol_gate_qa_20261121/latest_verified.json')
    choices=load(ROOT/'review/native_idh_choice_20261122/latest_verified.json')
    assert receipt['complete'] and native['complete'] and gate['complete'] and choices['complete']
    path=ROOT/receipt['source_archive']
    assert sha256(path)==receipt['archive_sha256']
    with ZipFile(path) as z:
        document=json.loads(z.read('results/accounting/sacct-final.json'))
    cols=document['fields'].split('|');records=[]
    assert cols==['JobIDRaw','JobID','State','ElapsedRaw','AllocCPUS','Partition','Account','ExitCode']
    cohorts={'gate':{str(gate['job'])},'native':set(native['shard_jobs'].values()),'native_options':{str(choices['job'])},
             'transfer':set(receipt['generation_job_ids'])}
    known=set.union(*cohorts.values())
    for line in document['rows']:
        if not line.strip():continue
        fields=line.strip().rstrip('|').split('|')
        assert len(fields)==len(cols)
        r=dict(zip(cols,fields))
        raw=r['JobIDRaw']
        if raw not in known:continue
        assert r['Partition']=='freecpuQ' and r['Account']=='free'
        cpu=int(r['AllocCPUS']);sec=int(r['ElapsedRaw'])
        assert cpu>0 and sec>0
        kind,=[k for k,v in cohorts.items() if raw in v]
        r.update(study=kind,core_seconds=cpu*sec,core_hours=cpu*sec/3600)
        records.append(r)
    assert len({r['JobIDRaw'] for r in records})==len(records)==len(known)
    assert all(r['State'].startswith('COMPLETED') and r['ExitCode']=='0:0' for r in records
        if r['study']!='transfer' or r['JobIDRaw'] in {v['job'] for v in receipt['task_completions']})
    totals=defaultdict(int)
    for r in records:totals[r['study']]+=r['core_seconds']
    report=dict(archive_sha256=sha256(path),records=sorted(records,key=lambda r:r['JobIDRaw']),
        allocated_core_hours={k:v/3600 for k,v in totals.items()},gpu_hours=0,
        counting='Include every original allocation and continuation once using numeric JobIDRaw. Earlier timeout and node-failure allocations retain their elapsed time. Wall time per task is distinct from summed allocation core-hours.')
    dump(folder/'cluster_accounting.json',report)
    print('ACCOUNTED',report['allocated_core_hours'],flush=True)


if __name__=='__main__':
    run()
