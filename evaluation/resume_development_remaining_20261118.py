"""Preserve transport failure evidence, prefetch original files, resume frozen geometry."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import sys

import requests

from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation.pocket_family_blind_20261115 import freeze

DATA=ROOT/'datasets/development_remaining_20261118'
OUT=ROOT/'review/development_remaining_20261118'
REC=OUT/'transport_recovery'


def main():
    REC.mkdir(parents=True,exist_ok=True)
    audit=DATA/'data_manifest/audit.jsonl'
    rows=read_jsonl(audit)
    failed=[r for r in rows if r['status']=='pipeline_error' and r.get('exception_type') in ['URLError','TimeoutError','SSLError','ConnectionError']]
    assert failed, 'Only a recorded transport failure authorizes this recovery'
    digest=sha256(audit)
    saved=REC/(digest+'.original_audit.jsonl')
    if saved.exists():assert saved.read_bytes()==audit.read_bytes()
    else:saved.write_bytes(audit.read_bytes())
    freeze(REC/'protocol.json',dict(
        purpose='Recover transport errors before completing the unchanged frozen source queue. Keep the original audit byte-for-byte; remove only transport-error rows from the mutable in-progress audit so they can be retried.',
        source_sha256=sha256(DATA/'source.jsonl'), original_audit_sha256=digest,
        geometry_runner_sha256=sha256(ROOT/'conformation_grounding/release_contact_expansion.py'),
        model_calls=0, thresholds_changed=False))
    queue=read_jsonl(DATA/'source.jsonl')
    ids=sorted({r['pdb_'+s] for r in queue for s in 'AB'})
    def download(pdb):
        path=DATA/'structures/raw'/(pdb+'.cif');meta=path.with_suffix('.cif.source.json')
        url='https://files.rcsb.org/download/'+pdb+'.cif'
        if path.exists() and meta.exists():
            assert sha256(path)==load(meta)['sha256']
            return dict(pdb=pdb,status='cached',sha256=sha256(path))
        response=requests.get(url,timeout=90);response.raise_for_status()
        body=response.content
        assert body.lstrip().startswith(b'data_')
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix('.recovery.part');temporary.write_bytes(body);temporary.replace(path)
        dump(meta,dict(url=url,resolved_url=response.url,retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
            sha256=hashlib.sha256(body).hexdigest(),bytes=len(body),transport='requests TLS-verified recovery, original public RCSB mmCIF URL'))
        return dict(pdb=pdb,status='downloaded',sha256=sha256(path),bytes=len(body))
    downloads=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,item in enumerate(pool.map(download,ids),1):
            downloads.append(item)
            if i%20==0:print('RECOVERY_DOWNLOAD',i,'/',len(ids),flush=True)
    dump(REC/'downloads.json',downloads)
    assert sha256(audit)==digest,'Concurrent audit change'
    write_jsonl(audit,[r for r in rows if r not in failed])
    dump(REC/'resume_receipt.json',dict(original_audit_sha256=digest,
        original_audit=saved.relative_to(ROOT).as_posix(),transport_rows_retried=failed,
        resumed_audit_sha256=sha256(audit),downloaded_files=sum(r['status']=='downloaded' for r in downloads),
        all_frozen_candidate_files_available=True))
    subprocess.run([sys.executable,'-m','conformation_grounding.release_contact_expansion',
        '--network','--target','41','--direct-candidates',str(DATA/'source.jsonl'),
        '--output-root',str(DATA),'--pair-prefix','dev18remain','--prefetch','6'],check=True)
    current=read_jsonl(audit)
    assert not any(r['status']=='pipeline_error' for r in current)
    summary=dict(qualification=load(OUT/'qualification.json'),geometry=load(DATA/'summary.json'),
        admission_pending=True,training_updates=0,model_generations=0,
        transport_recovery_receipt_sha256=sha256(REC/'resume_receipt.json'))
    dump(OUT/'screen_summary.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
