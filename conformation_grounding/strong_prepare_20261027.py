"""Freeze stronger-model cohorts and official file identities before inference."""
import hashlib
import json
import shutil
import urllib.request
from zipfile import ZipFile, ZIP_DEFLATED
from .io import ROOT,load,dump,read_jsonl,write_jsonl,sha256,stamp
from .paper_protocol import verify_plan
from .extension_runner_20261027 import verify


def main():
    source=ROOT/'experiments/paper_core_v2_20261026';verify_plan(source)
    out=ROOT/'deliverables/strong_evaluation_20261027'
    if out.exists():raise ValueError('Immutable packet exists')
    manifest=load(ROOT/'resources/extension_discovery_20261008/Qwen_Qwen3.5-27B.json')
    checkpoint={}; cache=ROOT/'review/extension_20261027/strong_official_metadata';cache.mkdir(parents=True,exist_ok=True)
    for row in manifest['siblings']:
        name=row['rfilename']
        if name=='.gitattributes':continue
        if row.get('lfs'):digest=row['lfs']['sha256']
        else:
            path=cache/name
            if path.exists():data=path.read_bytes()
            elif (ROOT/'resources/qwen35_27b_20261027'/name).exists():
                data=(ROOT/'resources/qwen35_27b_20261027'/name).read_bytes()
            else:
                url=f"https://huggingface.co/{manifest['id']}/resolve/{manifest['sha']}/{name}"
                for attempt in range(3):
                    try:
                        with urllib.request.urlopen(url,timeout=120) as response:data=response.read()
                        break
                    except Exception:
                        if attempt==2:raise
            blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            if len(data)!=row['size'] or blob!=row['blobId']:raise ValueError('Official metadata Git blob mismatch')
            if not path.exists():path.write_bytes(data)
            digest=hashlib.sha256(data).hexdigest()
        checkpoint[name]={'bytes':row['size'],'sha256':digest}
    cohorts=load(source/'cohorts.json');rows=[]
    allrows=read_jsonl(source/'contact_requests.jsonl')
    dev=set(cohorts['main_development']['diagnostic_question_ids']);held=set(cohorts['main_heldout']['diagnostic_question_ids'])
    for r in allrows:
        if r['pool']=='main_development' and r['question_id'] in dev:rows.append(r)
        elif r['pool']=='main_heldout' and r['question_id'] in held and r['condition']=='coordinates':rows.append(r)
    out.mkdir(parents=True);write_jsonl(out/'requests.jsonl',rows)
    dump(out/'checkpoint_expected.json',{'files':checkpoint,'repo_id':manifest['id'],'revision':manifest['sha'],
        'identity_basis':'Pinned official LFS SHA256 and independently checked Git blobs; download completion verified separately'})
    (out/'conformation_grounding').mkdir()
    for name in ('__init__.py','extension_runner_20261027.py','device_audit_20261029.py','week3.py','run.py','io.py','baselines.py','prompts.py','tool_backend.py'):
        shutil.copyfile(ROOT/'conformation_grounding'/name,out/'conformation_grounding'/name)
    def run(pool):
        subset=[r for r in rows if r['pool']==pool]
        return {'pool':pool,'conditions':sorted({r['condition'] for r in subset}),'cohort':'diagnostic',
            'request_ids':[r['request_id'] for r in subset],'checkpoint_manifest':'checkpoint_expected.json'}
    spec={'schema':'strong_portable_extension_v1','created_at_utc':stamp(),'source_plan_sha256':sha256(source/'experiment.lock.json'),
        'max_input_tokens':4096,'max_new_tokens':512,'thinking':False,'evaluator_labels_in_packet':False,
        'runs':{'qwen35_27b_development_diagnostic':run('main_development'),
                'qwen35_27b_heldout_diagnostic':run('main_heldout')},
        'resource_policy':{'paid_API_cap_USD':0,'total_GPU_cap_hours':13.98,
             'requires_actual_development_cost_profile_before_heldout_submission':True},
        'scope':'Heldout diagnostic is the original frozen 32-pair/64-question diagnostic cohort; not the full 223-pair primary table.',
        'files':{p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file()}}
    dump(out/'packet.lock.json',spec)
    verify(out)
    for r in rows:
        if hashlib.sha256(r['prompt'].encode()).hexdigest()!=r['prompt_sha256']:raise ValueError('Prompt changed')
    archive=out.with_suffix('.zip')
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(out).as_posix())
    report={'archive_sha256':sha256(archive),'bytes':archive.stat().st_size,'packet_lock_sha256':sha256(out/'packet.lock.json'),
        'run_requests':{name:len(r['request_ids']) for name,r in spec['runs'].items()},'inference_completed':False,
        'checkpoint_bytes':sum(r['bytes'] for r in checkpoint.values())}
    dump(archive.with_suffix('.manifest.json'),report);print(json.dumps(report))


if __name__=='__main__':main()
