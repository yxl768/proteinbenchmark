"""Build an immutable, metadata-only repair plus a one-file HPC installer."""
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from .io import ROOT, dump, sha256, stamp
from .paper_protocol import verify_plan
from .extension_runner_20261027 import verify

OLD = ROOT/'deliverables/formal_coordinates_20261027_v2.zip'
OUT = ROOT/'deliverables/formal_coordinates_20261029_v3'
REVIEW = ROOT/'review/extension_repair_20261029'
OLD_SHA = '02e7e9b04eb66618f3cb67f22b2e40331216c3a99d64b98909d4cd0459f7a9b4'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def zip_bytes(members):
    stream=io.BytesIO()
    with ZipFile(stream,'w',ZIP_DEFLATED) as z:
        for name,data in sorted(members.items()): z.writestr(name,data)
    return stream.getvalue()


def main():
    verify_plan(ROOT/'experiments/paper_core_v2_20261026')
    if OUT.exists(): raise ValueError('Immutable repair package already exists')
    if sha256(OLD)!=OLD_SHA: raise ValueError('Frozen v2 archive differs')
    with ZipFile(OLD) as z: original={name:z.read(name) for name in z.namelist()}
    members=dict(original)
    name='conformation_grounding/extension_runner_20261027.py'
    source=members[name].decode('utf-8')
    old="'device_map': {str(k): str(v) for k,v in backend.model.hf_device_map.items()}"
    if source.count(old)!=1: raise ValueError('Unexpected old runner source')
    source=source.replace(old,'**device_metadata(backend.model)')
    source=source.replace('from .week3 import verify_checkpoint, token_count',
        'from .week3 import verify_checkpoint, token_count\nfrom .device_audit_20261029 import device_metadata')
    members[name]=source.encode('utf-8')
    for name,local in {
        'conformation_grounding/device_audit_20261029.py':'conformation_grounding/device_audit_20261029.py',
        'extension_budget_check_20261027.py':'cluster/extension_budget_check_20261027.py',
        'formal_coordinates_20261029.sbatch':'cluster/formal_coordinates_20261029.sbatch',
    }.items():
        members[name]=(ROOT/local).read_bytes().replace(b'\r\n',b'\n')
    spec=json.loads(original['packet.lock.json'])
    spec['created_at_utc']=stamp()
    spec['repair']={'parent_archive_sha256':OLD_SHA,'parent_packet_lock_sha256':digest(original['packet.lock.json']),
        'failed_job_id':'20447425','failed_GPU_seconds':272,'reason':'Optional hf_device_map missing during runtime metadata logging',
        'inference_changed':False,'request_bytes_changed':False}
    spec['resource_policy']['failed_extension_GPU_seconds']=272
    spec['resource_policy']['available_GPU_seconds']=32613
    spec['files']={name:digest(data) for name,data in members.items() if name!='packet.lock.json'}
    members['packet.lock.json']=(json.dumps(spec,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    changed=[name for name in original if original[name]!=members[name]]
    if set(changed)!={'packet.lock.json','conformation_grounding/extension_runner_20261027.py'}:
        raise ValueError('Unexpected mutation of frozen packet')
    OUT.mkdir()
    for name,data in members.items():
        p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    verify(OUT)
    archive=OUT.with_suffix('.zip');archive.write_bytes(zip_bytes(members))
    overlay={name:data for name,data in members.items() if name not in original or original[name]!=data}
    payload=zip_bytes(overlay)
    template=(ROOT/'cluster/repair_formal_installer_template_20261029.py').read_text(encoding='utf-8')
    installer=template.replace('__LOCK_SHA__',digest(members['packet.lock.json'])).replace('__OVERLAY_SHA__',digest(payload)).replace('__OVERLAY_B64__',base64.b64encode(payload).decode('ascii'))
    installer_path=ROOT/'deliverables/repair_formal_20261029.py'
    installer_path.write_text(installer,encoding='utf-8',newline='\n')
    report={'packet':str(OUT),'archive_sha256':sha256(archive),'archive_bytes':archive.stat().st_size,
        'packet_lock_sha256':digest(members['packet.lock.json']),'installer_sha256':sha256(installer_path),
        'installer_bytes':installer_path.stat().st_size,'changed_existing_members':changed,
        'new_members':sorted(set(members)-set(original)),'requests_byte_identical':members['requests.jsonl']==original['requests.jsonl'],
        'checkpoint_manifest_byte_identical':members['checkpoint_expected.json']==original['checkpoint_expected.json'],
        'frozen_generation_limits_preserved':all(spec[k]==json.loads(original['packet.lock.json'])[k] for k in ('max_input_tokens','max_new_tokens','thinking','runs','source_plan_sha256')),
        'old_archive_unchanged':sha256(OLD)==OLD_SHA,'paid_API_USD':0,'failed_job_GPU_seconds':272,
        'total_authorized_GPU_seconds':50328,'used_GPU_seconds':17715,'remaining_GPU_seconds':32613,
        'repair_job_hard_cap_GPU_seconds':23100,'remaining_after_reservation_GPU_seconds':9513,
        'remote_execution_verified':False,'submitted':False}
    dump(REVIEW/'packet_audit.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
