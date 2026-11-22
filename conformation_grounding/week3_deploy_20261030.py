"""Build the small offline installer from verified Week 3 development packets."""
import ast
import base64
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from .io import ROOT, dump, load, sha256, stamp


def build():
    template = ROOT/'cluster/week3_deploy_template_20261030.py'
    packets = {}
    summary = {}
    for track in ('native', 'strong'):
        name = 'week3_'+track+'_20261029'
        archive = ROOT/'deliverables'/(name+'.zip')
        manifest = load(archive.with_suffix('.manifest.json'))
        if sha256(archive) != manifest['archive_sha256'] or archive.stat().st_size != manifest['bytes']:
            raise ValueError('Packet archive differs from its manifest: '+track)
        with ZipFile(archive) as source:
            names = source.namelist()
            if len(names) != len(set(names)):
                raise ValueError('Duplicate packet member')
            lock_bytes = source.read('packet.lock.json')
            if hashlib.sha256(lock_bytes).hexdigest() != manifest['packet_lock_sha256']:
                raise ValueError('Packet lock differs')
            lock = json.loads(lock_bytes)
            if set(names) != set(lock['files']) | {'packet.lock.json'}:
                raise ValueError('Packet inventory differs')
            for rel, expected in lock['files'].items():
                if hashlib.sha256(source.read(rel)).hexdigest() != expected:
                    raise ValueError('Packet file changed: '+rel)
            if lock.get('evaluator_labels_in_packet') is not False:
                raise ValueError('Packet must explicitly exclude evaluator labels')
        packets[track] = {
            'directory': name,
            'module': 'conformation_grounding.'+name,
            'sbatch': name+'.sbatch',
            'archive_sha256': manifest['archive_sha256'],
            'packet_lock_sha256': manifest['packet_lock_sha256'],
            'payload': base64.b64encode(archive.read_bytes()).decode('ascii'),
        }
        summary[track] = {k:v for k,v in packets[track].items() if k != 'payload'}
    source = template.read_text(encoding='utf-8')
    marker = 'PACKETS = {}  # Filled by the local builder with pinned payloads and hashes.'
    if source.count(marker) != 1:
        raise ValueError('Deployment template marker changed')
    source = source.replace(marker, 'PACKETS = '+repr(packets))
    ast.parse(source, feature_version=(3, 11))
    output = ROOT/'deliverables/deploy_week3_20261030.py'
    if output.exists():
        raise ValueError('Installer already exists; preserve released payload and use a new version')
    output.write_text(source, encoding='utf-8', newline='\n')
    report = {'schema':'week3_deployment_installer_v1','created_at_utc':stamp(),
              'bytes':output.stat().st_size,'sha256':sha256(output),
              'template_sha256':sha256(template),'packets':summary,
              'default_action':'CPU staging only; GPU profile is a separate mode',
              'GPU_submitted_by_local_build':False,'all_week3_tasks_completed':False}
    dump(output.with_suffix('.manifest.json'), report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    build()
