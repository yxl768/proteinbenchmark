"""Archive only the independently verified, exact-allowlist public payload."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
from .io import ROOT,load,read_jsonl,dump,sha256,stamp


def archive(staged,isolated,validation,allowlist,destination):
    staged,isolated,validation,allowlist,destination=[Path(x).resolve() for x in (staged,isolated,validation,allowlist,destination)]
    if not destination.is_relative_to(ROOT/'deliverables'):raise ValueError('Archive must be in deliverables')
    if destination.exists():raise ValueError('Never replace an existing archive')
    inventory=read_jsonl(staged/'per_file_rights.jsonl')
    filtering=load(staged/'summary.json');verification=load(isolated/'summary.json');regression=load(validation/'tests.json')
    if not verification['passed'] or not regression['success']:raise ValueError('Verification is incomplete')
    if regression['tests_run']<=0 or any(regression[k] for k in ('failures','errors','skipped')) or regression['protected_files_changed']:
        raise ValueError('Regression evidence is incomplete or contains failures/skips')
    if verification['input_files_changed'] or verification['extra_input_files']:raise ValueError('Verification mutated inputs')
    if not filtering['staged'] or filtering['selected_files']!=filtering['files_classified']:
        raise ValueError('Prepared payload contains unapproved files')
    payload=staged/'payload'
    expected={row['path']:row['sha256'] for row in inventory if row['copy_to_candidate']}
    if len(expected)!=len(inventory):raise ValueError('Duplicate or excluded inventory entry')
    actual={p.relative_to(payload).as_posix():sha256(p) for p in payload.rglob('*') if p.is_file()}
    if actual!=expected:raise ValueError('Staged payload differs from reviewed inventory')
    policy=load(allowlist)
    if {rel:r['sha256'] for rel,r in policy.items()}!=actual:raise ValueError('Release rights allowlist differs from payload')
    if any(r.get('license_expression') not in {'MIT','CC0-1.0','CC-BY-4.0'} or not r.get('lineage_evidence') for r in policy.values()):
        raise ValueError('Public per-file license/lineage inventory incomplete')
    if verification['input_files_verified']!=len(actual):raise ValueError('Isolated verification used another input set')
    actual_tree=hashlib.sha256(json.dumps(actual,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if verification.get('input_tree_sha256')!=actual_tree:raise ValueError('Isolated verification did not verify this payload')
    if {r['name'] for r in verification['runs']}!={'contact','tasks','homology','index'} or any(r['returncode'] for r in verification['runs']):
        raise ValueError('Four required reproduction stages have not passed')
    for rel,digest in verification['outputs_sha256'].items():
        result=(isolated/rel).resolve()
        if not result.is_relative_to(isolated) or sha256(result)!=digest:raise ValueError('Isolated output changed: '+rel)
    tested=regression['tested_sources_sha256']
    if tested.get('conformation_grounding/release_isolated_verify.py')!=verification['verifier_harness_source_sha256']:
        raise ValueError('Isolated harness differs from final regression source')
    if tested.get('conformation_grounding/release_task_recompute.py')!=actual['tasks/recompute.py']:
        raise ValueError('Standalone task verifier differs from final regression source')
    if tested.get('conformation_grounding/verify_public_split.py')!=actual['homology/verify.py']:
        raise ValueError('Standalone homology verifier differs from final regression source')
    for rel,digest in actual.items():
        if rel.startswith('conformation_grounding/') and rel.endswith('.py') and rel!='conformation_grounding/__init__.py':
            if tested.get(rel)!=digest:raise ValueError('Bundled project code differs from final regression: '+rel)
    evidence={'created_at_utc':stamp(),'payload_files':actual,
        'archive_builder_source_sha256':sha256(Path(__file__)),
        'per_file_rights_sha256':sha256(staged/'per_file_rights.jsonl'),
        'reviewed_rights_allowlist_sha256':sha256(allowlist),
        'filter_summary_sha256':sha256(staged/'summary.json'),
        'isolated_verification_summary_sha256':sha256(isolated/'summary.json'),
        'regression_summary_sha256':sha256(validation/'tests.json'),
        'all_four_offline_stages_passed':True,'protected_files_verified':regression['protected_files_verified'],
        'regression_tests':regression['tests_run'],'public_uploads':0,'model_runs':0}
    archive_files={f'payload/{rel}':payload/rel for rel in actual}
    archive_files['per_file_rights.jsonl']=staged/'per_file_rights.jsonl'
    archive_files['reviewed_rights_allowlist.json']=allowlist
    archive_files['filter_summary.json']=staged/'summary.json'
    archive_files['offline_verification_summary.json']=isolated/'summary.json'
    for name in ('contact.json','tasks.json'):
        archive_files['verification/'+name]=isolated/name
    archive_expected={f'payload/{rel}':digest for rel,digest in actual.items()}
    archive_expected.update({'per_file_rights.jsonl':evidence['per_file_rights_sha256'],
        'reviewed_rights_allowlist.json':evidence['reviewed_rights_allowlist_sha256'],
        'filter_summary.json':evidence['filter_summary_sha256'],
        'offline_verification_summary.json':evidence['isolated_verification_summary_sha256'],
        **{'verification/'+name:verification['outputs_sha256'][name] for name in ('contact.json','tasks.json')}})
    evidence['archive_wrapper_rights']={rel:{'sha256':digest,'license_expression':'CC-BY-4.0','scope':'Project-created verification and rights metadata'}
        for rel,digest in archive_expected.items() if not rel.startswith('payload/')}
    evidence['release_manifest_license']='CC-BY-4.0; project-created archive metadata'
    manifest_bytes=(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n').encode('utf8')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for rel,path in sorted(archive_files.items()):
            if not path.resolve().is_relative_to(staged) and path not in (isolated/'summary.json',isolated/'contact.json',isolated/'tasks.json',allowlist):raise ValueError('Archive path escaped')
            z.write(path,rel)
        z.writestr('release_manifest.json',manifest_bytes)
    archive_expected['release_manifest.json']=hashlib.sha256(manifest_bytes).hexdigest()
    with zipfile.ZipFile(destination) as z:
        if len(z.namelist())!=len(set(z.namelist())) or set(z.namelist())!=set(archive_expected):raise ValueError('Archive file set mismatch')
        for name,digest in archive_expected.items():
            with z.open(name) as stream:
                observed=hashlib.file_digest(stream,'sha256').hexdigest()
            if observed!=digest:raise ValueError('Archive byte verification failed: '+name)
    result={'created_at_utc':stamp(),'archive':destination.relative_to(ROOT).as_posix(),
        'archive_sha256':sha256(destination),'archive_bytes':destination.stat().st_size,
        'archive_entries_verified':len(archive_expected),'payload_files':len(actual),
        'exact_allowlist_and_zip_bytes_verified':True,'public_uploads':0,
        'verification':evidence}
    dump(destination.with_suffix('.manifest.json'),result)
    return {k:v for k,v in result.items() if k!='verification'}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('staged','isolated','validation','allowlist','destination'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(archive(a.staged,a.isolated,a.validation,a.allowlist,a.destination))
