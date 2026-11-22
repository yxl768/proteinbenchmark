"""Version the public task verifier without changing frozen scientific assets."""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
from .io import ROOT,load,dump,read_jsonl,write_jsonl,sha256,stamp

BASE=ROOT/'review/release_completion_20261025'
REPLACED={'recompute.py','provenance.json','summary.json','asset_rights.jsonl'}


def frozen_files(source):
    lock=load(source/'manifest.sha256.json')
    actual={p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()}
    if actual!=set(lock)|{'manifest.sha256.json'}:raise ValueError('unknown_or_missing_source_asset')
    for relative,digest in lock.items():
        path=(source/relative).resolve()
        if not path.is_relative_to(source):raise ValueError('source_path_escape:'+relative)
        if sha256(path)!=digest:raise ValueError('source_asset_hash_mismatch:'+relative)
    return lock


def run(source=BASE/'public_exports/tasks_v2',out=BASE/'public_exports/tasks_v3'):
    source=Path(source).resolve();out=Path(out).resolve()
    if not out.is_relative_to(BASE/'public_exports'):raise ValueError('output_outside_public_exports')
    if out.exists():raise ValueError('new_version_requires_new_directory')
    parent_manifest=sha256(source/'manifest.sha256.json');lock=frozen_files(source)
    verifier=ROOT/'conformation_grounding/release_task_recompute.py'
    verifier_sha=sha256(verifier);exporter_sha=sha256(Path(__file__))
    out.mkdir(parents=True)
    for relative,digest in sorted(lock.items()):
        if relative in REPLACED:continue
        target=out/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/relative,target)
        if sha256(target)!=digest:raise ValueError('copied_asset_hash_mismatch:'+relative)
    shutil.copyfile(verifier,out/'recompute.py')
    if sha256(out/'recompute.py')!=verifier_sha:raise ValueError('verifier_copy_hash_mismatch')
    provenance=load(source/'provenance.json')
    provenance.update(created_at_utc=stamp(),public_version='strict_public_tasks_v3',
        parent_public_version='strict_public_tasks_v2',
        previous_parent_manifest_sha256=provenance.get('parent_manifest_sha256'),
        parent_manifest_sha256=parent_manifest,
        verifier_source_sha256=verifier_sha,exporter_source_sha256=exporter_sha,
        verifier_upgrade_scope='Reject nonfinite JSON numbers, duplicate record identities and raw PDB/author-chain identity mismatches; scientific definitions, thresholds, candidates and labels unchanged',
        unchanged_parent_asset_count=len(set(lock)-REPLACED))
    provenance['frozen_source_artifact_fingerprints'].extend([
        {'artifact_name':Path(__file__).name,'sha256':exporter_sha},
        {'artifact_name':verifier.name,'sha256':verifier_sha}])
    dump(out/'provenance.json',provenance)
    summary=load(source/'summary.json')
    summary.update(created_at_utc=stamp(),public_version='strict_public_tasks_v3',
        parent_manifest_sha256=parent_manifest,verifier_source_sha256=verifier_sha,
        scientific_assets_byte_identical_to_parent=True,
        verifier_integrity_checks=['finite_JSON_numbers','unique_pair_and_question_ids','unique_pocket_pair_protocol_ids','raw_PDB_and_author_chain_identity'])
    dump(out/'summary.json',summary)
    rights=[]
    for old in read_jsonl(source/'asset_rights.jsonl'):
        row=dict(old);row.update(sha256=sha256(out/old['path']),lineage_evidence={'provenance.json':sha256(out/'provenance.json')})
        rights.append(row)
    write_jsonl(out/'asset_rights.jsonl',rights)
    for relative,digest in lock.items():
        if relative not in REPLACED and sha256(out/relative)!=digest:raise ValueError('scientific_asset_changed:'+relative)
    if frozen_files(source)!=lock or sha256(source/'manifest.sha256.json')!=parent_manifest:
        raise ValueError('parent_changed_during_versioning')
    dump(out/'manifest.sha256.json',{p.relative_to(out).as_posix():sha256(p) for p in sorted(out.rglob('*')) if p.is_file()})
    frozen_files(out)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=BASE/'public_exports/tasks_v2')
    parser.add_argument('--out',type=Path,default=BASE/'public_exports/tasks_v3')
    args=parser.parse_args();print(run(args.source,args.out))
