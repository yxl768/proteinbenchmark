"""Conservative public v2: remove all PotF queries involving inherited6YEB.

The original public candidate remains immutable. Its hashes are verified before
any approved source is copied; additional files are rejected, not relabeled.
"""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import shutil
from .io import ROOT,load,dump,read_jsonl,write_jsonl,sha256,stamp

BASE=ROOT/'review/release_completion_20261025'


def run(source=BASE/'public_exports/tasks',out=BASE/'public_exports/tasks_v2'):
    source=Path(source).resolve();out=Path(out).resolve()
    if out.exists():raise ValueError('new_version_requires_new_directory')
    lock=load(source/'manifest.sha256.json')
    actual={p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()}
    if actual!=set(lock)|{'manifest.sha256.json'}:raise ValueError('unknown_or_missing_source_asset')
    for rel,h in lock.items():
        if sha256(source/rel)!=h:raise ValueError('source_asset_hash_mismatch:'+rel)
    pairs=read_jsonl(source/'pairs.jsonl');questions=read_jsonl(source/'questions.jsonl')
    excluded={p['pair_id'] for p in pairs if p['pair_id'].startswith('literature_PotF_') and any(s['pdb_id']=='6YEB' for s in p['states'].values())}
    removed=[q for q in questions if q['pair_id'] in excluded]
    pairs=[p for p in pairs if p['pair_id'] not in excluded];questions=[q for q in questions if q['pair_id'] not in excluded]
    removed_ids={q['question_id'] for q in removed}
    required={s['path'] for p in pairs for s in p['states'].values()}
    required.update(s['path'] for p in read_jsonl(source/'pocket_candidates.jsonl') for s in p['states'].values())
    out.mkdir(parents=True)
    for rel in sorted(actual):
        if rel in ('manifest.sha256.json','asset_rights.jsonl'):continue
        if rel.startswith('raw/') and rel not in required:continue
        dest=out/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/rel,dest)
    for p in pairs:
        if p['pair_id'].startswith('literature_PotF_'):
            p['selection_scope']='literature_guided_development_extension; prior panel included an inherited anchor; historical exposure retained in joint graph, not independently unexposed sampling'
    write_jsonl(out/'pairs.jsonl',pairs);write_jsonl(out/'questions.jsonl',questions)
    write_jsonl(out/'mapping_witnesses.jsonl',[r for r in read_jsonl(source/'mapping_witnesses.jsonl') if r['question_id'] not in removed_ids])
    provenance=load(source/'provenance.json')
    provenance.update(created_at_utc=stamp(),public_version='strict_public_tasks_v2',parent_manifest_sha256=sha256(source/'manifest.sha256.json'),
        further_excluded_inherited_anchor_questions=len(removed),
        further_exclusion_reason='All PotF combinations involving the original-anchor accession not explicitly named in the selected JBC article are omitted. Literature citations do not erase inherited compilation selection.',
        PotF_remaining_scope='Three named-article-PDB combinations, literature-guided development geometry; retain all prior anchor exposure in the joint graph. No claim of entirely independent source selection or functional salt-bridge formation.')
    provenance['frozen_source_artifact_fingerprints'].append({'artifact_name':Path(__file__).name,'sha256':sha256(Path(__file__))})
    dump(out/'provenance.json',provenance)
    summary=load(source/'summary.json');summary.update(created_at_utc=stamp(),public_version='strict_public_tasks_v2',
        qualified_questions=len(questions),tier_counts=dict(Counter(q['tier'] for q in questions)),
        qualified_pairs=len({q['pair_id'] for q in questions}),all_pairs_including_distance_quarantine=len(pairs),
        raw_CIF_assets=len(required),excluded_inherited_anchor_questions=len(removed),excluded_inherited_anchor_pairs=len(excluded),
        offline_command='python tasks/recompute.py --root tasks --report task_recompute_report.json')
    dump(out/'summary.json',summary)
    rights=[]
    for old in read_jsonl(source/'asset_rights.jsonl'):
        path=out/old['path']
        if not path.is_file():continue
        row=dict(old);row.update(sha256=sha256(path),lineage_evidence={'provenance.json':sha256(out/'provenance.json')})
        rights.append(row)
    write_jsonl(out/'asset_rights.jsonl',rights)
    dump(out/'manifest.sha256.json',{p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file()})
    dump(BASE/'task_public_v2_filter_decision_internal.json',{'created_at_utc':stamp(),'parent_lock_sha256':sha256(source/'manifest.sha256.json'),
        'excluded_pair_ids':sorted(excluded),'excluded_question_ids':sorted(removed_ids),
        'source_script_sha256':sha256(Path(__file__)),'original_public_candidate_unchanged':all(sha256(source/p)==h for p,h in lock.items())})
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,default=BASE/'public_exports/tasks');parser.add_argument('--out',type=Path,default=BASE/'public_exports/tasks_v2')
    args=parser.parse_args();run(args.source,args.out)
