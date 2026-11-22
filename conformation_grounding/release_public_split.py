"""License-aware graph export retaining anonymous external exposure constraints."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from .io import ROOT,dump,load,read_jsonl,sha256,stamp,write_jsonl
from .release_domain_reaudit import OUT as REAUDIT
from .release_joint_split import verify_lock
from .verify_public_split import verify_records

RIGHTS=ROOT/'review/release_completion_20261025/rights'
ECOD_RIGHTS=ROOT/'review/release_completion_20261025/rights_ecod_r1_supplement'
ALLOWED={'CryptoBench','PDB_direct','primary_literature_RCSB','literature_gate_supplement','curated_HIV_protease'}
GRAPH_FIELDS=('partition_exposed','historical_split','homology_component_id','dependency_group_id',
    'component_contains_exposed','component_version_equivalence_unresolved','recommended_partition',
    'partition_reasons','evaluation_authorized','both_states_annotated')
PUBLIC_FIELDS=('member_id','dataset_root','pair_id','member_kind','source','source_groups','references','pdb_ids',
    'sequence_group_ids','identity_key','raw_question_count','question_eligibility','strict_question_ids',
    'source_status_counts','model_exposure_status','parent_member_id','public_pair_id','identity_audit_status')


def token(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def allowed_domain(key):
    kind,version,_=key
    return ((kind=='ECOD_OFFICIAL_H' and version=='v295.2') or
            (kind=='SCOP' and version=='2.08-stable') or
            (kind=='CATH' and version in ('v4_3_0','putative')))


def write_rights_notices(out):
    """Use exact-r1 evidence while keeping internal audit paths out of links."""
    verify_lock(ECOD_RIGHTS/'supplement.lock.json',ECOD_RIGHTS)
    for name in ('LICENSE.code','LICENSE.data','LICENSE_SCOPE.md'):
        shutil.copy2(RIGHTS/name,out/name)
    shutil.copy2(ECOD_RIGHTS/'THIRD_PARTY_NOTICES.md',out/'THIRD_PARTY_NOTICES.md')
    source=load(ECOD_RIGHTS/'ecod_r1_rights.json')
    fields=('status','verified_at_utc','asset','license_expression','license_url','record_url','doi','version',
        'creators','transformation','scope')
    report={k:source[k] for k in fields}
    report['actual_upstream_files']=[{k:v for k,v in r.items() if k!='workspace_path'} for r in source['actual_upstream_files']]
    report.update({'source_supplement_lock_sha256':sha256(ECOD_RIGHTS/'supplement.lock.json'),
        'source_rights_report_sha256':sha256(ECOD_RIGHTS/'ecod_r1_rights.json'),
        'internal_evidence_files_not_bundled':source['evidence'],
        'upstream_complete_files_bundled':False,
        'path_scope':'The internal evidence keys are audit identifiers, not local files in this graph. Recover official upstream files using their source_url and verify the recorded hashes. Selected domain rows are bundled separately.'})
    dump(out/'ecod_r1_rights.json',report)


def sanitize(members,edges):
    restricted={r['member_id'] for r in members if r['source'] not in ALLOWED}
    # This structure entered the old PotF candidate list through the inherited
    # ProMiSE anchor; the verified JBC source does not independently name it.
    restricted|={r['member_id'] for r in members if r['source']=='literature_gate_supplement' and '6YEB' in r['pdb_ids']}
    # A derived re-use must not evade an excluded upstream pair's lineage.
    restricted_pairs={tuple(map(tuple,r['identity_key'])) for r in members if r['member_id'] in restricted}
    restricted|={r['member_id'] for r in members if tuple(map(tuple,r['identity_key'])) in restricted_pairs}
    mapping={r['member_id']:('external_'+token(r['member_id'])[:24] if r['member_id'] in restricted else r['member_id']) for r in members}
    unresolved={r['homology_component_id'] for r in members if r.get('domain_source_unresolved')}
    public=[];external=[]
    for r in members:
        n={k:r[k] for k in GRAPH_FIELDS};n['member_id']=mapping[r['member_id']]
        n['component_official_mapping_unresolved']=r['homology_component_id'] in unresolved
        if r['member_id'] in restricted:
            n['record_kind']='anonymous_external_partition_constraint'
            n['has_completed_model_evidence']=bool(r['model_exposure'])
            external.append(n)
        else:
            n.update({k:r[k] for k in PUBLIC_FIELDS if k in r})
            n['domain_keys']=[k for k in r['domain_keys'] if allowed_domain(k)]
            n['withheld_domain_key_constraints']=[token(k) for k in r['domain_keys'] if not allowed_domain(k)]
            n['model_exposure_kinds']=[x['kind'] for x in r['model_exposure']]
            public.append(n)
    output=[]
    for r in edges:
        e={'a':mapping[r['a']],'b':mapping[r['b']],'reason':r['reason'],
            'dependency':r['reason'] in ('exact_sequence','shared_PDB','source_group')}
        hidden=r['a'] in restricted or r['b'] in restricted
        licensed=r['reason']!='domain' or allowed_domain(r['value'])
        if hidden or not licensed:
            e['evidence_sha256']=token({'reason':r['reason'],'value':r['value']})
            e['evidence_scope']='Project audit constraint; upstream selection/annotation payload withheld'
        else:e['value']=r['value']
        output.append(e)
    verify_records(public+external,output)
    return public,external,output,restricted,mapping


def main():
    p=argparse.ArgumentParser();p.add_argument('--joint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();joint=a.joint.resolve();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'review') or out==ROOT/'review':raise ValueError('Output must be a review child')
    if out.exists() and any(out.iterdir()):raise ValueError('Use a fresh public export directory')
    verify_lock(joint/'joint.lock.json',joint)
    members=read_jsonl(joint/'members.jsonl');edges=read_jsonl(joint/'edges.jsonl')
    public,external,clean_edges,restricted,mapping=sanitize(members,edges)
    version_constraints=[]
    for row in read_jsonl(joint/'version_conflicts.jsonl'):
        record={'member_ids':[mapping[x] for x in row['member_ids']],
            'homology_component_ids':row['homology_component_ids'],'status':row['status']}
        key=(row['type'],row['unversioned_id'],row['versions'])
        if all(allowed_domain((row['type'],v,row['unversioned_id'])) for v in row['versions']):
            record.update({k:row[k] for k in ('type','unversioned_id','versions')})
        else:record['annotation_constraint_sha256']=token(key)
        version_constraints.append(record)
    verification=verify_records(public+external,clean_edges,version_constraints)
    out.mkdir(parents=True,exist_ok=True)
    write_jsonl(out/'members.jsonl',public);write_jsonl(out/'external_constraints.jsonl',external)
    write_jsonl(out/'edges.jsonl',clean_edges)
    write_jsonl(out/'version_constraints.jsonl',version_constraints)
    assembly_mapping=[r for r in read_jsonl(joint/'assembly_member_mapping.jsonl') if r['member_id'] not in restricted]
    write_jsonl(out/'assembly_member_mapping.jsonl',assembly_mapping)
    write_jsonl(out/'assembly_identity_audit.jsonl',[r for r in read_jsonl(joint/'assembly_identity_audit.jsonl') if r['member_id'] not in restricted])
    # No question or structure pair from excluded compilation enters this export.
    fields=('question_id','source_question_id','member_id','task','status','tier','source_eligibility_status',
        'homology_component_id','dependency_group_id','recommended_partition','evaluation_authorized','formal_test_evaluation_authorized')
    questions=[{k:q[k] for k in fields if k in q} for q in read_jsonl(joint/'question_dependencies.jsonl') if q['member_id'] not in restricted]
    write_jsonl(out/'question_dependencies.jsonl',questions)
    public_pdbs={ref['pdb'] for r in public for ref in r['references']}
    # Official CC BY domains are selected by public PDB, never the hidden pair mapping.
    domains={}
    for path in [REAUDIT/'official_selected_domains.jsonl',joint/'official_domain_extract.jsonl']:
        for row in read_jsonl(path):
            if row['pdb'].upper() in public_pdbs:domains[row['ecod_domain_id']]=row
    write_jsonl(out/'official_ECOD_v295_2_r1_domains.jsonl',[domains[k] for k in sorted(domains)])
    # URL/hash recovery records only; raw mixed snapshots, SCOP2B and erroneous ECOD lineages are omitted.
    recovery=[]
    old=read_jsonl(REAUDIT/'instance_reconciliation.jsonl')
    new=read_jsonl(joint/'corrected_instances.jsonl')
    by_instance={(r['pdb'],r['label_chain']):r for r in old+new}
    refs={(r['pdb'],r['label_chain']) for row in public for r in row['references']}
    for pdb,chain in sorted(refs):
        r=by_instance.get((pdb,chain))
        if not r:raise ValueError('Public annotation provenance absent: '+pdb+':'+chain)
        recovery.append({'pdb':pdb,'label_chain':chain,'auth_chain':r['auth_chain'],
            'url':f'https://data.rcsb.org/rest/v1/core/polymer_entity_instance/{pdb}/{chain}',
            'sha256':r['source_sha256'],'raw_cache_bundled':False,
            'corrected_domain_keys':[k for k in r['corrected_domain_keys'] if allowed_domain(k)]})
    write_jsonl(out/'annotation_recovery.jsonl',recovery)
    # Global summaries contain no restricted source group, PDB pair or local pair identifier.
    exposed=[r for r in members if r['partition_exposed']]
    dump(out/'historical_exposure_summary.json',{
        'sequence_sha256':sorted({s for r in exposed for s in r['sequence_group_ids']}),
        'licensed_domain_keys':sorted({tuple(k) for r in exposed for k in r['domain_keys'] if allowed_domain(k)}),
        'unlicensed_key_constraint_hashes':sorted({token(k) for r in exposed for k in r['domain_keys'] if not allowed_domain(k)}),
        'scope':'Global conservative exposure blockers; no source pair mapping; not pretraining decontamination'})
    write_rights_notices(out)
    for name in ('CryptoBench_DATA_LICENSE_MIT.txt','CC-BY-4.0.txt','CC0-1.0.txt'):
        (out/'licenses').mkdir(exist_ok=True);shutil.copy2(RIGHTS/'licenses'/name,out/'licenses'/name)
    shutil.copy2(ROOT/'conformation_grounding/verify_public_split.py',out/'verify.py')
    summary={'created_at_utc':stamp(),'public_members':len(public),'anonymous_external_constraints':len(external),
        'public_member_sources':dict(Counter(r['source'] for r in public)),
        'public_partitions':dict(Counter(r['recommended_partition'] for r in public)),
        'public_heldout_components':len({r['homology_component_id'] for r in public if r['recommended_partition']=='heldout_candidate_not_authorized'}),
        'public_question_dependency_records':len(questions),'official_ECOD_domains':len(domains),
        'mixed_RCSB_cache_bundled':False,'ProMiSE_pair_selections_bundled':False,'model_calls':0,
        'internal_joint_lock_sha256':sha256(joint/'joint.lock.json'),'verification':verification}
    dump(out/'summary.json',summary)
    dump(out/'provenance.json',{'internal_joint_lock_sha256':sha256(joint/'joint.lock.json'),
        'ECOD_reaudit_lock_sha256':sha256(REAUDIT/'reaudit.lock.json'),
        'rights_resolution_sha256':sha256(RIGHTS/'source_rights_resolution.json'),
        'exact_ECOD_r1_rights_supplement_sha256':sha256(ECOD_RIGHTS/'supplement.lock.json'),
        'exact_ECOD_r1_rights_local_path':'ecod_r1_rights.json',
        'owner_authorization_sha256':sha256(RIGHTS/'owner_authorization.json'),
        'selection':'Public source allowlist plus exact excluded-pair propagation; inherited PotF 6YEB selections excluded; all external graph nodes retained anonymously',
        'upstream_rights':{'CryptoBench':'MIT, original notice included','PDB':'CC0-1.0',
            'ECOD_v295.2-r1':'CC-BY-4.0 https://doi.org/10.5281/zenodo.23041269',
            'CATH':'CC-BY-4.0 https://www.cathdb.info/wiki/doku/?id=start',
            'SCOPe_2.08-stable':'CC-BY-4.0 https://doi.org/10.5281/zenodo.5829561'},
        'no_relicense_of_third_party_data':True,'external_uploads':0})
    (out/'README.md').write_text('''# Public split graph and historical exposure constraints

This graph accompanies the quality-qualified release index; a partition alone does not make a question eligible. Historical train/development roles and literature-selected development panels remain exposed. Deterministic data curation does not constitute a model run. Held-out candidates remain unscored and are not an evaluation result or a pretraining-contamination guarantee.

Run `python verify.py .` inside this directory, with Python 3.10+ and no third-party packages or network. The independent DFS verifies both homology and statistical-dependency components, every graph endpoint, historical exposure paths and file checksums. It checks the published audit constraints; it cannot reconstruct deliberately omitted upstream selections or prove that unrecorded model use never occurred.

`members.jsonl` contains licensed public members. `external_constraints.jsonl` preserves anonymous nodes from excluded compilations, with historical exposure and graph membership but no PDB pair, local pair ID, source group or question. Dropping these nodes before partitioning would incorrectly erase contamination evidence. Edges touching them carry audit constraint hashes instead of upstream selection values. Homology-only edges never become statistical-dependency edges.

`historical_exposure_summary.json` supplies global sequence hashes and licensed domain keys, without hidden pair mappings. `annotation_recovery.jsonl` contains public-instance URLs and source hashes, not mixed RCSB snapshots. An upstream refresh may change a hash and must be treated as a new annotation version. SCOP2B payloads are not redistributed. CATH putative and v4_3_0 identifiers remain different versions; unresolved equivalence is not assumed.

`version_constraints.jsonl` preserves unresolved cross-version links separately from proven same-version homology edges. The verifier follows potential version bridges from every exposed component, including transitive bridges, and rejects held-out use along those paths without falsely merging the components. `assembly_member_mapping.jsonl` and `assembly_identity_audit.jsonl` identify explicit assembly-interface derivatives: their actual chain labels differ from the historical intrachain contact target, while independent full deposited chemical sequences match. Their parent exposure and shared-structure dependence are retained; these nodes do not add independent proteins.

The ECOD domain table is a selected, otherwise verbatim transformation of the author distribution **v295.2-r1**, DOI https://doi.org/10.5281/zenodo.23041269, by Schaeffer, Roy, Guo, Cong, Medvedev and Grishin, licensed CC BY 4.0. It uses official canonical H identifiers (first two f_id components), replacing demonstrably inconsistent RCSB convenience lineages by exact ECOD domain/PDB/author-chain matching. The upstream gzip SHA256 is 571cda184b082f25a041f1d56c3bd1540966c3688826a22b32413819f71cdada. It is **not** silently replaced by revision r2. CATH and SCOPe extraction/aggregation and all additional rights notices are described in THIRD_PARTY_NOTICES.md.

No ProMiSE source pair selection, upstream code or inherited labels are bundled. Full internal provenance is retained separately. Source exclusions do not remove their exposure constraints. Geometry quality, task semantics, protein/family-clustered statistical inference, and sample-size limitations must be assessed in the accompanying release reports.
''',encoding='utf8')
    assets=[]
    for f in sorted(out.rglob('*')):
        if not f.is_file():continue
        relative=f.relative_to(out).as_posix()
        iscode=f.suffix=='.py';isnotice=relative.startswith('licenses/') or f.name.startswith('LICENSE') or f.name=='THIRD_PARTY_NOTICES.md'
        license='MIT' if iscode or f.name in ('LICENSE.code','CryptoBench_DATA_LICENSE_MIT.txt') else 'CC0-1.0' if f.name=='CC0-1.0.txt' else 'CC-BY-4.0'
        assets.append({'path':relative,'sha256':sha256(f),'lineage':'project_code' if iscode else 'upstream_license_notice' if isnotice else 'audit_metadata_only',
            'license_expression':license,'lineage_evidence':{'provenance.json':sha256(out/'provenance.json')},'sanitized_export':True})
    write_jsonl(out/'asset_rights.jsonl',assets)
    dump(out/'public_split.lock.json',{'created_at_utc':stamp(),'script_sha256':sha256(Path(__file__)),
        'files':{f.relative_to(out).as_posix():sha256(f) for f in sorted(out.rglob('*')) if f.is_file()}})
    print(summary)


if __name__=='__main__':main()
