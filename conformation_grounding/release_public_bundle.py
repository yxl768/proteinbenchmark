"""Prepare a source-scoped public bundle and its exact-file rights allowlist."""
from __future__ import annotations
import argparse,ast
from pathlib import Path
import shutil
from .io import ROOT,dump,load,read_jsonl,write_jsonl,sha256,stamp
from .release_public_index import build as build_index

BASE=ROOT/'review/release_completion_20261025'


def code_closure(names):
    pending=list(names);seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        path=ROOT/'conformation_grounding'/f'{name}.py'
        if not path.is_file():raise ValueError('Missing project module '+name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf8'))):
            if isinstance(node,ast.ImportFrom) and node.level==1 and node.module:
                pending.append(node.module.split('.')[0])
    return [ROOT/'conformation_grounding'/f'{name}.py' for name in sorted(seen)]


def safe_copy_tree(source,target):
    source=Path(source).resolve()
    for path in source.rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts or path.suffix=='.pyc':continue
        if not path.resolve().is_relative_to(source):raise ValueError('Escaping source symlink')
        dest=target/path.relative_to(source);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)


def verify_frozen_tree(source,lock_name,nested=True):
    source=Path(source).resolve()
    record=load(source/lock_name);files=record['files'] if nested else record
    for rel,digest in files.items():
        f=(source/rel).resolve()
        if not f.is_relative_to(source):raise ValueError('Unsafe frozen asset path')
        if not f.is_file() or sha256(f)!=digest:raise ValueError('Frozen public asset changed: '+rel)
    actual={f.relative_to(source).as_posix() for f in source.rglob('*') if f.is_file()}
    if actual!=set(files)|{lock_name}:raise ValueError('Unexpected files in frozen export: '+str(actual^(set(files)|{lock_name})))


def prepare(contact,tasks,graph,out):
    if not __debug__:raise RuntimeError('Bundle preparation requires Python without -O')
    verify_frozen_tree(contact/'contact','export.lock.json')
    verify_frozen_tree(tasks,'manifest.sha256.json',nested=False)
    verify_frozen_tree(graph,'public_split.lock.json')
    for directory,lock_name in ((BASE/'rights','rights.lock.json'),(BASE/'rights_ecod_r1_supplement','supplement.lock.json')):
        for rel,digest in load(directory/lock_name)['files'].items():
            asset=(directory/rel).resolve()
            if not asset.is_relative_to(directory.resolve()) or not asset.is_file() or sha256(asset)!=digest:
                raise ValueError('Frozen rights evidence changed: '+rel)
    out=out.resolve()
    if not out.is_relative_to(BASE):raise ValueError('Output must be under release completion review')
    if out.exists():raise ValueError('Use a new public prepared directory')
    out.mkdir(parents=True)
    safe_copy_tree(contact/'contact',out/'contact')
    safe_copy_tree(tasks,out/'tasks')
    safe_copy_tree(graph,out/'homology')
    licenses=BASE/'rights'
    for name in ('LICENSE.code','LICENSE.data','LICENSE_SCOPE.md','THIRD_PARTY_NOTICES.md'):
        source=BASE/'rights_ecod_r1_supplement'/name if name=='THIRD_PARTY_NOTICES.md' else licenses/name
        shutil.copyfile(source,out/name)
    notices=out/'THIRD_PARTY_NOTICES.md'
    notices.write_text(notices.read_text(encoding='utf8').replace('`ecod_r1_rights.json`','`provenance/ecod_r1_rights.json`')+
        '\n作者 README、MANIFEST 与完整网络响应留在本地许可审查档案；本公开包提供它们的审查哈希、官方来源 URL 和实际用于分类的文件哈希，不捆完整来源缓存。\n',encoding='utf8')
    (out/'licenses').mkdir()
    for rel in load(licenses/'rights.lock.json')['files']:
        if rel.startswith('licenses/'):
            target=out/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(licenses/rel,target)
    modules=('release_contact_verify','release_public_index')
    (out/'conformation_grounding').mkdir()
    for path in code_closure(modules):shutil.copyfile(path,out/'conformation_grounding'/path.name)
    (out/'conformation_grounding/__init__.py').write_text('',encoding='utf8')
    shutil.copyfile(ROOT/'requirements.lock.txt',out/'requirements.lock.txt')
    shutil.copyfile(ROOT/'requirements.txt',out/'requirements.txt')
    # The clean export includes both inherited MIT selection and new direct
    # selection. Explicit provenance and notices apply to their respective parts.
    contact_pairs=read_jsonl(out/'contact/manifest.jsonl')
    raw_lineage={}
    for pair in contact_pairs:
        assert pair['source'] in ('CryptoBench','PDB_direct')
        for raw in pair['raw_states'].values():raw_lineage.setdefault(raw['path'],pair['source'])
    (out/'provenance').mkdir()
    ecod_rights=load(BASE/'rights_ecod_r1_supplement/ecod_r1_rights.json')
    ecod_rights['internal_evidence_sha256_not_bundled']=ecod_rights.pop('evidence')
    for row in ecod_rights['actual_upstream_files']:row.pop('workspace_path',None)
    ecod_rights.pop('prior_r2_record_preserved',None)
    ecod_rights['source_audit_sha256']=sha256(BASE/'rights_ecod_r1_supplement/ecod_r1_rights.json')
    dump(out/'provenance/ecod_r1_rights.json',ecod_rights)
    for version in ('acquisition_v2','acquisition_v3','r6_candidates'):
        folder=BASE/'direct_candidates'/version
        lock_name='candidates.lock.json' if version=='r6_candidates' else 'acquisition.lock.json'
        frozen=load(folder/lock_name)['files']
        for name in ('protocol.json','summary.json'):
            if sha256(folder/name)!=frozen[name]:raise ValueError('Frozen acquisition public provenance changed: '+version+'/'+name)
            target=out/'provenance'/f'{version}_{name}'
            shutil.copyfile(folder/name,target)
            if sha256(target)!=frozen[name]:raise ValueError('Acquisition provenance copy changed: '+version+'/'+name)
    provenance={'created_at_utc':stamp(),'release':'protein_conformation_geometry_20261026',
        'scope':'Clean public coordinate labels with conservative cross-task grouping and explicit task strata',
        'owner_grant':'MIT for own code; CC-BY-4.0 for own new annotations and independent compilation; owner identity withheld by choice',
        'third_party_notice':'THIRD_PARTY_NOTICES.md','excluded_sources':['Unlicensed ProMiSE original and inherited pair compilation','Full mixed RCSB external domain annotation responses','Article full text','Models and runtime binaries'],
        'preparation_inputs':{'contact_manifest':sha256(contact/'contact/manifest.jsonl'),'tasks_manifest':sha256(tasks/'manifest.sha256.json')},
        'independent_direct_selection':{'v2':sha256(out/'provenance/acquisition_v2_protocol.json'),'v3':sha256(out/'provenance/acquisition_v3_protocol.json'),
            'r6':sha256(out/'provenance/r6_candidates_protocol.json'),
            'r6_internal_candidate_lock_sha256':sha256(BASE/'direct_candidates/r6_candidates/candidates.lock.json')},
        'new_model_runs':0,'human_signatures':0,'public_uploads':0}
    dump(out/'provenance/release_scope.json',provenance)
    coverage=build_index(out/'contact',out/'tasks',out/'homology',out/'evaluation')
    write_documentation(out,coverage)
    evidence={'provenance/release_scope.json':sha256(out/'provenance/release_scope.json'),
              'LICENSE_SCOPE.md':sha256(out/'LICENSE_SCOPE.md')}
    policies={}
    task_policies={r['path']:r for r in read_jsonl(tasks/'asset_rights.jsonl')}
    graph_policies={r['path']:r for r in read_jsonl(graph/'asset_rights.jsonl')}
    for file in sorted(out.rglob('*')):
        if not file.is_file():continue
        rel=file.relative_to(out).as_posix()
        policy={'sha256':sha256(file),'license_expression':'CC-BY-4.0','lineage':'audit_metadata_only','lineage_evidence':evidence,'sanitized_export':True}
        if rel.startswith('tasks/') and rel[6:] in task_policies:
            old=task_policies[rel[6:]]
            if old['sha256']!=sha256(file):raise ValueError('Task asset rights hash mismatch: '+rel)
            policy.update({k:v for k,v in old.items() if k not in ('path','sha256','lineage_evidence')})
            policy['lineage_evidence']={'tasks/'+k:v for k,v in old['lineage_evidence'].items()}
        if rel.startswith('homology/') and rel[9:] in graph_policies:
            old=graph_policies[rel[9:]]
            if old['sha256']!=sha256(file):raise ValueError('Graph asset rights hash mismatch: '+rel)
            policy.update({k:v for k,v in old.items() if k not in ('path','sha256','lineage_evidence')})
            policy['lineage_evidence']={'homology/'+k:v for k,v in old['lineage_evidence'].items()}
        if rel in raw_lineage:
            policy.update(license_expression='CC0-1.0',lineage='CryptoBench' if raw_lineage[rel]=='CryptoBench' else 'PDB_direct_independent')
            if raw_lineage[rel]=='PDB_direct':policy['selection_protocol_frozen_before_retrieval']=True
            policy['lineage_evidence']={**evidence,'contact/provenance.jsonl':sha256(out/'contact/provenance.jsonl')}
        elif file.suffix=='.py':policy.update(license_expression='MIT',lineage='project_code')
        elif rel.startswith('licenses/') or rel in ('LICENSE.code','LICENSE.data'):
            policy.update(lineage='upstream_license_notice',license_expression='MIT' if 'MIT' in file.name or file.name=='LICENSE.code' else 'CC0-1.0' if 'CC0' in file.name else 'CC-BY-4.0')
        policies[rel]=policy
    dump(out.parent/(out.name+'_allowlist.json'),policies)
    return {'prepared_root':str(out),'files':len(policies),'allowlist':str(out.parent/(out.name+'_allowlist.json'))}


def write_documentation(out,coverage):
    contact=coverage['public_contact'];held=coverage['unexposed_heldout_contact']
    table=['| Task / tier | Qualified pairs | Questions | Conservative grouping components |','|---|---:|---:|---:|']
    for row in coverage['strata']:
        if row['partition']=='ALL_PARTITIONS' and (row['task']=='contact' and row['tier']=='ALL_TIERS' or row['task']!='contact' and row['tier']!='ALL_TIERS'):
            table.append(f"| {row['task']} / {row['tier']} | {row['pairs']} | {row['questions']} | {row['homology_components']} |")
    text=f'''# Protein conformation geometry: public data card

This release supplies deposited-coordinate truth for exact-sequence conformation pairs. It contains **{contact['pairs']} qualified contact pairs / {contact['questions']} contact questions**. After conservative joint grouping with all recorded historical exposure, the public contact candidate subset contains **{held['pairs']} pairs / {held['questions']} questions / {held['homology_components']} homology components**. Its changed-and-stable core contains **{held['changed_and_stable_pairs']} pairs / {held['changed_and_stable_questions']} questions**. See `evaluation/coverage.json` for every denominator and admission stratum. A sequence group, a conformation pair, a statistical dependency group and a homology component are different units.

{chr(10).join(table)}

Counts in the table include development and quarantined-by-split material that remains useful for transparent data auditing. Only `evaluation/evaluation_index.jsonl` rows with `main_heldout_eligible=true` belong to the unexposed candidate index; `main_closed_loop_eligible` further requires changed and stable controls within the same pair and task. These flags describe data eligibility, not an authorization to run a model. No new model evaluation, training, human signature or pretraining-decontamination guarantee is supplied.

## Task definitions and limits

Contact questions measure Euclidean C-alpha separation within one deposited chain. Contact means d<8 angstrom, with clear positives <=7 and negatives >=9, sequence separation >=6, stable-control absolute change <=0.5, and absent-control maximum distance <=14 angstrom. Complete deposited monomer sequences must match; unresolved residues stay in that sequence. Query coordinates are not imputed. Atom identities, author/label numbering, insertion codes and full sequences are independently checked through Bio.PDB and Gemmi. Endpoint occupancy, backbone completeness, peptide geometry, annotated modifications and disulfide topology are checked separately. This does not establish chemical equality for unreported preparation changes or validate electron density.

Interface labels are symmetric local C-alpha or specified heavy-atom geometry in the deposited biological assembly. Operators are applied to whole chains; chains cannot be independently aligned to manufacture agreement. The 160 heavy-atom labels come from one development pair and must not be interpreted as 160 independent interfaces. No buried-surface-area or binding-affinity claim is made.

Interface C-alpha contact uses an 8-angstrom cutoff with 7.5/8.5-angstrom clear-label bounds; heavy-atom contact uses 4.5 with 4/5-angstrom bounds. The measurement takes the minimum over the two symmetric residue placements and, for the heavy-atom tier, over the complete local atom sets. Stable controls require absolute distance change <=0.5 angstrom and maximum distance <=16 (C-alpha) or <=10 (heavy atom). These are distinct from the intrachain contact protocol above.

The 586 C-alpha interface questions contain 42 changed and 544 stable labels; 390 questions are from the single historical HIV protease pair. The 160 heavy-atom questions contain 7 changed and 153 stable labels. Report changed/stable performance separately and aggregate by pair and homology group; pooled question accuracy would be dominated by the stable class and a single protein.

Five assembly tasks use sequence-identical deposited chains different from the original intrachain contact targets. Their explicit assembly derivative nodes record the actual chains and retain the original parent source, exposure and dependency constraints. They do not create additional independent proteins. See `homology/assembly_member_mapping.jsonl`.

Distance tiers remain separate: PotF literature gate-site C-alpha geometry, CYP3A4 gate-site C-alpha proxies, AdK domain-closure coordinates and the GBP/MglB conformation marker. A longer selected distance does not by itself establish functional channel opening. The predeclared AdK within-domain control changed from 21.758 to 23.757 angstrom and is labeled increased; it is a negative finding for that proposed stability control, not a successful stable-region example. GBP literature values 50/45 angstrom differ from exact deposited-coordinate values 52.026/46.370 by more than simple rounding explains. Only the coordinate measurement and direction agree with the proposed use; exact numerical replication of the paper is not claimed. The limited proteins in these tiers do not establish broad cross-family performance.

Distance definitions give fixed author-numbered residue groups and expected residue identities. Labels compare the Euclidean distance between unweighted C-alpha group centroids: absolute change <=0.5 angstrom is stable, otherwise increased or decreased. Missing or ambiguous query atoms and complete-sequence mismatches are quarantined.

All 64 pocket protocols remain quarantined as pocket-opening labels. Numerical fixed-ROI free-space diagnostics can be recomputed, but are not segmented cavity volumes or validated solvent accessibility. Missing structure, reference dependence and atom/context ambiguity are explicitly retained. See `tasks/pocket_quarantine.jsonl`.

## Selection and grouping

Historical CryptoBench selection is retained with its MIT notice. New direct RCSB selection freezes the search query, seed and metadata sampling before coordinate measurement. The direct query limits experimental resolution to <=3 angstrom and protein length to 50-1200; historical source selection is a distinct stratum. Full mmCIF equality and geometry/quality rejection follow acquisition; the number of retrieved candidates is never a dataset-size claim. Cached versus newly downloaded acquisition, rejection reasons and unassessed candidates are preserved in the internal curation audit. The source query is a sampled frame, not an exhaustive census of PDB conformational diversity.

The r6 supplement's local protocol was frozen before its coordinate measurement, following a checkpoint with 155 eligible contact pairs. Its fixed target was 75 additional geometry-qualified pairs, with unchanged label and quality thresholds. It used the unassessed remainder of the existing frame plus the remaining groups in the same frozen 5,000-group query. Metadata and sequence prescreening removed links to recorded development/exposure components; links only to current heldout material were retained at lower priority. The resulting ordered queue had 4,196 candidates across 1,252 API sequence groups and 1,224 source groups. These are acquisition counts, not accepted or independent test counts. Final membership is determined again by the joint graph. No model result was used to select candidates. Public protocol and summary files preserve the selection rule; internal exposure lists and mixed annotation responses are not bundled.

Joint grouping retains exact sequences, shared PDBs, source dependencies, the original sequence-family constraints, new MMseqs comparisons and version-aware domain relationships. MMseqs admission uses >=30% identity with >=80% bidirectional coverage, or >=40% identity over >=80 residues for local homology. ECOD classification is corrected by exact domain/PDB/author-chain mapping to the author's **v295.2-r1** distribution. The earlier 6-candidate estimate arose from inconsistent RCSB ECOD convenience lineages and is superseded. CATH version uncertainty and unresolved domain mappings remain conservative exclusions. Anonymous external nodes preserve the historical exposure constraints of excluded upstream compilations.

Seven r6 pairs are conservatively excluded from the heldout subset because SCOP 2.08-stable annotates them with depth-3 identifier 310607, named "Tags", under "Artifacts", linking them to a historically exposed entry. This engineered-tag annotation does not establish natural protein-family homology. The frozen conservative rule is retained, and these seven pairs are outside the 223-pair heldout core. The reported `homology_component_id` values are operational homology/contamination-isolation groups; their count must not be presented as a verified number of natural protein families.

The engineering target of 200-500 pairs and >=100 sequence groups is not a power calculation. Inferential analyses should aggregate within protein and resample homologous groups; report confidence intervals and sensitivity to grouping. Do not sum questions, tiers or alternate coordinates as independent samples. Historical train/development exposure is never relabeled as unseen.

## Rights and reproduction

Own code uses MIT; own new labels and independent compilation use CC BY 4.0, following the owner's explicit authorization. Individual identity is withheld at the owner's request. PDB coordinates retain CC0, CryptoBench selection retains MIT, and official domain derivatives retain their respective notices. ProMiSE original/inherited pairing, MBP inherited selection, and PotF combinations involving the inherited 6YEB anchor are excluded. Full mixed annotation responses, articles, models and runtimes are not bundled. See `THIRD_PARTY_NOTICES.md`, `reviewed_rights_allowlist.json` at the archive root for each payload-relative file's license and lineage evidence, and `per_file_rights.jsonl` for the filter decisions.

Offline reproduction means recomputing the released labels and checking the published grouping constraints from the bundled raw coordinates, definitions and metadata. It does **not** mean reconstructing omitted third-party compilations or guaranteeing that a refreshed web API returns the same snapshot. No public upload is performed by this bundle.
'''
    (out/'DATA_CARD.md').write_text(text,encoding='utf8')
    (out/'README.md').write_text('''# Reproduce the released geometry

Read `DATA_CARD.md` and `evaluation/coverage.json` before choosing an evaluation subset. All reported geometry is based on the supplied structures and definitions.

The release was verified with Python 3.12.14 and the exact packages in `requirements.lock.txt`. Install those packages in a separate Python 3.12 environment. Then run from this directory (do not use `python -O`):

```text
python -m conformation_grounding.release_contact_verify --root . --output contact_recomputed.json
python tasks/recompute.py --root tasks --report tasks_recomputed.json
python homology/verify.py homology
python -m conformation_grounding.release_public_index --contact contact --tasks tasks --graph homology --output reproduced_index
```

The first command reparses raw mmCIF through two independent routes, recomputes endpoint/chemistry quality and all contact labels, and checks 23 deterministic controls per question. The second recomputes distance, biological-assembly interface and pocket-quarantine records. The third independently rebuilds the published graph constraints using standard-library DFS. The last rebuilds the public eligibility index; compare the JSONL rows and coverage values, ignoring creation timestamps and path metadata.

`contact/export.lock.json`, `tasks/manifest.sha256.json`, `homology/public_split.lock.json` and `evaluation/index.lock.json` pin their corresponding source artifacts. Keep evaluator truth separate from any model-facing prompts. No command here invokes a model or changes a historical split.
''',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('contact','tasks','graph','out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(prepare(a.contact,a.tasks,a.graph,a.out))
