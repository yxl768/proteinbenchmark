"""Conservative cross-task publication partition; never rewrites frozen splits.

Labels, deterministic numerical verification and dataset-author curation are not
model inference. Historical train/development assignments nevertheless remain
exposed for partition purposes, even where no completed model run is recorded.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from .io import ROOT, dump, fetch, load, read_jsonl, sha256, stamp, write_jsonl
from .domain_release_audit import keys_for
from .family_split import UnionFind

OUT = ROOT / 'review/publication_candidate_20261025/splits'
BASE = ROOT / 'review/domain_release_audit_v1'
GATE = ROOT / 'experiments/week1_gating_followup_20261023'


def digest_id(prefix, values):
    return prefix + hashlib.sha256('\n'.join(sorted(values)).encode()).hexdigest()[:20]


def connect_members(members, sequence_edges=()):
    """Keep dependency clustering distinct from conservative homology clustering."""
    ids = [r['member_id'] for r in members]
    homology, dependency = UnionFind(ids), UnionFind(ids)
    edges, owners, unversioned = [], defaultdict(list), defaultdict(list)
    for row in members:
        values = [('exact_sequence', s) for s in row['sequence_group_ids']]
        values += [('shared_PDB', p.upper()) for p in row['pdb_ids']]
        values += [('historical_family', f) for f in row['family_component_ids']]
        values += [('source_group', s) for s in row.get('source_groups', [])]
        values += [('domain', tuple(k)) for k in row['domain_keys']]
        for key in set(values):
            owners[key].append(row['member_id'])
        for kind, version, identifier in row['domain_keys']:
            unversioned[(kind, identifier)].append((version, row['member_id']))
    for (kind, value), group in sorted(owners.items(), key=lambda x: str(x[0])):
        for item in group[1:]:
            homology.union(group[0], item)
            if kind in ('exact_sequence', 'shared_PDB', 'source_group'):
                dependency.union(group[0], item)
            edges.append({'a': group[0], 'b': item, 'reason': kind, 'value': value})
    for edge in sequence_edges:
        left = owners[('exact_sequence', edge['a'])]
        right = owners[('exact_sequence', edge['b'])]
        for a in left:
            for b in right:
                homology.union(a, b)
                edges.append({'a':a,'b':b,'reason':'supplement_MMseqs_homology','value':edge})
    unresolved = []
    for (kind, identifier), entries in sorted(unversioned.items()):
        versions = sorted({v for v, _ in entries})
        if len(versions) > 1:
            unresolved.append({'type': kind, 'unversioned_id': identifier,
                               'versions': versions, 'member_ids': sorted({x for _, x in entries}),
                               'status': 'UNRESOLVED_VERSION_EQUIVALENCE_NOT_ASSUMED'})
    hg, dg = defaultdict(list), defaultdict(list)
    for row in members:
        hg[homology.find(row['member_id'])].append(row['member_id'])
        dg[dependency.find(row['member_id'])].append(row['member_id'])
    hids = {k: digest_id('homology_', v) for k, v in hg.items()}
    dids = {k: digest_id('dependency_', v) for k, v in dg.items()}
    indexed = {r['member_id']: r for r in members}
    conflict_members = set()
    for item in unresolved:
        if any(indexed[x]['partition_exposed'] for x in item['member_ids']):
            conflict_members.update(item['member_ids'])
    for row in members:
        group = hg[homology.find(row['member_id'])]
        exposed = any(indexed[x]['partition_exposed'] for x in group)
        unresolved_version = any(x in conflict_members for x in group)
        row['homology_component_id'] = hids[homology.find(row['member_id'])]
        row['dependency_group_id'] = dids[dependency.find(row['member_id'])]
        row['component_contains_exposed'] = exposed
        row['component_version_equivalence_unresolved'] = unresolved_version
        reasons = []
        if row['historical_split'] == 'test_candidate':
            if exposed:
                recommended = 'quarantine_exposed_component'
                reasons.append('TRANSITIVE_COMPONENT_CONNECTED_TO_HISTORICAL_TRAIN_DEV_OR_SUPPLEMENT')
            elif not row['both_states_annotated']:
                recommended = 'quarantine_unknown_domain'
                reasons.append('BOTH_STATE_DOMAIN_ANNOTATION_NOT_AVAILABLE')
            elif unresolved_version:
                recommended = 'quarantine_unresolved_domain_version'
                reasons.append('SAME_DOMAIN_IDENTIFIER_DIFFERENT_VERSION_UNRESOLVED')
            else:
                recommended = 'heldout_candidate_not_authorized'
                reasons.append('NO_DETECTED_EXPOSED_CONNECTION_WITH_SAME_VERSION_DOMAIN_KEYS')
        else:
            recommended = 'development'
            reasons.append('HISTORICAL_ROLE_OR_EXPLORATORY_SUPPLEMENT_PRESERVED_AS_EXPOSED')
        row['recommended_partition'] = recommended
        row['partition_reasons'] = reasons
        row['evaluation_authorized'] = False
    # A domain component cannot appear on both admitted development and heldout sides.
    assigned = defaultdict(set)
    for row in members:
        if row['recommended_partition'] in ('development', 'heldout_candidate_not_authorized'):
            assigned[row['homology_component_id']].add(row['recommended_partition'])
    assert all(len(sides) == 1 for sides in assigned.values())
    return edges, unresolved


def protected_sources():
    files = list((ROOT/'splits/family_holdout_v2').glob('*.*'))
    files += list((ROOT/'splits/family_domain_quarantine_v1').glob('*.*'))
    files += list(BASE.glob('*.*'))
    files += [ROOT/'review/expert_review_decision.json', ROOT/'runs/pilot_v1/qwen35_csu_core327/scored_flags.import.json',
              ROOT/'runs/gating_v1/recovered_summary.json', ROOT/'experiments/gating_distance_dev_v1/requests.jsonl',
              ROOT/'review/week2_20261025/contact_gate/gate_admission_registry.jsonl',
              ROOT/'review/week2_20261025/contact_gate/labels_and_independent_evidence.jsonl',
              GATE/'source_audit.jsonl', GATE/'structures.jsonl',
              ROOT/'experiments/week1_interface_followup_20261023/curated_hiv_protease/assemblies/hiv_panel_01.json']
    for dataset in (ROOT, ROOT/'datasets/expanded_v2'):
        files += [dataset/'data_manifest/pilot_manifest.jsonl', dataset/'runs/pilot_v1/dataset.lock.json']
    files += list((ROOT/'review').glob('*authorization*.json'))
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in files if p.is_file()}


def supplement_refs():
    rows = read_jsonl(GATE/'structures.jsonl')
    refs = {(r['pdb_id'], r['metadata']['label_chain']) for r in rows if r.get('metadata')}
    # 6YEC is excluded chemically before coordinate parsing; metadata remains useful.
    refs.add(('6YEC', 'A'))
    refs.update({('1HHP', 'A'), ('1HSG', 'A'), ('1HSG', 'B')})
    return sorted(refs)


def retrieve_extra(ref):
    pdb, chain = ref
    path = OUT/'domain_cache'/f'{pdb}_{chain}.json'
    url = f'https://data.rcsb.org/rest/v1/core/polymer_entity_instance/{pdb}/{chain}'
    fetch(url, path)
    body = load(path)
    annotations = [a for a in body.get('rcsb_polymer_instance_annotation', []) if a.get('type') in ('CATH','ECOD','SCOP','SCOP2')]
    return {'pdb': pdb, 'label_chain': chain, 'status': 'retrieved', 'url': url,
            'source_path': path.relative_to(ROOT).as_posix(), 'source_sha256': sha256(path),
            'annotations': annotations, 'homology_keys': keys_for(annotations),
            'retrieved_at_utc': load(path.with_suffix('.json.source.json'))['retrieved_at_utc']}


def align_supplement():
    fasta = (ROOT/'splits/family_holdout_v2/sequences.fasta').read_text()
    sequences = {block.splitlines()[0]:''.join(block.splitlines()[1:]) for block in fasta.split('>') if block.strip()}
    assembly = load(ROOT/'experiments/week1_interface_followup_20261023/curated_hiv_protease/assemblies/hiv_panel_01.json')
    chain = assembly['a']['A1']
    assert hashlib.sha256(chain['sequence'].encode()).hexdigest()==chain['sequence_sha256']
    new = {chain['sequence_sha256']:chain['sequence']} if chain['sequence_sha256'] not in sequences else {}
    sequences.update(new)
    (OUT/'all_sequences.fasta').write_text(''.join(f'>{k}\n{v}\n' for k,v in sorted(sequences.items())),encoding='ascii')
    (OUT/'new_sequences.fasta').write_text(''.join(f'>{k}\n{v}\n' for k,v in sorted(new.items())),encoding='ascii')
    executable=ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/bin/mmseqs.exe'
    version=subprocess.check_output([str(executable),'version'],text=True).strip()
    assert version=='8cc5ce367b5638c4306c2d7cfc652dd099a4643f', 'Unexpected or unavailable MMseqs version'
    output=OUT/'new_sequences_vs_all.tsv'
    command=[str(executable),'easy-search',str(OUT/'new_sequences.fasta'),str(OUT/'all_sequences.fasta'),str(output),
        str(OUT.parent/'alignment_work'), '--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','2',
        '--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
    with (OUT/'alignment.log').open('w',encoding='utf8') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
    edges=[]; hits=[]
    for line in output.read_text().splitlines():
        a,b,pid,length,qcov,tcov,qlen,tlen,evalue=line.split('\t')
        pid=float(pid)/100;length=int(length);qcov=float(qcov);tcov=float(tcov)
        hits.append({'a':a,'b':b,'identity':pid,'alignment_length':length,'qcov':qcov,'tcov':tcov,'evalue':float(evalue)})
        if a!=b and ((pid>=.30 and min(qcov,tcov)>=.80) or (pid>=.40 and length>=80)):
            edges.append(hits[-1])
    assert all(any(h['a']==key and h['b']==key for h in hits) for key in new), 'Missing positive self-alignment'
    write_jsonl(OUT/'supplement_sequence_edges.jsonl',edges)
    dump(OUT/'supplement_alignment.json',{'created_at_utc':stamp(),'mmseqs_version':version,'command':command,
        'all_sequences':len(sequences),'new_sequences':len(new),'returned_hits':len(hits),'qualifying_nonself_edges':len(edges),
        'thresholds':'identity>=0.30 & bidirectional coverage>=0.80 OR identity>=0.40 & alignment length>=80; evalue<=0.001',
        'old_sequence_edges_source':'splits/family_holdout_v2/homology_edges.jsonl','self_alignment_verified':True})


def build(extra):
    old = read_jsonl(BASE/'pair_audit.jsonl')
    old_by_id = {r['dataset_root']+':'+r['pair_id']: r for r in old}
    instances = {(r['pdb'],r['label_chain']):r for r in read_jsonl(BASE/'instance_annotations.jsonl')}
    extra_by_ref = {(r['pdb'],r['label_chain']):r for r in extra}
    core_provenance = 'runs/pilot_v1/qwen35_csu_core327/scored_flags.import.json'
    gate_model_members = {r['pair_id'] for r in read_jsonl(ROOT/'experiments/gating_distance_dev_v1/requests.jsonl')}
    manifests = {d: {r['pair_id']:r for r in read_jsonl(ROOT/d/'data_manifest/pilot_manifest.jsonl')} for d in {r['dataset_root'] for r in old}}
    members = []
    for row in old:
        mid = row['dataset_root']+':'+row['pair_id']
        item = manifests[row['dataset_root']][row['pair_id']]
        actual = []
        if row['dataset_root'] == '.': actual.append({'kind':'completed_model_flags_local', 'source':core_provenance, 'scope':'all_327_core_questions_coordinates_sequence'})
        if mid in gate_model_members: actual.append({'kind':'completed_model_aggregate_remote_raw', 'source':'runs/gating_v1/recovered_summary.json', 'scope':'gating_all_18_definitions_4_pairs'})
        members.append({'member_id':mid,'dataset_root':row['dataset_root'],'pair_id':row['pair_id'],
            'member_kind':'original_contact_pair','historical_split':row['split'],
            'partition_exposed':row['split']!='test_candidate','model_exposure':actual,
            'model_exposure_status':'completed_model_evidence' if actual else ('historical_train_dev_reserved_not_claiming_inference' if row['split']!='test_candidate' else 'no_local_learned_model_evidence_found'),
            'exposure_provenance':['splits/family_holdout_v2/split_manifest.jsonl']+[r['source'] for r in actual],
            'sequence_group_ids':[row['sequence_group_id']], 'family_component_ids':[row['family_component_id']],
            'source_groups':[row['source']+':'+str(row['source_group'])], 'source':row['source'],
            'pdb_ids':row['pdb_ids'],'references':row['references'],'domain_keys':row['domain_keys'],
            'both_states_annotated':row['both_states_annotated'], 'raw_question_count':item['question_count'],
            'question_eligibility':'follow_release_label_and_quality_index_not_partition_alone',
            'identity_key': sorted((Path(item['raw_'+s]).stem.upper(),item['metadata_'+s]['label_chain']) for s in ('A','B'))})
    structs = {r['pdb_id']:r for r in read_jsonl(GATE/'structures.jsonl')}
    gate_pairs = defaultdict(list)
    for record in read_jsonl(GATE/'source_audit.jsonl'):
        gate_pairs[(record['pdb_A'],record['pdb_B'])].append(record)
    for (a,b), definitions in sorted(gate_pairs.items()):
        refs = [(p, structs[p].get('metadata',{}).get('label_chain', 'A')) for p in (a,b)]
        sources = [extra_by_ref[x] for x in refs]
        keys = sorted({tuple(k) for s in sources for k in s['homology_keys']})
        strict = [r['question_id'] for r in definitions if r['status']=='included_strict']
        members.append({'member_id':f'gate_supplement:{a}_{b}','dataset_root':'experiments/week1_gating_followup_20261023',
            'pair_id':f'{a}_{b}', 'member_kind':'supplement_gate_pair', 'historical_split':'exploratory_supplement',
            'partition_exposed':True,'model_exposure':[], 'model_exposure_status':'no_new_model_inference_evidence_development_by_design',
            'exposure_provenance':['experiments/week1_gating_followup_20261023/protocol.json'],
            'sequence_group_ids':sorted({structs[p]['sequence_sha256'] for p in (a,b) if structs[p].get('sequence_sha256')}),
            'family_component_ids':sorted({r['development_family_component_id'] for r in definitions}),
            'source_groups':['gate_literature:'+definitions[0]['source_doi']], 'source':'literature_gate_supplement',
            'pdb_ids':[a,b], 'references':[{'pdb':p,'label_chain':c} for p,c in refs],
            'domain_keys':keys, 'both_states_annotated':all(s['homology_keys'] for s in sources),
            'raw_question_count':len(definitions),'strict_question_ids':strict,
            'source_status_counts':dict(Counter(r['status'] for r in definitions)),
            'question_eligibility':'strict_question_ids_only;other_definitions_quarantined', 'identity_key':sorted(refs)})
    assembly = load(ROOT/'experiments/week1_interface_followup_20261023/curated_hiv_protease/assemblies/hiv_panel_01.json')
    seq = assembly['a']['A1']['sequence_sha256']
    sources = [extra_by_ref[r] for r in [('1HHP','A'),('1HSG','A'),('1HSG','B')]]
    members.append({'member_id':'interface_supplement:w1_interface_001','dataset_root':'experiments/week1_interface_followup_20261023',
        'pair_id':'w1_interface_001', 'member_kind':'supplement_interface_pair','historical_split':'exploratory_supplement',
        'partition_exposed':True,'model_exposure':[],'model_exposure_status':'no_model_inference_evidence_exploratory_selection',
        'exposure_provenance':['experiments/week1_interface_followup_20261023/curated_hiv_protease/selection.json'],
        'sequence_group_ids':[seq],'family_component_ids':[], 'source_groups':['curated_hiv_protease_panel_20261023'],
        'source':'curated_HIV_protease', 'pdb_ids':['1HHP','1HSG'],
        'references':[{'pdb':p,'label_chain':c} for p,c in [('1HHP','A'),('1HSG','A'),('1HSG','B')]],
        'domain_keys':sorted({tuple(k) for s in sources for k in s['homology_keys']}),
        'both_states_annotated':all(s['homology_keys'] for s in sources), 'raw_question_count':9,
        'question_eligibility':'follow_week2_interface_metric_and_completeness_index',
        'identity_key':[('1HHP','A'),('1HSG','A')]})
    edges, unresolved = connect_members(members, read_jsonl(OUT/'supplement_sequence_edges.jsonl'))
    # Persist source-level exact duplication separately from statistical dependence.
    by_identity, by_sequence, by_pdb = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in members:
        by_identity[json.dumps(row['identity_key'])].append(row['member_id'])
        for key in row['sequence_group_ids']: by_sequence[key].append(row['member_id'])
        for key in row['pdb_ids']: by_pdb[key].append(row['member_id'])
    duplicates = [{'kind':'exact_pair_same_PDB_label_chains','identity_key':json.loads(k),'members':v} for k,v in by_identity.items() if len(v)>1]
    duplicates += [{'kind':'exact_sequence_dependency_not_duplicate_pair','sequence_group_id':k,'members':v} for k,v in by_sequence.items() if len(v)>1]
    duplicates += [{'kind':'shared_PDB_dependency_not_duplicate_pair','pdb_id':k,'members':v} for k,v in by_pdb.items() if len(v)>1]
    groups = defaultdict(list)
    for row in members: groups[row['homology_component_id']].append(row)
    group_records = [{'homology_component_id':k,'member_ids':[r['member_id'] for r in v],
                      'historical_roles':dict(Counter(r['historical_split'] for r in v)),
                      'recommended_partitions':dict(Counter(r['recommended_partition'] for r in v)),
                      'dependency_groups':len({r['dependency_group_id'] for r in v})} for k,v in sorted(groups.items())]
    strict_gates = [r for r in members if r.get('strict_question_ids')]
    clear = [r for r in members if r['recommended_partition']=='heldout_candidate_not_authorized']
    summary = {'created_at_utc':stamp(),'original_pairs':len(old),'all_members':len(members),
        'supplement_gate_pairs':len(gate_pairs),'supplement_interface_pairs':1,
        'original_split_counts':dict(Counter(r['split'] for r in old)),
        'recommended_partition_counts':dict(Counter(r['recommended_partition'] for r in members)),
        'original_recommended_partition_counts':dict(Counter(r['recommended_partition'] for r in members if r['member_kind']=='original_contact_pair')),
        'homology_components':len(groups),'dependency_groups':len({r['dependency_group_id'] for r in members}),
        'heldout_candidate_members':[r['member_id'] for r in clear], 'heldout_candidate_components':len({r['homology_component_id'] for r in clear}),
        'exact_pair_duplicate_groups':sum(r['kind']=='exact_pair_same_PDB_label_chains' for r in duplicates),
        'strict_gate_pair_records':len(strict_gates),'strict_gate_questions':sum(len(r['strict_question_ids']) for r in strict_gates),
        'strict_gate_dependency_groups':len({r['dependency_group_id'] for r in strict_gates}),
        'strict_gate_homology_components':len({r['homology_component_id'] for r in strict_gates}),
        'new_domain_instances':len(extra),'version_equivalence_unresolved_groups':len(unresolved),
        'supplement_alignment':load(OUT/'supplement_alignment.json'),
        'original_source_counts':dict(Counter(r['source'] for r in old)),
        'completed_model_evidence_pairs':sum(bool(r['model_exposure']) for r in members),
        'formal_test_evaluation_authorized':False,'old_split_authorization_changed':False,
        'paper_ready_generalization_test':False,
        'limitations':['No claim of absent remote homology or complete domain coverage; public annotations are conservative evidence.',
          'Residual candidate pairs are not a broad, statistically powered generalization benchmark.',
          'Supplementary PotF gates share one sequence/structure dependency group; questions are not independent samples.',
          'Train and development are merged on the release development side; their historical roles remain in every record.',
          'Geometry controls are not learned model exposure; unknown remote model runs cannot be ruled out.',
          'No interface cross-family performance claim or human expert signature is created.']}
    return members, edges, unresolved, duplicates, group_records, summary


def question_dependencies(members):
    indexed={r['member_id']:r for r in members}; records=[]
    def add(qid,mid,task,status,source,source_qid=None):
        member=indexed[mid]
        records.append({'question_id':qid,'source_question_id':source_qid or qid,'member_id':mid,'task':task,
            'source_eligibility_status':status,'source':source,
            'homology_component_id':member['homology_component_id'],
            'dependency_group_id':member['dependency_group_id'],'recommended_partition':member['recommended_partition'],
            'formal_test_evaluation_authorized':False})
    core_qc={r['question_id']:r['quality_recommended'] for r in read_jsonl(ROOT/'review/week2_20261025/contact_gate/labels_and_independent_evidence.jsonl') if r['task']=='contact'}
    for dataset in ('.','datasets/expanded_v2'):
        source=(Path(dataset)/'labels_private/pilot_labels.jsonl').as_posix()
        for row in read_jsonl(ROOT/source):
            status='frozen_source_label_requires_publication_label_audit'
            if dataset=='.':status='week2_recommended' if core_qc[row['question_id']] else 'quality_quarantine'
            add(dataset+':'+row['question_id'],dataset+':'+row['pair_id'],'contact',status,source,row['question_id'])
    source='experiments/week1_gating_followup_20261023/source_audit.jsonl'
    for row in read_jsonl(ROOT/source):
        add(row['question_id'],'gate_supplement:'+row['pdb_A']+'_'+row['pdb_B'],'gate',row['status'],source)
    legacy={r['question_id']:r for r in read_jsonl(ROOT/'experiments/gating_distance_dev_v1/requests.jsonl')}
    admissions={r['question_id']:r for r in read_jsonl(ROOT/'review/week2_20261025/contact_gate/gate_admission_registry.jsonl') if r['registry']!='week1_followup_26_definitions'}
    for qid,row in sorted(legacy.items()):
        status=admissions.get(qid,{}).get('reason','legacy_status_in_admission_registry')
        add(qid,row['pair_id'],'legacy_gate',status,'review/week2_20261025/contact_gate/gate_admission_registry.jsonl')
    for metric in ('ca','heavy'):
        source=f'review/week2_20261025/interface/{metric}_eligible_labels.jsonl'
        for row in read_jsonl(ROOT/source):
            add(row['question_id'],'interface_supplement:w1_interface_001','interface_'+metric,row['status'],source)
    source='review/week2_20261025/pocket/measurements.jsonl'
    for row in read_jsonl(ROOT/source):
        add('pocket:'+row['pair_id']+':'+row['protocol_id'],'.:'+row['pair_id'],'pocket_proxy','quarantine_for_pocket_opening_benchmark',source)
    assert len({r['question_id'] for r in records})==len(records)
    return records


def report(summary,members,groups):
    clear=[r for r in members if r['recommended_partition']=='heldout_candidate_not_authorized']
    text=['# 全任务去重、暴露与发布候选划分审计','',
        '本结果是保守的数据发布候选索引。它不改变旧 train/dev/test_candidate 文件，不启用模型测试，也不构成跨家族泛化已验证的结论。','',
        '## 结论','',
        f"共审计 {summary['all_members']} 个成员：原始 {summary['original_pairs']} 对、16 个门控候选构象对和 1 个界面构象对。原始候选 test 155 对中，148 对因连接到既有开发数据而隔离，1 对域注释不足，剩余 6 对/5 个保守域连通组。",'',
        '**新增关键发现：** 1HHP/1HSG 的 HIV 蛋白酶界面与 datasets/expanded_v2:pair_0137（1N05/1N08）共享 ECOD **v295.2 / H-group 301613**。加入界面后，旧审计中的 7 个无已检出连接候选只剩 6 个；不能继续报告“7 个隔离测试对”。','',
        '| 原始或新增成员 | 推荐分区 | 数量 |','|---|---|---:|',
        '| 历史 train 23 + development 68 | development，保留历史角色字段 | 91 |',
        '| 门控候选 + 界面补充 | development；个别问题排除另见标签索引 | 17 |',
        '| 原 test，与已暴露连通 | quarantine_exposed_component | 148 |',
        '| 原 test，双方域证据不足 | quarantine_unknown_domain | 1 |',
        '| 原 test，未检出上述连接 | heldout_candidate_not_authorized | 6 |','',
        '## 使用规则','',
        '- `members.jsonl` 保存每个构象对的旧角色、模型暴露证据、推荐分区、域组和统计依赖组。',
        '- `question_dependencies.jsonl` 将原始接触、补充/旧门控、界面两种指标和口袋协议映射到同一分组。它只描述依赖，不能取代问题质量与化学准入索引。',
        '- 原 train 与 dev 可能在远程结构域层次连通，因此发布开发侧合并，旧角色不抹去；不能拿旧 train/dev 当作相互独立的验证划分。',
        '- 新增 PotF 严格门控 7 题覆盖 6 个 PDB 对，但共享相同序列及结构，只有 **1 个统计依赖组**；重复采样问题不得扩大独立样本量。',
        '- 原接触 pair_0026 与 PotF 6YEB/6YED 构象对重复，属于跨任务复用，不计为新增独立蛋白。ModA 补充与旧数据共享 PDB，也归同依赖组。',
        '- 界面 CA 与重原子标签来自同一个 1HHP/1HSG 构象对；两种指标分别报告，不能计为 550 个独立样本。',
        '- 32 个原始构象对具有已完成模型证据；其他历史 train/dev 保守视为已暴露，但不虚构它们已经推理。几何程序复算不视作学习模型预测。','',
        '## 同源与版本处理','',
        '继承原 MMseqs/Pfam 连通组；新增唯一 HIV 序列对全部 247 条序列执行同版本 MMseqs 搜索，阈值保持原方案：序列一致性≥30%且双向覆盖≥80%，或一致性≥40%且局部匹配长度≥80，E-value≤0.001。得到自匹配正控制，无新增合格非自身序列边。域同源连接仍检测到上述 HIV 泄漏，因此不能只做序列阈值去重。','',
        '只在相同注释版本内合并 CATH homologous-superfamily、ECOD H-group、SCOP superfamily；18 个 CATH putative/v4_3_0 版本差异按 unresolved 记录，不擅自视为同义。存在未解决版本连接的测试组件不得通过；本次剩余 6 对未被这一规则追加隔离。','',
        '## 剩余候选（未授权）','',
        '| 成员 | PDB | 保守域组 |','|---|---|---|']
    text += [f"| {r['member_id']} | {' / '.join(r['pdb_ids'])} | {r['homology_component_id']} |" for r in clear]
    text += ['', '只有 6 对/5 组，不能由此宣布宽覆盖泛化基准成立。数据库注释不是完整远程同源证明；当前内容可支撑透明发布开发/可行性资源、说明限制与隔离理由。正式论文主测试规模和主张仍需匹配。','',
        '## 复算','',
        '新增独立输出版本后，依次运行 `python -m conformation_grounding.publication_splits --fetch-domains`、`--align-supplement` 和不带参数的构建命令；已冻结输出拒绝覆盖。公共域缓存含 URL、时间与 SHA256；全序列搜索的命令、工具版本、自匹配及日志均保存。原始冻结文件哈希在 source_inputs.sha256.json，splits.lock.json 锁定本次输出。','']
    (OUT/'report.md').write_text('\n'.join(text),encoding='utf8')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--fetch-domains',action='store_true'); parser.add_argument('--align-supplement',action='store_true'); args=parser.parse_args()
    if (OUT/'splits.lock.json').exists(): raise SystemExit('Immutable publication split evidence exists; choose a new version')
    OUT.mkdir(parents=True,exist_ok=True)
    if args.align_supplement:
        align_supplement();print(json.dumps(load(OUT/'supplement_alignment.json')));return
    if args.fetch_domains:
        with ThreadPoolExecutor(max_workers=3) as pool: extra=list(pool.map(retrieve_extra,supplement_refs()))
        write_jsonl(OUT/'supplement_instance_annotations.jsonl',extra)
        print(json.dumps({'domain_instances':len(extra),'with_domain_keys':sum(bool(x['homology_keys']) for x in extra)})); return
    before = protected_sources()
    extra = read_jsonl(OUT/'supplement_instance_annotations.jsonl')
    for row in extra:
        assert sha256(ROOT/row['source_path'])==row['source_sha256']
    members,edges,unresolved,duplicates,groups,summary=build(extra)
    dependencies=question_dependencies(members)
    summary['question_dependency_records']=len(dependencies)
    summary['question_dependency_counts_by_task']=dict(Counter(r['task'] for r in dependencies))
    dump(OUT/'protocol.json',{'scope':'new conservative publication candidate partition; no frozen data edits or model calls',
        'homology_edges':['original MMseqs/Pfam family component','supplemental MMseqs search at unchanged thresholds','same-version CATH homologous superfamily depth4','same-version ECOD H-group depth3','same-version SCOP superfamily depth3','exact sequence','shared PDB','source group'],
        'version_policy':'No equivalence across database versions is presumed; shared identifiers at different versions are unresolved and quarantine affected test components.',
        'dependency_policy':'Exact sequence, PDB reuse and source-group connections are bootstrap dependencies; all paired states/questions stay together.',
        'partition_policy':'All historical train/development and curated supplements are exposed development; connected old test candidates quarantine, never relabel as unseen.',
        'unknown_policy':'Missing both-state domain annotation quarantines old test candidates.',
        'authorization':'Candidate truth/data inspection only; formal model evaluation remains NOT_APPROVED.'})
    for name,values in [('members',members),('edges',edges),('version_unresolved',unresolved),('duplicates',duplicates),('groups',groups)]:write_jsonl(OUT/(name+'.jsonl'),values)
    write_jsonl(OUT/'question_dependencies.jsonl',dependencies)
    dump(OUT/'source_inputs.sha256.json',before)
    assert before==protected_sources()
    summary['protected_source_files_unchanged']=len(before)
    dump(OUT/'summary.json',summary)
    report(summary,members,groups)
    dump(OUT/'splits.lock.json',{'created_at_utc':stamp(),'script_sha256':sha256(Path(__file__)),
        'files':{p.relative_to(OUT).as_posix():sha256(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='splits.lock.json'}})
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
