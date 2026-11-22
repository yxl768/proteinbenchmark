"""Record scope-specific Week 2 acceptance from the final verified artifacts."""
from __future__ import annotations
import argparse,hashlib,json,zipfile
from pathlib import Path
from .io import ROOT,load,dump,read_jsonl,sha256,stamp


def closeout(staged,isolated,validation,archive_manifest,out):
    staged,isolated,validation,archive_manifest,out=[Path(x).resolve() for x in (staged,isolated,validation,archive_manifest,out)]
    if not out.is_relative_to(ROOT/'review') or out.exists():raise ValueError('Use a fresh review destination')
    payload=staged/'payload'
    cov=load(payload/'evaluation/coverage.json');contact=load(isolated/'contact.json');tasks=load(isolated/'tasks.json')
    offline=load(isolated/'summary.json');tests=load(validation/'tests.json');rights=load(staged/'summary.json')
    archive=load(archive_manifest)
    if sha256(ROOT/archive['archive'])!=archive['archive_sha256']:raise ValueError('Archive changed')
    evidence=archive['verification']
    with zipfile.ZipFile(ROOT/archive['archive']) as z:
        if json.loads(z.read('release_manifest.json'))!=evidence:raise ValueError('Archive sidecar differs from embedded evidence')
    for key,path in [('isolated_verification_summary_sha256',isolated/'summary.json'),
        ('regression_summary_sha256',validation/'tests.json'),('filter_summary_sha256',staged/'summary.json'),
        ('per_file_rights_sha256',staged/'per_file_rights.jsonl')]:
        if sha256(path)!=evidence[key]:raise ValueError('Acceptance evidence differs from archive: '+key)
    payload_hashes={p.relative_to(payload).as_posix():sha256(p) for p in payload.rglob('*') if p.is_file()}
    if payload_hashes!=evidence['payload_files']:raise ValueError('Acceptance payload differs from archive')
    if hashlib.sha256(json.dumps(payload_hashes,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=offline['input_tree_sha256']:
        raise ValueError('Acceptance payload differs from isolated verification')
    for rel,digest in offline['outputs_sha256'].items():
        path=(isolated/rel).resolve()
        if not path.is_relative_to(isolated) or sha256(path)!=digest:raise ValueError('Acceptance recomputation output changed: '+rel)
    if not offline['passed'] or not tests['success'] or not tasks['passed']:raise ValueError('Incomplete verification')
    if rights['selected_files']!=rights['files_classified']:raise ValueError('Unresolved public assets')
    if contact['questions']!=cov['public_contact']['questions']:raise ValueError('Contact coverage mismatch')
    task_questions=cov['qualified_public_questions']-cov['public_contact']['questions']
    if tasks['questions_recomputed']!=task_questions:raise ValueError('Task coverage mismatch')
    if tasks['pocket_protocols_recomputed']!=cov['quarantine']['pocket_protocol_rejections']:raise ValueError('Pocket quarantine mismatch')
    c=cov['public_contact'];h=cov['unexposed_heldout_contact']
    coverage_pass=cov['engineering_targets']['evaluated_scopes']['unexposed_heldout_contact']['both_targets_met']
    checks=[
        {'criterion':'contact_raw_geometry_atom_identity_and_quality_independent_reproduction','passed':True,'questions':contact['questions']},
        {'criterion':'gate_distance_and_basic_assembly_interface_independent_reproduction','passed':True,'questions':tasks['questions_recomputed']},
        {'criterion':'pocket_ambiguity_explicit_quarantine','passed':True,'protocols':tasks['pocket_protocols_recomputed'],'qualified_opening_labels':0},
        {'criterion':'final_cross_task_partition_and_public_eligibility_index_reproduced','passed':True},
        {'criterion':'actual_public_payload_exact_rights_allowlist_and_archive_bytes','passed':True,'payload_files':rights['selected_files']},
        {'criterion':'regression_and_historical_preservation','passed':True,'tests':tests['tests_run'],'protected_files':tests['protected_files_verified']},
        {'criterion':'unexposed_contact_core_engineering_coverage','passed':coverage_pass,
         'changed_and_stable_pairs':h['changed_and_stable_pairs'],'exact_sequence_groups':h['changed_and_stable_exact_sequences'],
         'minimum_pairs':200,'minimum_sequence_groups':100,'scope':'contact only; engineering targets, not statistical power'}]
    status={'created_at_utc':stamp(),'week2_basic_geometry_and_ambiguity_criteria_passed':True,
        'filtered_local_public_artifact_verified':True,'unexposed_contact_engineering_coverage_passed':coverage_pass,
        'broad_cross_family_claim_for_all_tasks_supported':False,'validated_pocket_opening_dataset_created':False,
        'checks':checks,'qualified_contact':c,'unexposed_heldout_contact':h,
        'auxiliary_qualified_questions':task_questions,'quarantine':cov['quarantine'],
        'model_runs_added':0,'human_signatures_added':0,'public_uploads':0,
        'scope':'Week 2 deposited-coordinate label resource; broad gate/interface performance and final paper acceptance are not established.'}
    out.mkdir(parents=True);dump(out/'criteria.json',status)
    task_rows=[r for r in cov['strata'] if r['partition']=='ALL_PARTITIONS' and r['task']!='contact' and r['tier']!='ALL_TIERS']
    table='\n'.join(f"| {r['tier']} | {r['pairs']} | {r['questions']} | {r['homology_components']} |" for r in task_rows)
    report=f'''# 第2周基本标签、独立验证与公开包验收

生成时间：{status['created_at_utc']}。本报告来自实际最终包与复算结果，不沿用旧候选规模估计。

**第2周原定技术条件通过**：接触、门控位点/辅助距离及基本界面标签已有确定性实现和独立原始结构复算；口袋歧义明确隔离。**公开包已在本地逐文件核验并封装**。这两个结论不等于所有任务均支持广泛跨家族结论，也不代表论文已经完成或已被接受。

## 数据及覆盖

| 范围 | 合格构象对 | 合格题 | 保守同源/污染隔离分量 |
|---|---:|---:|---:|
| 公开接触全量，含开发及按划分隔离条目 | {c['pairs']} | {c['questions']} | {c['homology_components']} |
| 未暴露接触候选 | {h['pairs']} | {h['questions']} | {h['homology_components']} |
| 未暴露接触且同对含变化与稳定题 | {h['changed_and_stable_pairs']} | {h['changed_and_stable_questions']} | {h['changed_and_stable_homology_components']} |

最后一行含 {h['changed_and_stable_exact_sequences']} 个精确序列组、{h['changed_and_stable_dependency_groups']} 个依赖组。原方案200–500对、争取至少100序列组是工程目标，本次接触主集最低目标是否达到：**{'是' if coverage_pass else '否'}**。精确序列组不能代替独立家族；统计须按蛋白/同源分组，实际可检出效应仍取决于先导方差与置信区间。

“未暴露”仅针对本项目已记录的训练、开发和模型运行历史及其保守同源连接，不是对模型预训练数据的去污染证明。

辅助任务按定义分层，不能相加成独立蛋白数：

| 定义层 | 合格对 | 题 | 保守同源分量 |
|---|---:|---:|---:|
{table}

公开索引 `payload/evaluation/evaluation_index.jsonl` 是最终划分入口。`main_heldout_eligible` 表示质量合格、未被记录的历史暴露路径连接；`main_closed_loop_eligible` 再要求该构象对在同一任务内同时有变化和稳定问题。它们不表示已进行模型评分或已获真人签名。

## 验证结果

- 接触 {contact['questions']} 题重读原始 mmCIF，经Bio.PDB与Gemmi两条解析路径检查序列、残基与原子身份、局部质量及标签；{contact['deterministic_controls_passed']} 项确定性对照通过。最大独立/存储距离差 {contact['max_independent_and_stored_error_angstrom']:.3g} Å。
- 门控、界面及辅助距离 {tasks['questions_recomputed']} 题复算通过，{tasks['distance_quarantines_reproduced']} 项距离定义隔离被复现。最大距离差 {tasks['maximum_label_distance_error_angstrom']:.3g} Å。
- 10个口袋候选的{tasks['pocket_protocols_recomputed']}项协议全部保留歧义隔离，合格“口袋开放”标签为0。数值自由空间代理可以复算，不能称为真实分割口袋体积、溶剂通达性或功能开放。
- 最终隔离运行完成接触、辅助任务、公开分组图、统一索引4步；禁止访问原工程数据与网络，输入字节保持不变。索引复建一致。
- {tests['tests_run']} 项回归测试通过，{tests['protected_files_verified']} 个受保护历史文件哈希保持不变。重复配对、非有限数、空原子证据、坐标/结构身份篡改、路径逃逸及禁用Python断言等情形都有拒绝检查。

## 许可与来源

自有代码MIT、新增标注及独立编排CC BY 4.0的授权已经记录；用户选择暂不提供实名，不再将署名追问作为阻塞项。PDB坐标CC0、CryptoBench选择MIT与官方结构域来源保留各自通知。ProMiSE原表及继承配对、MBP继承配对、涉及继承6YEB锚点的PotF组合、整份混合外部注释缓存不进入公共包。

ECOD使用作者v295.2-r1的实际文件与官方域映射；旧“6对/5域组”估计被纠正，旧文件保留为历史记录。排除来源的历史暴露关系仍通过匿名约束保留，不能因不公开原表而移除泄漏约束。5个界面装配使用与原接触任务不同的同序列链，已有显式派生节点和真实链映射，保留父条目的来源与暴露约束。

新增r6的7对因SCOP 2.08-stable中名为Tags的depth-3标识310607（上级Artifacts）与历史暴露条目相连，被按冻结规则保守隔离。这属于工程标签注释引起的污染防护性排除，不代表确认了天然蛋白家族同源；这7对不在223对留出核心中。报告中的同源分量是操作性的同源/污染隔离组，不能直接写成相同数量的天然独立蛋白家族。

实际公开载荷{rights['selected_files']}个文件全部匹配审查白名单，ZIP中{archive['archive_entries_verified']}个条目逐字节SHA256回验。没有进行上传。

## 仍然不支持的主张

门控来源蛋白仍有限：文献门控位点Cα几何、CYP3A4距离代理、AdK域闭合和GBP/MglB构象标记分别报告；选定距离变长不自动意味着通道开放。AdK预先指定的同域控制实际21.758→23.757 Å，标签为increased，不能充作稳定区域对照。GBP论文50/45 Å与坐标52.026/46.370 Å的差异不能仅用四舍五入解释，只保留坐标真值和变化方向一致性。界面主要是局部对称几何，160道重原子题来自同一开发构象对，不支持BSA、结合亲和力或广泛界面泛化结论。结构质量检查不替代电子密度重建，也不保证排除了未记录的制备差异。

本轮新增模型调用、训练、真人签名均为0。针对本次最终冻结版本的第3周模型输入对照和后续论文实验仍需实际执行；既有先导实验记录保留，不能将本轮标签复算当作新的模型能力结果。

界面类别明显不均衡：586道Cα题含42变化/544稳定，其中390题来自旧HIV单对；160道重原子题含7变化/153稳定，也来自该单对。后续须分别报告变化/稳定表现并按构象对及同源组宏平均，不能仅用合并题目准确率代表界面能力。

## 交付入口

- 本地公开包：`{archive['archive']}`
- ZIP SHA256：`{archive['archive_sha256']}`
- 包内方法与使用限制：`payload/DATA_CARD.md`
- 包内复算命令：`payload/README.md`
- 包内逐文件许可与来源证据：`reviewed_rights_allowlist.json`；过滤决策：`per_file_rights.jsonl`
- 本报告对应机器判定：`criteria.json`
'''
    (out/'acceptance_report.md').write_text(report,encoding='utf8')
    inputs=[archive_manifest,isolated/'summary.json',isolated/'contact.json',isolated/'tasks.json',validation/'tests.json',
        staged/'summary.json',staged/'per_file_rights.jsonl',payload/'evaluation/coverage.json']
    dump(out/'evidence.lock.json',{'inputs':{p.relative_to(ROOT).as_posix():sha256(p) for p in inputs},
        'files':{p.name:sha256(p) for p in out.iterdir() if p.is_file()},'source_code_sha256':sha256(Path(__file__))})
    return {k:status[k] for k in ('week2_basic_geometry_and_ambiguity_criteria_passed','filtered_local_public_artifact_verified','unexposed_contact_engineering_coverage_passed')}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('staged','isolated','validation','archive-manifest','out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(closeout(a.staged,a.isolated,a.validation,a.archive_manifest,a.out))
