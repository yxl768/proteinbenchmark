"""Reconcile the follow-up without promoting job notices or tool answers to LLM scores."""
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'review/followup_20261120'
DOC = ROOT / 'docs/md_reaudit_20261114/EXPERIMENT_STATUS_20261120.md'
NEW = ['strict_unselected_states_20261119', 'strict_unselected_remaining_20261119',
       'strict_unselected_final_20261119/ecod_prefilter', 'strict_unselected_recovery_20261119']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(s) for s in (ROOT / path).read_text(encoding='utf-8').splitlines()]


def save(path, value):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def reconcile():
    old = load('review/completion_20261119/strict_screen_latest.json')
    files = dict(old['source_files_sha256'])
    old_rows = []
    for name, h in files.items():
        assert sha(ROOT / name) == h
        old_rows += rows(name)
    old_keys = {r['candidate']['physical_sampling_sha256'] for r in old_rows}
    old_pairs = {tuple(sorted((r['candidate']['apo'], r['candidate']['holo']))) for r in old_rows}
    assert len(old_keys) == 1189 and len(old_pairs) == 386
    new_rows = []
    batches = []
    for name in NEW:
        path = 'review/' + name + '/geometry_cases.jsonl'
        rr = rows(path)
        files[path] = sha(ROOT / path)
        new_rows += rr
        s = load('review/' + name + '/summary.json')
        assert s['complete'] and s['admitted_strict_sites'] == s['complete_grid_sites'] == 0
        assert s['fixed_sites'] == len(rr)
        batches.append(dict(name=name, parents=s['qualified_parents'], explicit_sites=len(rr), strict_positives=0))
    parent_keys = {r['candidate']['parent_physical_sampling_sha256'] for r in new_rows}
    new_pairs = {tuple(sorted((r['candidate']['apo'], r['candidate']['holo']))) for r in new_rows}
    assert len(parent_keys) == len(new_pairs) == 94
    assert len(new_rows) == len({r['candidate']['site_sampling_sha256'] for r in new_rows}) == 129
    assert not parent_keys & old_keys and not new_pairs & old_pairs
    samples = []
    for name in NEW[:2] + ['strict_unselected_final_20261119']:
        path = 'experiments/' + name + '/source_sample.json'
        samples += load(path)
        files[path] = sha(ROOT / path)
    source_keys = {r['physical_sampling_sha256'] for r in samples}
    accessions = {r['uniprot_id'] for r in samples}
    assert len(samples) == len(source_keys) == 4158 and len(accessions) == 1949
    recovered = load('experiments/strict_unselected_recovery_20261119/source_sample.json')
    assert {r['physical_sampling_sha256'] for r in recovered} <= source_keys
    refinement = load('review/strict_fixed_site_20261119/summary.json')
    equivalence = load('review/strict_fixed_site_20261119/grid_equivalence_summary.json')
    assert refinement['parent_specs'] == 53 and refinement['site_specs'] == 82
    assert refinement['final_admitted_sites'] == 0 and equivalence['passed'] and equivalence['conditions'] == 24
    qualified = load('experiments/fixed_roi_blind_20261119/qualified_cases.json')
    measurements = rows('review/fixed_roi_blind_20261119/measurements.jsonl')
    assert len(qualified) == len({r['candidate']['conservative_family'] for r in qualified}) == 6
    assert len(measurements) == 144
    assert {r['candidate']['site_sampling_sha256'] for r in qualified} <= {r['candidate']['site_sampling_sha256'] for r in new_rows}
    assert all(r['admitted'] and r['independent_aperture']['passed'] and
               r['geometry']['classification'] == 'evidence_insufficient' and not r['chemical_reasons'] for r in qualified)
    raw_lock = load('experiments/fixed_roi_blind_20261119/raw_inputs.lock.json')
    for name, h in raw_lock['files'].items():
        assert sha(ROOT / name) == h
    exposure = load('experiments/fixed_roi_blind_qa_20261119/family_exposure.json')
    assert len(exposure['families']) == 6
    files['experiments/fixed_roi_blind_qa_20261119/family_exposure.json'] = sha(ROOT / 'experiments/fixed_roi_blind_qa_20261119/family_exposure.json')
    result = dict(source_accessions=1949, source_specs=4158, qualified_parent_specs=94,
        explicit_sites=129, strict_opening_positive_sites=0, new_strict_full_grids=0,
        cumulative_geometry_specs=len(old_keys | parent_keys), cumulative_unordered_PDB_pairs=len(old_pairs | new_pairs),
        old_new_parent_overlap=0, old_new_pair_overlap=0, batches=batches,
        strict_preflight_reasons=dict(Counter(r.get('reason', 'measured') for r in new_rows)),
        explicit_instance_refinement=dict(parents=53, sites=82, new_physical_specs=0, admitted=0,
            unique_instance_preflight_equivalence=load('review/strict_fixed_site_20261119/equivalence_summary.json'),
            full_grid_equivalence=equivalence),
        continuous_panel=dict(pairs=6, families=6, sensitivity_conditions=144, strict_opening_positives=0,
            raw_coordinate_files_verified=len(raw_lock['files']), family_exposure_sha256=files['experiments/fixed_roi_blind_qa_20261119/family_exposure.json']),
        science_thresholds_changed=False, source_files_sha256=files)
    save('review/followup_20261120/strict_and_continuous_reconciliation.json', result)
    return result, qualified


def main():
    # Keep the earlier report reproducible. Once an archive has been scored the
    # live report must be built from its recorded answers and scheduler receipt.
    if (OUT / 'before_remote_scoring/completion_summary.json').is_file():
        from evaluation.report_scored_followup_20261120 import main as publish_scored_status
        return publish_scored_status()
    assert sha(ROOT / '同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md') == 'e337320e36460e75cf049ba05ec9ab85dd10e293063874336241b364787f3e2d'
    assert sha(ROOT / 'docs/md_reaudit_20261114/source_guide_20261116.md') == '911e0c128bbd886ec09168fa1a44109c9e0899b502568d3b4a244bca99223ed4'
    previous_report = ROOT / 'docs/md_reaudit_20261114/EXPERIMENT_STATUS_20261119.md'
    assert sha(previous_report) == '232aaebbe589db4273cac4006df103e6ef25b6efc34c4e6977d1227f93b784e8'
    science, cases = reconcile()
    tool = load('review/fixed_roi_tool_20261120_v2/scored_summary.json')
    controls = load('review/fixed_roi_tool_20261120_v2/independent_controls.json')
    assert tool['complete'] and tool['complete_correct'] == 36 and controls['all_SE3_exact']
    obsolete = dict(old_PDB='8ST5', paired_PDB='8ST6', accession='A8AWU7',
        candidate_id='c51035f5ba958b2e799fa0d802cbd7bc2c4685a2813cf33b0f941d3ce9f34594',
        official_status='Obsolete', obsolete_date='2025-11-26', superseded_by='9Q5E',
        official_sources=['https://www.rcsb.org/structure/removed/8ST5', 'https://www.rcsb.org/structure/9Q5E'],
        checked_on='2026-11-20', disposition='Old frozen source excluded as obsolete, not a geometric negative. Original source/metadata snapshots are unchanged. Replacement needs a separate prospective acquisition and construct/ligand/family/atom revalidation; no silent PDB substitution.',
        replacement_screened=False, new_model_outputs=0)
    save('review/followup_20261120/obsolete_source_8ST5.json', obsolete)
    prior_obsolete = [dict(old_PDB=pdb, official_status='Obsolete', obsolete_date=date,
        superseded_by=replacement, official_source='https://www.rcsb.org/structure/removed/' + pdb,
        checked_on='2026-11-20', replacement_screened=False, geometric_negative=False)
        for pdb, date, replacement in [('6O8V', '2026-08-05', '37BV'),
            ('6XRV', '2026-08-05', '37DS'), ('9CKN', '2026-05-13', '9Z3V')]]
    save('review/followup_20261120/obsolete_sources.json', dict(entries=[obsolete] + prior_obsolete,
        all_previously_unresolved_source_PDB_statuses_resolved=True,
        frozen_source_snapshots_unchanged=True, replacements_admitted=0))
    capsule = load('review/followup_20261120/tool_capsule_receipt.json')
    assert sha(ROOT / capsule['archive']) == capsule['sha256']
    replay_path = ROOT / 'review/followup_20261120/tool_capsule_replay.json'
    replay = load(replay_path.relative_to(ROOT)) if replay_path.exists() else None
    if replay:
        assert replay['recomputed'] and replay['complete_correct'] == replay['exact_numeric_answers_replayed'] == 36
        assert replay['files_verified'] == capsule['files'] - 1
    native = dict(job='20569634', remote_state_last_verified='COMPLETED', exit_code='0:0',
        remote_requests_completed=42, allocated_cpu_hours=17.42, gpu_hours=0,
        start='2026-11-19 18:55:50', end='2026-11-19 19:39:23',
        remote_archive_bytes=419013, remote_archive_sha256='7055f733215e38e30a3b3dbb71ed2328c3b3df40e87086a3f52c1e16ede40e8a',
        remote_archive_members=59,
        evidence='review/native_position_ablation_20261119/remote_completed_20569634.jpg',
        local_archive_present=(ROOT / 'review/native_position_ablation_20261119/received/np19_position_results.zip').exists(),
        local_scored_summary_present=(ROOT / 'review/native_position_ablation_20261119/scored_summary.json').exists(),
        current_local_scored_outputs=0,
        transfer_note='A complete temporary download/hash match was observed before the workspace/session change. No raw archive or score is present in the current H workspace; do not count that ephemeral observation as an available reproducible local result.')
    roi = dict(job='20570847', requests=36, questions=6, families=6,
        state='ENDED_NOTIFICATION_ONLY', notification_end='2026-11-20 05:13:00',
        evidence='SCOW dashboard notification read in the sidebar on2026-11-20; no final sacct/output-directory validation obtained in this continuation.',
        remote_actual_outputs_currently_verified=None, current_local_retrieved_outputs=0, current_local_scored_outputs=0,
        cpus=32, gpus=0, wall_limit='24:00:00', partition='freecpuQ',
        generation_and_scoring_protocol_unchanged=True,
        technical_pre_generation_failures=[dict(job='20569775', reason='QOSMaxSubmitJobPerUserLimit for six-task array'),
            dict(job='20570322', reason='Plain uploaded launch script SHA mismatch; stopped before inference')])
    status = dict(asof=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        original_MD_and_historical_scores_unchanged=True, strict=science,
        fixed_tool=dict(requests=36, correct=36, independent_families=6, language_model_calls=0,
            summary='review/fixed_roi_tool_20261120_v2/scored_summary.json', SE3_exact_pairs=6),
        native_position=native, ROI_QA=roi, obsolete_source=obsolete,
        remaining_prior_source_metadata=[], resolved_obsolete_source_PDB=[obsolete] + prior_obsolete,
        replacement_acquisition_pending=['9Q5E', '37BV', '37DS', '9Z3V'],
        fixed_tool_capsule=capsule, fixed_tool_capsule_replay=replay,
        browser_block=dict(stopped=True, reason='Automatic safety review could not reliably determine the current Windows browser URL; computer-use input was stopped.', further_browser_actions_after_block=0))
    save('review/followup_20261120/completion_summary.json', status)
    previous_progress = ROOT / 'review/followup_20261119/progress.json'
    snapshot = ROOT / 'review/followup_20261120/previous_progress_20261119.json'
    if not snapshot.exists():
        snapshot.write_bytes(previous_progress.read_bytes())
    save('review/followup_20261119/progress.json', dict(asof=status['asof'],
        superseded_status='review/followup_20261120/completion_summary.json',
        new_accessions=1949, new_source_specs=4158, qualified_parent_specs=94, explicit_sites=129,
        strict_opening_positives=0, continuous_geometry=science['continuous_panel'],
        fixed_tool=status['fixed_tool'], native_position=native, ROI_QA=roi,
        source_metadata_unresolved=[], source_metadata_resolved_obsolete=[obsolete] + prior_obsolete,
        old_scores_and_original_MD_unchanged=True))
    family_rows = '\n'.join('| ' + ' | '.join([c['candidate']['uniprot_id'],
        c['candidate']['holo'] + '/' + c['candidate']['apo'], c['candidate']['ligand'],
        c['candidate']['conservative_family']]) + ' |' for c in cases)
    condition_names = dict(full_atoms='完整目标链重原子', facts='明确派生事实', swapped_facts='事实 A/B 交换',
        se3_full_atoms='完整重原子＋刚体变换', sequence='逐题完整序列', missing_B_facts='缺失 B 几何事实')
    tool_rows = '\n'.join(f"| {condition_names[r['condition']]} | {r['complete_correct']}/{r['n']} |" for r in tool['by_condition'])
    replay_text = ('已在独立目录从解压包重新计算并评分，36 条响应逐题数值完全重放，27 个输入／代码文件的字节数与哈希全部通过。'
                   if replay else '解压重放尚待核验，不记为已完成。')
    text = f'''# 原方案 E1–E6 实验与缺项更新：2026-11-20

**本轮补充了 6 个新独立家族的连续口袋几何、144 个敏感性条件，以及同题固定工具对照 36/36。新增口袋 LLM 作业 20570847 已有结束通知，但尚未核对退出状态、取回和评分；原生位置编号对照 42/42 已远端生成，当前 H 盘没有可复核结果包，仍未评分。严格开闭新增阳性家族仍为 0。**

本版分别报告接触、入口、连续口袋、严格复合开闭和界面，不合并准确率。原研究方案、原讲解及旧报告未修改；[上一版](EXPERIMENT_STATUS_20261119.md) 的实际模型分数保留。原方案 SHA-256：`e337320e36460e75cf049ba05ec9ab85dd10e293063874336241b364787f3e2d`。

## 1. 新增家族究竟完成了什么

原文优先评估固定入口距离、连通体积等连续量。下面 6 对通过构建体、局部完整重原子／CCD／占有率、化学状态、伙伴与家族隔离检查，且每组只保留一个明确位点。合格对的 12 个原始坐标文件哈希复核通过，另核对了被排除溶剂控制的 2 个文件；原独立入口复算通过，两种对齐、链／装配、两种网格及三种探针共 **144 个条件**完成。

| Accession | 两态 PDB | 固定配体位点 | 保守家族 |
|---|---|---|---|
{family_rows}

这些是基于既有小入口变化筛查选出的新家族连续量面板，选样具有适应性；没有使用模型输出选样。家族与此前 benchmark 开发／问答暴露隔离，不声称排除了公共模型预训练。6 对的原严格分类都保持 `evidence_insufficient`，不能写成新增 6 个严格打开阳性。配体定义几何参照不等于功能、亲和力或可成药性证明。

[全部几何](../../review/fixed_roi_blind_20261119/measurements.jsonl) · [准入及独立复算](../../experiments/fixed_roi_blind_20261119/qualified_cases.json) · [未来划分应排除的 6 家族](../../experiments/fixed_roi_blind_qa_20261119/family_exposure.json)

## 2. 同题固定工具实验：已生成和评分 36/36

程序只读取 36 个已冻结请求的题面和元数据。坐标题从题目中完整重原子表重算，采用独立的最近原子距离与六邻域连通分量实现；不读取旧几何结果或私有答案生成响应。事实题使用显式输入，序列题返回几何未知，缺失 B 时只保留 A 的可用测量。每题输出 8 个字段，入口、体积及差值按原文定义，未补原子或裁剪目标链。

| 条件 | 完整正确 |
|---|---:|
{tool_rows}

评分直接抽取原冻结 LLM 校验器的严格 JSON、字段类型与数值容差 AST，未改原评分文件。**36 个请求对应 6 道问题／6 家族**，包含 12 个坐标请求、24 次状态级网格计算。最终完整原子体积、可达性及体积差与原标准答案完全相同，距离最大差小于 0.0005 Å，为题目要求的三位小数舍入；6/6 对刚体变换响应数值完全一致。

初版按绝对坐标计算球面边界，36/36 在原容差内正确，但精确 SE(3) 数值一致仅 1/6，最大体积差 1 Å³。已另行冻结并实跑 v2：在 0.5 Å 网格上用整数偏移平方和 ≤144 判断同一个 6 Å 球，消除精确边界处的浮点消减误差。病例、输入、障碍半径、对齐、探针、标签、评分条件均不变；初版答案与失败的精确一致性记录保留，未修改 LLM 回答。

最终程序用时约 **{tool['runtime']['elapsed_seconds']:.2f} 秒**，进程 CPU 约 **{tool['runtime']['process_cpu_seconds']:.2f} 秒**，0 GPU 小时。这是 E4 的固定程序基线，语言模型调用和 agent 调用均为 0；不能当作 Qwen 的 36 条结果，也不能替代 agent 比较。

[协议和数值修正](../../experiments/fixed_roi_tool_20261120_v2/protocol.json) · [原始工具输出](../../review/fixed_roi_tool_20261120_v2/answers.jsonl) · [逐题评分](../../review/fixed_roi_tool_20261120_v2/per_request.jsonl) · [评分汇总](../../review/fixed_roi_tool_20261120_v2/scored_summary.json) · [精确 SE(3) 核验](../../review/fixed_roi_tool_20261120_v2/independent_controls.json) · [保留的初版问题](../../review/fixed_roi_tool_20261120/independent_controls.json)

[固定工具内部复算包](../../{capsule['archive']}) 含 28 个文件、{capsule['bytes']:,} 字节，SHA-256 `{capsule['sha256']}`。{replay_text}重放器直接使用哈希锁定的原判分函数检查结果，不依赖评分子进程的汇总文件；早期资料包验证的落盘失败记录保留。包内含本地复核用私有标准答案，未上传待评模型，不是公开测试集发行包。[重放回执](../../review/followup_20261120/tool_capsule_replay.json)

## 3. 严格口袋扩查与来源问题

另冻结 **1,949 个 accession／4,158 个来源规格**，去掉来源 cryptic 标志的获取限制，但不把该标志当作真值。8 个域注释网络异常候选另行恢复，属于同一来源范围，未额外增加 8 个新来源。94 个新物理构象对的 129 个明确位点进入原几何前置检查，**严格复合开闭新增准入为 0**；该严格批次完整敏感性网格新增为 0，不能与上面连续量的 144 个条件混计。

对既定历史筛查范围按物理采样键和无序 PDB 对去重，累计 **{science['cumulative_geometry_specs']:,} 个物理规格／{science['cumulative_unordered_PDB_pairs']} 对**。新增 94 个父规格与旧 1,189 个无交叉。另将此前 53 个父规格的配体多实例展开为 82 个明确位点复核，未增加物理对数，新增准入也是 0。34 个单实例前置结果保持一致，另一个被化学状态排除的代码控制在原／派生实现中全部 24 条件完全相同；它不计入新增科学样本。

最后一个新范围元数据例外 **8ST5** 现已查明：RCSB 官方记录其于 **2025-11-26 废弃，由 9Q5E 替代**。原候选为 8ST6/8ST5、A8AWU7，作为废弃来源保留排除记录，不算几何阴性；9Q5E 尚未重新筛查，不能直接替换入冻结题集。[8ST5 官方废弃记录](https://www.rcsb.org/structure/removed/8ST5) · [9Q5E 官方条目](https://www.rcsb.org/structure/9Q5E)

旧范围的三个元数据异常也已通过官方记录查明：

| 废弃 PDB | 废弃日期 | 官方替代条目 |
|---|---|---|
| [6O8V](https://www.rcsb.org/structure/removed/6O8V) | 2026-08-05 | 37BV |
| [6XRV](https://www.rcsb.org/structure/removed/6XRV) | 2026-08-05 | 37DS |
| [9CKN](https://www.rcsb.org/structure/removed/9CKN) | 2026-05-13 | 9Z3V |

四个例外从“元数据原因未明”更新为“废弃来源”，均不当作几何阴性，旧来源快照和历史排除记录保留。9Q5E、37BV、37DS、9Z3V 尚未作为新获取批次完成准入；本轮未用替代条目重写原题集或增加新家族计数。第三批空 taxonomy 字段的序列化恢复，以及将同一个必要 ECOD 条件提前执行，均保留技术修正记录；完成计数来自替代流程，不把中止的原域获取流程写成全部完成。所有几何阈值与严格标签未改，也不声称已穷尽整个 PDB。

[去重、分批计数和原始哈希](../../review/followup_20261120/strict_and_continuous_reconciliation.json) · [四个废弃条目处置](../../review/followup_20261120/obsolete_sources.json)

## 4. 远端状态：完成生成、结束通知和已评分分别记账

| 实验 | 远端已知状态 | 当前可复核的本地状态 |
|---|---|---|
| 原生位置编号对照，20569634 | 42/42 完成；`COMPLETED/0:0`；11 月 19 日 18:55:50–19:39:23；17.42 CPU 核时 | 原始 ZIP 当前未在 H 工作区找到，已评分 0/42 |
| 6 家族连续口袋 Qwen3.5-9B，20570847 | 侧边栏通知 11 月 20 日 05:13:00 运行结束 | 尚未核对最终退出状态、36 个输出／全部分片、取回和评分；本地 0/36 |
| 同题固定程序 | 本地已实际运行 | 36/36 已评分，不计为 LLM |

20570847 的提交配置为原固定 Qwen3.5-9B 权重、CPU FP32／32 线程、完整题面、131,072 输入上限与 256 输出预算，6 个逻辑分片在一个 24 小时作业内顺序执行；实际生效配置尚待运行文件核对。仅调度方式在生成前因数组 QOS 限制调整；模型、输入和评分规则未改。前两次技术启动失败分别是数组提交限额和上传脚本哈希不符，均保留为生成前失败，未作为模型回答计分。

原生 42 条是既有 6 段合成 JSON／可见事实控制在官方默认位置与准备位置条件下的诊断，新增独立蛋白题和家族数均为 0。输入／输出 token 及位置轨迹仍需取回逐条验证后才能报告分数或改进结论。远端原生归档为 419,013 字节，59 个成员，SHA-256 `7055f733215e38e30a3b3dbb71ed2328c3b3df40e87086a3f52c1e16ede40e8a`。上次曾观察到完整临时下载及哈希一致，但当前 H 工作区没有原始结果包和评分产物，故不把临时下载观察记作可用的本地归档。

[当前机器状态](../../review/followup_20261120/completion_summary.json) · [原生完成与归档回执截图](../../review/native_position_ablation_20261119/remote_completed_20569634.jpg)

## 5. E1–E6 逐项结果与缺项

| 原实验 | 已经实跑并完成的主要结果 | 仍缺或结论边界 |
|---|---|---|
| E1 核心能力 | 接触主集 223 对／2,006 题／132 组；9B 4,012 个单态输出，接触 PairAcc 33.89%；27B／Prot2Chat 子集；排序、合取、界面角度等 298 条已评分；入口与原生多链既有面板已实跑 | 新连续口袋的 36 条 LLM 尚未取回评分；新严格开闭家族隔离盲测仍缺 |
| E2 输入消融 | 既有序列、坐标、事实、替代构象、单／双态与缺失控制；24 条原生纯文本／序列／结构读出校准已评分；新工具六条件全部完成 | 42 条位置编号对照未评分；新增口袋六条件 LLM 的逐题比较未完成 |
| E3 必要对照 | 既有交换、SE(3)、重编号、匿名化与 A/A；新固定工具 6/6 刚体变换数值一致，序列未知与缺失处理均合格 | 新口袋 LLM 尚无可评分回答；原生既有无效格式回答不能作可靠输出一致性证据 |
| E4 工具作用 | 既有同题固定流程／真实 agent；新七题固定流程 7/7，agent 6/7、14 次工具调用；本轮连续口袋固定程序 36/36 | 新六家族仍缺直接 LLM、固定工具与 agent 的完整同题对照 |
| E5 表示瓶颈 | ESM3／DPLM2 探针、重建和学习曲线；完整原生多链 5 家族、含 3 个异源复合物面板；CDK2/cyclin A 99 条已生成评分但全为无效严格 JSON | 42 条新诊断未评分；现有失败不能唯一归因于结构编码器，也未证明广泛多链泛化 |
| E6 迁移与改进 | 四组训练×三种子、768 次更新、2,912 条评测完成；完整证据分数没有稳定收益 | 本轮没有新训练；未完成新严格口袋家族迁移验证，也没有在新增 100 对开发集合上重训 |

E6 旧分数保持：基础 3.13%，单态 1.04±0.90%，配对 2.08±0.90%，配对＋不变性 1.56±0.00%，配对＋证据 1.56±0.00%。这是完成的负结果，不因未提升而改写成尚未跑。开发资源仍为 **100 对／1,024 题／21 组**，旧 E6 使用 57 对来源、575 训练题／31 验证题；更多同蛋白构象没有增加独立家族，也没有自动产生新训练。

## 6. 原八周任务完成到哪里

| 阶段 | 已完成 | 尚未补全／边界 |
|---|---|---|
| 第 1 周：来源与先导 | 先导、映射、排除记录；本轮 1,949 accession 的声明范围处理、废弃来源核验 | 严格开闭新独立家族仍无准入；整个 PDB 未穷尽 |
| 第 2 周：几何标签 | 接触、入口、界面、口袋复算；新 6 家族／144 条件及完整坐标题独立计算 | 无新增严格复合开闭阳性标签 |
| 第 3 周：接入与控制 | 多类模型及工具接入；原生完整多链输入；旧 24 条读出校准；新工具序列／事实／缺失／SE(3) 对照 | 新口袋模型对照和 42 条原生位置诊断尚待评分 |
| 第 4 周：扩大与冻结 | 开发 100 对／1,024 题；主集与家族划分；6 家族 36 个连续口袋请求冻结 | 严格新开闭家族盲测仍空；6 新家族之后必须进入排除登记 |
| 第 5 周：主评测与工具 | 既有主评测、298 条组合题、入口强基线／agent；本轮固定工具 36/36 | 20570847 的取回、评分和新同题 agent 比较未完成 |
| 第 6 周：表示诊断 | 表示探针、结构重建、学习曲线、多链运行及旧读出诊断 | 新位置诊断未评分；不唯一定位全部失败原因 |
| 第 7 周：训练与复核 | E6 四组×三种子、AI 复核与独立坐标核验；本轮严格来源和几何对照 | 无新严格口袋家族迁移结论，无人工专家签名；用户已授权以 AI 复核继续 |
| 第 8 周：整理复现 | 旧原始结果、哈希、数据卡、100 对复算包；本轮工具协议、两版本回答、评分及状态报告 | 新远端结果尚未形成可复核本地包；未执行对外发布／投稿 |

这是原文任务阶段的完成核验，不表示实际经过八周，也不表示全部科学目标已经达标。MD 轨迹与视觉轨保持原文可选扩展的地位。

## 7. 本地复现与下一项实际动作

```powershell
# 已生成工具结果的严格评分重放
.\\.encoder_venv\\Scripts\\python.exe -m evaluation.fixed_roi_tool_20261120_v2 score
# 本版数据去重、锁及状态报告重算
.\\.encoder_venv\\Scripts\\python.exe -m evaluation.report_followup_20261120
```

下一步须在远端核对 20570847 的 `sacct`、六个 `completion.json` 与 36 个原始响应，再运行 `collector.py roi` 归档；同时取回 `np19_position_results.zip`，核对上述哈希后运行原冻结评分器。当前电脑操作被自动安全检查停止，原因是无法可靠确认浏览器网址，未继续输入或改走私有网页接口。研究原始分数和未完成项均按实际证据记录。
'''
    DOC.write_text(text, encoding='utf-8')
    assert sha(previous_report) == '232aaebbe589db4273cac4006df103e6ef25b6efc34c4e6977d1227f93b784e8'
    save('review/followup_20261120/report_receipt.json', dict(report=DOC.relative_to(ROOT).as_posix(),
        sha256=sha(DOC), implementation_sha256=sha(__file__), old_report_unchanged=True))
    print(json.dumps(dict(report=str(DOC), strict_specs=science['cumulative_geometry_specs'],
        physical_pairs=science['cumulative_unordered_PDB_pairs'], fixed_tool_correct=tool['complete_correct'],
        native_scored=0, roi_scored=0), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
