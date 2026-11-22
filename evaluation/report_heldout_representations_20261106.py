"""Render the completed heldout representation results and remaining QA gaps."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from conformation_grounding.io import ROOT, dump, load, sha256, stamp
from evaluation.offline_representation import require, verify_files, freeze_files

BASE = ROOT / 'experiments/heldout_representations_20261106'
REVIEW = ROOT / 'review/heldout_completion_20261106'
DOC = ROOT / 'docs/heldout_representations_20261106'
NAMES = {
    'esm3': 'ESM3 结构编码器',
    'dplm2_multimodal': 'DPLM2 序列＋结构隐藏表示',
    'dplm2_tokenizer': 'DPLM2 结构分词器',
    'dplm2_sequence': 'DPLM2 纯序列',
    'sequence': '序列位置＋氨基酸对照',
    'esm3_shuffled_labels': 'ESM3 训练标签打乱',
    'distance': '坐标距离正对照',
}


def metric(value):
    return f"{100*value['mean']:.2f}% [{100*value['ci95'][0]:.2f}, {100*value['ci95'][1]:.2f}]"


def plot(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = ['ESM3 encoder', 'DPLM2 multimodal', 'DPLM2 tokenizer', 'DPLM2 sequence',
              'Sequence control', 'ESM3 shuffled labels', 'Distance control']
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True, layout='constrained')
    for ax, subset, title in zip(axes, ('all', 'changed'), ('All 2,006 questions', '672 contact-change questions')):
        for i, track in enumerate(NAMES):
            m = report['seed_aggregates'][track+'_linear'][subset]
            point, lo, hi = 100*m['mean'], 100*m['ci95'][0], 100*m['ci95'][1]
            color = '#2063A5' if i < 3 else '#C07130' if i == 5 else '#687785'
            ax.errorbar(point, i, xerr=[[point-lo], [hi-point]], fmt='o', capsize=3, color=color)
            ax.text(min(point+2, 86), i-.18, f'{point:.1f}%', fontsize=8, color=color)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlim(-3, 104)
        ax.set_xlabel('Group-macro paired accuracy (%)')
        ax.set_title(title, fontsize=11)
        ax.grid(axis='x', alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle('Frozen linear probes on the full heldout cohort', fontsize=14)
    (DOC / 'figures').mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(DOC / 'figures' / ('heldout_probes.'+ext), dpi=180, bbox_inches='tight')
    plt.close(fig)


def missing_runs():
    packets = {
        'week3_strong_20261029': '27B development: direct, fixed tools, agent',
        'week3_native_20261029': 'Prot2Chat development controls',
        'strong_evaluation_20261027': '27B heldout diagnostic',
        'native_evaluation_20261027': 'Prot2Chat native-eligible heldout and controls',
    }
    rows = []
    for packet, description in packets.items():
        path = ROOT / 'deliverables' / packet / 'packet.lock.json'
        lock = load(path)
        for name, run in lock['runs'].items():
            if packet.endswith('evaluation_20261027') and run['pool'] != 'main_heldout':
                continue
            evidence = []
            for parent in ('runs', 'review'):
                for file in (ROOT / parent).rglob('responses.jsonl'):
                    if name in file.parts:
                        evidence.append(file)
            ids = set()
            for file in evidence:
                from conformation_grounding.io import read_jsonl
                ids.update(r['request_id'] for r in read_jsonl(file) if r.get('request_id') in set(run['request_ids']))
            rows.append({'run': name, 'description': description, 'pool': run['pool'], 'cohort': run['cohort'],
                         'expected_requests': len(run['request_ids']), 'locally_present_response_ids': len(ids),
                         'missing_local_response_ids': len(set(run['request_ids'])-ids),
                         'status': 'NO_IMPORTED_RESPONSES' if not ids else 'NEEDS_VALIDATION',
                         'accuracy': None, 'packet_lock_sha256': sha256(path),
                         'local_evidence': [p.relative_to(ROOT).as_posix() for p in evidence]})
    return rows


def main():
    verify_files(BASE / 'scored')
    verify_files(REVIEW / 'audit')
    report = load(BASE / 'scored/summary.json')
    audit = load(REVIEW / 'audit/summary.json')
    encoders = {name: load(BASE / ('encoding_'+name) / 'summary.json') for name in ('esm3', 'dplm2')}
    verify_files(BASE / 'encoding_esm3_se3')
    se3 = load(BASE / 'encoding_esm3_se3/summary.json')
    log = (REVIEW / 'regression.log').read_text(encoding='utf8')
    require(log.rstrip().endswith('OK'), 'Regression suite did not pass')
    test_line = next(line for line in log.splitlines() if line.startswith('Ran ') and ' tests in ' in line)
    tests = int(test_line.split()[1])
    pending = missing_runs()
    require(all(r['locally_present_response_ids'] == 0 for r in pending), 'New QA results need evaluation and an updated report')
    dump(REVIEW / 'missing_QA_runs.json', {'checked_at_utc': stamp(), 'runs': pending,
         'remote_state': 'No usable authenticated HPC session obtained. Last observed page was login; latest verified 27B staging attempts failed DNS before GPU submission.',
         'full_27B_heldout': 'No full 223-pair execution is claimed; the existing strong packet covers only the frozen 32-pair diagnostic cohort.',
         'paid_API_budget_USD': 0, 'historical_remaining_GPU_seconds': 12625,
         'requires_live_sacct_before_submission': True})
    DOC.mkdir(parents=True, exist_ok=True)
    plot(report)
    lines = ['# 正式留出表示实验补跑（2026-11-06）', '',
        '已新增运行 ESM3 与 DPLM2 的真实冻结编码器，对主留出集全部 223 对构象、2,006 道题、132 个保守分组完成处理和评分。28 个读出头在提取留出表示之前训练并锁定，只用主开发集 57 对、606 题；没有用留出标签拟合、选种子或调参。', '',
        '**本报告是完整主留出集上的表示探针结果。27B 和 Prot2Chat 语言模型问答仍缺原始响应，准确率保持 `null`。** ESM3 编码器与 DPLM2 接收完整原生主链，而原有 9B 问答接收局部 Cα 文本，不能把它们当成同输入主榜直接排名。', '',
        '## 主结果', '',
        '主读出为预先固定的线性探针；三种子 MLP 均值为补充结果。PairAcc 要求同题 A/B 两态都正确，先在构象对内平均，再在保守组内平均，最后对组等权。所有不支持样本均留在 2,006 题分母内。', '',
        '| 表示/对照 | 线性：全部题（95% CI） | 线性：变化题（95% CI） | MLP 三种子：全部题 | MLP：变化题 |',
        '|---|---:|---:|---:|---:|']
    for track, name in NAMES.items():
        linear, mlp = report['seed_aggregates'][track+'_linear'], report['seed_aggregates'][track+'_MLP32_mean3']
        lines.append(f"| {name} | {metric(linear['all'])} | {metric(linear['changed'])} | {100*mlp['all']['mean']:.2f}% | {100*mlp['changed']['mean']:.2f}% |")
    lines += ['', '![主留出表示探针结果](figures/heldout_probes.png)', '',
        '区间来自固定预测上的 5,000 次保守组 bootstrap（seed=20261106），不包含重新抽样开发集、重新训练探针或模型选择的不确定性。672 道变化题与 1,334 道稳定题分开统计；完整稳定题、逐种子和配对差值见 summary.json 与 metrics.csv。', '',
        '## 覆盖率、失败与对照', '',
        f"- ESM3：{encoders['esm3']['pairs']}/223 对已处理，{encoders['esm3']['supported_samples']}/4,012 个状态输入支持，程序失败 {encoders['esm3']['technical_failure_pairs']} 对。",
        f"- DPLM2：{encoders['dplm2']['pairs']}/223 对已处理，{encoders['dplm2']['supported_samples']}/4,012 个状态输入支持，程序失败 {encoders['dplm2']['technical_failure_pairs']} 对。",
        f"- 两编码器共同支持 {report['common_support_questions']}/2,006 题。原始 mmCIF 逐项复查见 unsupported_questions.jsonl：相关主链原子占有率低于本轨固定要求的 1.0，故予以掩码；未降低标准、补造原子或从主分母删题。",
        '- 包含长度 1,158 的最长链，未截断。另提供只计长度不超过 1,024 的敏感性结果。',
        '- 纯序列特征在 A/B 两态相同，因此变化题 PairAcc 为 0。将每个探针的 A 态预测复制至 B 态，28 个预测层替换对照也全部为 0；该检查未新增编码器前向。',
        '- 直接距离作为正对照验证几何与评分管线；它使用任务定义中的距离，不能视作预训练蛋白模型能力。']
    for encoder, collision in report['endpoint_token_collisions'].items():
        lines.append(f"- {encoder}：{collision['supported_changed_questions']} 道支持的变化题中，{collision['both_endpoint_tokens_identical']} 道的两个查询端点 token 在 A/B 两态都相同。这是端点碰撞诊断，不代表整条蛋白表示相同或结构可逆。")
    comparisons = sum(r['compared_states'] for r in se3['head_predictions'].values())
    changes = sum(r['changed_predictions'] for r in se3['head_predictions'].values())
    lines += ['', '## 完整留出集上的追加 SE(3) 检查', '',
        f"主结果之后另行冻结一次随机正确旋转与平移（seed=20261106），作用于全部 223 对的 A/B 两态，共 {se3['forward_calls']} 次真实 ESM3 前向。{se3['geometry_states_checked']:,} 个状态的几何标签全部不变，最大距离漂移 {se3['maximum_CA_distance_drift_angstrom']:.3g} Å。去重后的 {se3['unique_query_tokens_compared']:,} 次查询残基 token 比较有 {se3['unique_query_tokens_changed']} 次变化；8 个正常/打乱标签探针的 {comparisons:,} 次预测比较有 {changes} 次变化。", '',
        '这是单次固定变换的追加数值稳定性诊断，不证明严格 SE(3) 不变性，也不参与选模型、调参或修改主结果。[独立协议与结果](../../experiments/heldout_representations_20261106/encoding_esm3_se3/summary.json)。']
    lines += ['', '## 协议与核验', '',
        '沿用开发实验的固定 64 维随机投影、400 步 BCE、学习率 0.1、L2=1e-4；线性头 65 参数，MLP32 为 2,113 参数，种子 7/17/27。训练权重对保守组、组内构象对和对内状态依次等权；标准化参数仅从开发特征计算。ESM3 使用结构分词编码器，DPLM2 使用冻结分词器与隐藏表示；没有运行这些模型的语言问答或生成。', '',
        '提取阶段只读取模型可见坐标、序列、路由信息和本地冻结权重；留出标签在独立评分阶段加入。开发/留出的题目、构象对、精确序列组、同源组和数据依赖组重叠均为 0。ESM3 查询优化与官方完整前向、DPLM2 包装与原模型前向各完成数值核对。', '',
        '此前已经分析过该留出集的 9B 结果，且本次协议是在此后建立，因此这是新增的次要表示实验，不宣称未经接触的预注册重复验证。保守同源/依赖分组也不等于经过认证的全部进化家族。', '',
        f"独立核对 {audit['saved_heads_checked']} 个保存的探针、{audit['training_normalization_arrays_checked']} 组训练标准化参数、{audit['independent_state_prediction_comparisons']:,} 次状态预测和 {audit['independent_macro_checks']} 个组宏平均值，全部一致；{tests} 项项目测试通过。没有为核验重新拟合探针。", '',
        f"ESM3 编码进程耗时 {encoders['esm3']['CPU_elapsed_session_seconds']:.1f} 秒，DPLM2 编码进程耗时 {encoders['dplm2']['CPU_elapsed_session_seconds']:.1f} 秒，均为 CPU 墙钟时间，两进程有并行区间。上传量 0 字节，新增 GPU 作业 0，付费 API 调用 0。", '',
        '## 仍未完成的问答实验', '',
        '| 实验 | 缺少原始响应 | 具体依赖 |',
        '|---|---:|---|',
        '| 27B 开发：直接 / 固定工具 / Agent | 456 / 48 / 48 | 算力中心登录、同版 55.59 GB 权重就位、实时预算核算 |',
        '| 27B 留出诊断 | 128 | 先完成开发试跑及成本实测；现有包只含 32 对/64 题，不是全主榜 |',
        '| Prot2Chat 开发原生问答与对照 | 20 | 恢复远端权重归档并完成模型加载 |',
        '| Prot2Chat 留出：原生 / 纯序列 / 替换及 SE(3) | 292 / 292 / 584 | 开发验收后，在固定原生可用的 16 对/146 题子集运行 |', '',
        '当前未取得可用的算力中心登录会话。27B 的两次已知 CPU 权重准备因远端域名解析失败退出；不在条件未变时重复提交。Prot2Chat 远端大部分分片已存在，本机已备好约 42 MB 补包，无须重新上传整个 17.48 GB 归档。历史剩余预算为 12,625 GPU 秒，必须在提交前重新读取 sacct 与排队预留；付费 API 预算为 0。详见 [集群操作](../../cluster/README.md)和[逐运行缺失清单](../../review/heldout_completion_20261106/missing_QA_runs.json)。', '',
        '本机替代路径也已检查：没有 CUDA 设备，物理内存约 33.75 GB。按冻结 FP32 精度，Prot2Chat 的 8,030,261,248 个基础模型参数就需 32.12 GB，尚未计适配器、九个结构编码器、缓存和系统占用；27B 检查点约 55.59 GB。现有配置无法在本机按原协议完成这两条问答轨，未擅自降精度或替换模型。[本机资源证据](../../review/heldout_completion_20261106/local_resource_feasibility.json)。', '',
        '## 文件', '',
        '- [实验协议](../../experiments/heldout_representations_20261106/protocol.json)、[完整评分](../../experiments/heldout_representations_20261106/scored/summary.json)、[指标表](../../experiments/heldout_representations_20261106/scored/metrics.csv)。',
        '- [独立核验](../../review/heldout_completion_20261106/audit/summary.json)、[不支持题目证据](../../review/heldout_completion_20261106/audit/unsupported_questions.jsonl)、[端点 token 碰撞证据](../../review/heldout_completion_20261106/audit/endpoint_token_collision_evidence.json)。',
        '- [复现步骤](REPRODUCE.md)。含留出标签与逐题预测的私有文件只供评分分析，不进入模型运行包。', '']
    (DOC / 'REPORT.md').write_text('\n'.join(lines), encoding='utf8')
    completion = {'completed_at_utc': stamp(), 'local_representation_run': 'completed', 'all_missing_experiments_completed': False,
                  'new_QA_responses': 0, 'new_saved_heads': 28, 'regression_tests': tests,
                  'formal_heldout_questions': 2006, 'formal_heldout_pairs': 223, 'formal_heldout_groups': 132,
                  'missing_QA_requests_in_existing_packets': sum(r['missing_local_response_ids'] for r in pending),
                  'uploaded_bytes': 0, 'GPU_jobs': 0, 'paid_API_calls': 0,
                  'report_code_sha256': sha256(__file__),
                  'navigation_version_note': 'Root navigation documents are updated in this dated completion. Older completion manifests describe their historical bytes; frozen experiment inputs and outputs are unchanged.',
                  'score_lock_sha256': sha256(BASE / 'scored/results.lock.json'),
                  'SE3_lock_sha256': sha256(BASE / 'encoding_esm3_se3/results.lock.json'),
                  'audit_lock_sha256': sha256(REVIEW / 'audit/results.lock.json')}
    dump(REVIEW / 'completion.json', completion)
    names = [p.relative_to(ROOT).as_posix() for folder in (DOC, REVIEW) for p in folder.rglob('*') if p.is_file() and p.name != 'completion.lock.json']
    names += ['README.md', 'docs/INDEX.md', 'results/README.md', 'evaluation/README.md', 'cluster/README.md',
              'evaluation/heldout_representations_20261106.py', 'evaluation/score_heldout_representations_20261106.py',
              'evaluation/audit_heldout_representations_20261106.py', 'evaluation/report_heldout_representations_20261106.py',
              'evaluation/heldout_esm3_se3_20261106.py', 'tests/test_heldout_representations_20261106.py']
    freeze_files(ROOT, names, 'review/heldout_completion_20261106/completion.lock.json')
    print(completion, flush=True)


if __name__ == '__main__':
    main()
