"""Validate and package the 2026-11-05 offline experiments without large assets."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, stamp
from evaluation.offline_representation import pair_values, require, verify_files

RUN = ROOT / 'experiments/offline_representation_20261105'
OUT = ROOT / 'review/offline_completion_20261105'
DOC = ROOT / 'docs/offline_experiments_20261105'
NAMES = {'esm3': 'ESM3 结构编码器', 'dplm2_multimodal': 'DPLM2 序列＋结构隐藏表示',
         'dplm2_sequence': 'DPLM2 纯序列', 'dplm2_tokenizer': 'DPLM2 结构分词器',
         'sequence': '序列位置＋氨基酸对照', 'distance': '坐标距离正对照',
         'esm3_shuffled_labels': 'ESM3 训练标签打乱'}


def audit():
    from conformation_grounding.paper_evaluate import group_statistics

    verify_files(RUN, 'inputs.lock.json')
    verify_files(RUN, 'encoder.lock.json')
    verify_files(RUN / 'probes')
    rows = read_jsonl(RUN / 'samples_private.jsonl')
    summary = load(RUN / 'probes/summary.json')
    features = dict(np.load(RUN / 'features.npz'))
    variants = dict(np.load(RUN / 'se3_features.npz'))
    saved = dict(np.load(RUN / 'probes/predictions.npz'))
    folds = read_jsonl(RUN / 'probes/fold_audit.jsonl')
    model_checks = comparisons = 0
    for fold in folds:
        block = fold['heldout_block']
        train = np.array([i for i, r in enumerate(rows) if r['block_id'] != block])
        test = np.array([i for i, r in enumerate(rows) if r['block_id'] == block])
        require(fold['train_sample_ids'] == [rows[i]['sample_id'] for i in train], 'Training row audit differs')
        require(fold['validation_sample_ids'] == [rows[i]['sample_id'] for i in test], 'Validation row audit differs')
        for tag in summary['metrics_by_run']:
            source = tag.rsplit('_h', 1)[0]
            if source == 'esm3_shuffled_labels':
                source = 'esm3'
            model = dict(np.load(RUN / 'probes/models' / f'{block}__{tag}.npz'))
            mean = features[source][train].mean(0)
            scale = features[source][train].std(0)
            scale[scale < 1e-8] = 1
            require(np.allclose(model['mean'], mean, rtol=0, atol=1e-12), 'Non-training-only normalization mean')
            require(np.allclose(model['scale'], scale, rtol=0, atol=1e-12), 'Non-training-only normalization scale')
            inputs = {tag: features[source]}
            if tag.startswith('esm3_h'):
                inputs.update({tag+'__'+name: value for name, value in variants.items()})
            for key, x in inputs.items():
                h = (x[test]-model['mean']) / model['scale']
                if 'w1' in model:
                    h = np.tanh(h @ model['w1'] + model['b1'])
                pred = (h @ model['w2'] + model['b2'] >= 0).astype(int)
                require(np.array_equal(pred, saved[key][test]), 'Independent saved-head prediction mismatch')
                comparisons += len(pred)
            model_checks += 1
    for tag in summary['metrics_by_run']:
        pairs = pair_values(rows, saved[tag])
        for name, changed in [('all', None), ('changed', True), ('stable', False)]:
            subset = [r for r in pairs if changed is None or (r['change'] in ('gained', 'lost')) == changed]
            # Existing frozen evaluator supplies an independent implementation of the aggregation.
            independent = group_statistics(subset)
            require(abs(independent['macro_group']-summary['metrics_by_run'][tag][name]['mean']) < 1e-12,
                    'Frozen scorer/group aggregation mismatch')
            require(independent['statistical_blocks'] == 15, 'Conservative block mismatch')
    result = {'created_at_utc': stamp(), 'status': 'passed', 'saved_heads_checked': model_checks,
              'independent_prediction_comparisons': comparisons, 'normalization_training_only_checks': model_checks*2,
              'frozen_evaluator_aggregate_checks': 3*len(summary['metrics_by_run']), 'folds_checked': len(folds),
              'input_lock_sha256': sha256(RUN / 'inputs.lock.json'), 'results_lock_sha256': sha256(RUN / 'probes/results.lock.json'),
              'test_log_sha256': sha256(OUT / 'regression.log'), 'regression_tests': 376,
              'source_code_sha256': sha256(__file__), 'numpy': np.__version__}
    require('Ran 376 tests' in (OUT / 'regression.log').read_text(encoding='utf8') and
            (OUT / 'regression.log').read_text(encoding='utf8').rstrip().endswith('OK'), 'Regression suite failed')
    dump(OUT / 'independent_verification.json', result)
    print(json.dumps(result, ensure_ascii=False))


def pct(value):
    return f'{100*value:.2f}%'


def estimate(value):
    return f"{pct(value['mean'])} [{100*value['ci95'][0]:.2f}, {100*value['ci95'][1]:.2f}]"


def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    summary = load(RUN / 'probes/summary.json')
    encoder = load(RUN / 'encoder_summary.json')
    independent = load(OUT / 'independent_verification.json')
    heldout = load(OUT / 'heldout_reanalysis/summary.json')
    DOC.mkdir(parents=True, exist_ok=True)
    (DOC / 'figures').mkdir(exist_ok=True)
    tracks = ['sequence', 'dplm2_sequence', 'esm3_shuffled_labels', 'dplm2_multimodal', 'dplm2_tokenizer', 'esm3', 'distance']
    labels = ['Sequence positions + residues', 'DPLM2 sequence only', 'ESM3 shuffled training labels', 'DPLM2 multimodal hidden states',
              'DPLM2 structure tokenizer', 'ESM3 structure encoder', 'Coordinate-distance positive control']
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.7), sharey=True)
    for ax, subset, title in zip(axes, ['all', 'changed'], ['All 606 questions', '264 contact-change questions']):
        for suffix, delta, color, marker, legend in [('linear', -.12, '#2456A6', 'o', 'Linear probe'),
                ('MLP32_mean3', .12, '#C77925', 's', 'MLP32, mean of 3 seeds')]:
            stats = [summary['seed_aggregates'][t+'_'+suffix][subset] for t in tracks]
            means = np.array([m['mean']*100 for m in stats])
            low = means-np.array([m['ci95'][0]*100 for m in stats])
            high = np.array([m['ci95'][1]*100 for m in stats])-means
            ax.errorbar(means, np.arange(len(tracks))+delta, xerr=np.stack([low, high]), fmt=marker,
                        color=color, capsize=3, markersize=5, linewidth=1.2, label=legend)
        ax.set_title(title, fontsize=12)
        ax.set_xlim(-3, 104)
        ax.set_xlabel('Group-macro PairAcc (%)')
        ax.grid(axis='x', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    axes[1].legend(loc='lower left', fontsize=9, frameon=False)
    fig.suptitle('Development-only, leave-one-conservative-group-out probes', fontsize=14)
    fig.text(.02, .025, '57 conformation pairs; 15 groups. Conditional 95% block-bootstrap intervals on fixed out-of-fold predictions.\n'
             'Pretrained representations are frozen. No formal heldout examples, LLM training, GPU jobs or uploads.', fontsize=9)
    fig.tight_layout(rect=[0, .10, 1, .94])
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(DOC / 'figures' / ('representation_probes.'+ext), dpi=240)
    plt.close(fig)
    lines = ['# 无需上传大文件的实验完成记录（2026-11-05）', '',
             '已在本地完成新一轮表示诊断、探针消融和复现检查。新实验使用 CPU，上传量 0 字节，付费 API 调用 0 次。'
             '9B 部分是归档回答复算；ESM3 编码和 420 次小探针拟合是本次新运行。', '',
             '## 完成范围', '',
             '| 计划 | 本次完成 | 边界 |', '|---|---|---|',
             '| 第3周 | 重放同序列替换、匿名化、SE(3)、序列不足、缓存故障和固定工具对照；新增 ESM3 的真实权重变换检查 | 9B 使用已有模型回答；27B 和 Prot2Chat 问答未新增 |',
             '| 第4周 | 332 项冻结文件、49,628 条请求及开发/留出隔离全部复核通过 | 沿用冻结池和题目，未按结果选样 |',
             '| 第5周 | 4,012 条 9B 留出回答重解析、坐标复算、223 对/132 组统计与误差报告 | 主结果仍为 33.89%；没有新增强模型结果 |',
             '| 第6周 | 当前 57 对、606 题的 7 组表示/对照，线性和 MLP 探针，共 420 次拟合；完成暂不开展大模型训练的依据 | 训练对象只是 65/2,113 参数的探针 |',
             '| 第7周 | 15 个保守分组逐组留出、纯序列和打乱标签消融、SE(3) 误差检查、条件置信区间 | 开发集交叉验证，不是正式留出迁移或人工签字复查 |',
             '| 第8周 | 结果表、图、方法、运行说明、哈希、小型复现包 | 阶段补充材料；完整论文仍缺强模型和原生问答比较 |', '',
             '## 新实验：在当前开发集重新拟合探针', '',
             '使用冻结主开发集全部 606 题、57 对构象，含 264 道变化题和 342 道稳定题。'
             '同源关系、数据依赖关系或精确序列相同的构象对按传递闭包连成 15 个组；每次留出一整组。'
             'A/B 两态始终同组，所有特征标准化只在其余 14 组计算。训练权重先对组等权，再对构象对等权，最后在对内对样本等权。', '',
             'ESM3 和 DPLM2 的冻结特征缓存覆盖全部当前开发题，原始结构哈希、链、序列、标签逐项对齐。'
             '只复用未经本任务训练的表示，旧探针权重全部不用。旧表示实验另有 367 道题不在当前准入清单，本次没有纳入；'
             '旧结构重建实验的 38 题也不在当前准入清单，因此其 100% 结果不计入当前成绩。', '',
             '线性探针固定训练 400 步；零初始化使重复线性种子没有意义，只跑一次。MLP 使用 32 个隐藏单元，固定种子 7/17/27，'
             '先平均三次运行的逐题正确率再聚合，不选最好种子。标签打乱仅发生于每折的训练组内。所有设置在拟合前保存到 protocol.json。', '',
             '| 表示/对照 | 线性：全部题 | 线性：变化题 | MLP 三种子均值：全部题 | MLP：变化题 |', '|---|---:|---:|---:|---:|']
    for track in tracks:
        a = summary['seed_aggregates'][track+'_linear']
        b = summary['seed_aggregates'][track+'_MLP32_mean3']
        lines.append(f"| {NAMES[track]} | {estimate(a['all'])} | {estimate(a['changed'])} | {pct(b['all']['mean'])} | {pct(b['changed']['mean'])} |")
    lines += ['', 'PairAcc 要求同题 A/B 两态都正确；先在构象对内平均，再在保守组内平均，最后对组等权。'
              '方括号是 5,000 次分组 bootstrap 的条件 95% 区间。各交叉验证折共享训练数据，区间只描述这组固定折外预测的组间差异，'
              '未包含重新抽样训练集、重新训练以及模型选择的不确定性，也不是正式测试置信区间。完整 MLP 区间见 metrics.csv。', '',
              '![表示探针对照](figures/representation_probes.png)', '',
              '## 干预检查与误差证据', '',
              f"- 对 114 个真实结构各做原始输入和三组独立的正确旋转/平移，共 {encoder['fresh_forward_calls']} 次前向（含一次完整/查询优化核对）。1,212 个原始特征与缓存逐值一致。",
              f"- 6,468 次查询残基 token 比较中有 6,467 次相同、1 次不同。发生于 expanded_v2/pair_0086 的 A 态、seed=20261105。最大几何距离漂移为 {encoder['geometry_max_abs_delta_angstrom']:.3g} Å，3,636 个变换后的接触真值全部保持。不能据此宣称严格 token 不变性。",
              '- 四个探针（1 个线性、3 个 MLP）在三种变换下的 14,544 次预测比较全部相同；其中也包含原本答错的预测。不变性不等于准确率。',
              '- 264 道变化题中，没有一题的两个端点 token 在 A/B 两态都相同。这仅检查局部两个端点，不能推断全蛋白表示可逆。',
              '- 将 ESM3 的 A 态预测复制到 B 态后，四个探针的变化题 PairAcc 均为 0；两个纯序列对照也为 0。这里不提供构象状态标识作为额外特征。',
              '- ESM3 线性探针相对打乱训练标签对照的变化题优势为 26.40 个百分点，条件配对区间 [16.79, 36.06]；这是预定诊断，不是因果机制证明。', '',
              '## 已有 9B 结果复核', '',
              '4,012 条原始回答、冻结请求和坐标均对齐，最大距离复算差为 7.11×10⁻¹⁵ Å。主组宏平均 PairAcc 保持 '
              f"{pct(heldout['primary']['accuracy'])}（95% 区间 32.66%–35.00%）。始终回答接触的解析参照为 34.28%；模型与该参照之差的配对区间包含 0。", '',
              '9B 开发集的准确距离事实和固定工具为 24/24 题两态均正确；自由 Agent 48 条请求实际调用工具 0 次。'
              '这些结果与新的 606 题表示探针使用不同的输入与评估协议，不作同一主榜排名。', '',
              '## 第6周训练决策', '',
              '**本阶段暂不训练新的大模型或 LoRA，保留冻结模型和小探针诊断。** '
              '在当前数据上，ESM3 和 DPLM2 结构分词器的简单读出已能恢复部分构象差异；直接坐标距离对照为 100%。'
              '这说明现有结果不足以支持“必须训练新模型”或“编码器完全丢失构象”的判断。'
              'DPLM2 多模态隐藏表示的线性成绩较低也可能受到固定 64 维投影、读出位置、训练量和任务协议影响，不能归因于唯一架构瓶颈。', '',
              '当前优先缺口仍是 27B 直接问答/固定工具/Agent 的真实运行和 Prot2Chat 原生问答，以及这些配置在正式留出集上的结果。'
              '本次不将 CPU 接口演练算作语言模型推理，不将开发集交叉验证算作未见家族正式测试，口袋开放能力继续未评估。', '',
              '## 复核与文件', '',
              f"- 全项目 {independent['regression_tests']} 项测试通过；另逐个核对 {independent['saved_heads_checked']} 个保存的探针、840 项训练集标准化统计和 {independent['independent_prediction_comparisons']:,} 次预测。",
              '- 84 个组宏平均值与现有冻结评分器独立实现一致。',
              '- [新实验协议与特征](../../experiments/offline_representation_20261105/protocol.json)、[全部指标](../../experiments/offline_representation_20261105/probes/summary.json)、[CSV 表](../../experiments/offline_representation_20261105/probes/metrics.csv)。',
              '- [本轮完整性复核](../../review/offline_completion_20261105/core_freeze.json)、[逐头独立验证](../../review/offline_completion_20261105/independent_verification.json)、[9B 重算](../../review/offline_completion_20261105/heldout_reanalysis/summary.json)。',
              '- [复现步骤](REPRODUCE.md)、[小型复现包](../../deliverables/offline_experiments_20261105.zip)。', '',
              '复现包包含开发集标签和派生特征，供实验分析使用；不包含模型权重、原始大型结构库或正式留出逐题答案。'
              '可单独重跑全部 420 次探针拟合和汇总。重新执行真实编码器前向仍使用本机已有权重与结构，步骤见复现说明。', '']
    (DOC / 'REPORT.md').write_text('\n'.join(lines), encoding='utf8')
    (DOC / 'REPRODUCE.md').write_text('''# 复现本地实验

工作目录 `E:/proteinbenchmark`。本次真实运行环境为 Python 3.12.14、NumPy 1.26.4、CPU PyTorch 2.6.0、esm 3.1.6。

## 从现有项目完整重跑

先选择不存在的新目录；冻结的旧结果不会被覆盖。没有上传、下载或付费 API 调用。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
.\\.encoder_venv\\Scripts\\python.exe -B -m evaluation.offline_representation prepare --output experiments/offline_replay_new
.\\.encoder_venv\\Scripts\\python.exe -B -m evaluation.offline_representation encode --input experiments/offline_replay_new
.\\.encoder_venv\\Scripts\\python.exe -B -m evaluation.offline_representation probes --input experiments/offline_replay_new --output experiments/offline_replay_new/probes
```

prepare 验证源文件、缓存和当前开发集；encode 新跑 ESM3 权重与三种 SE(3) 变换；probes 新训练全部 420 个小探针。DPLM2 使用经过锁校验的既有表示，不声称本次新跑 DPLM2 大模型。

## 仅用小型包复现探针

解压 `deliverables/offline_experiments_20261105.zip`。在其根目录、使用装有 NumPy 1.26.4 的 Python 3.12 运行：

```powershell
python -B reproduce.py --output replay
```

命令会校验包内 SHA256 清单，重新训练全部探针，核对全部折外预测并写出 `reproduction_check.json`。输出目录必须不存在。已具备 NumPy 时全程离线，不需要 PyTorch、GPU、模型权重或原始结构文件。

包内特征是已冻结表示，因此此方法验证探针、SE(3) 特征上的预测和统计复现；编码器前向的复现用上面的完整项目步骤。

## 重新核验归档回答与冻结数据

```powershell
.\\.venv\\Scripts\\python.exe -B -m conformation_grounding.verify_core_freeze
.\\.venv\\Scripts\\python.exe -B -m evaluation.week3_paired_controls
.\\.venv\\Scripts\\python.exe -B -m evaluation.contact_change_diagnostic
.\\.venv\\Scripts\\python.exe -B -m unittest discover -s tests
```

未改动原冻结数据、问题、阈值或主评测配置；报告中的新增推断仅限开发集诊断。条件 bootstrap 不包含重新训练的不确定性。
''', encoding='utf8')
    print(DOC / 'REPORT.md')


REPRODUCER = '''"""Verify and rerun the small offline probe bundle (NumPy only)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('replay'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    for name, expected in json.loads((root/'bundle.manifest.json').read_text(encoding='utf8'))['files'].items():
        actual = hashlib.sha256((root/name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError('Bundle checksum mismatch: '+name)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    subprocess.run([sys.executable, '-B', '-m', 'evaluation.offline_representation', 'probes',
                    '--input', 'data', '--output', str(args.output.resolve())], cwd=root, env=env, check=True)
    import numpy as np
    expected = np.load(root/'reference/predictions.npz')
    actual = np.load(args.output/'predictions.npz')
    if set(expected.files) != set(actual.files):
        raise ValueError('Prediction keys differ')
    comparisons = 0
    for key in expected.files:
        if not np.array_equal(expected[key], actual[key]):
            raise ValueError('Prediction mismatch: '+key)
        comparisons += expected[key].size
    original = json.loads((root/'reference/probes_summary.json').read_text(encoding='utf8'))
    replay = json.loads((args.output/'summary.json').read_text(encoding='utf8'))
    for track, subsets in original['seed_aggregates'].items():
        for subset, values in subsets.items():
            observed = replay['seed_aggregates'][track][subset]
            if not np.allclose([values['mean'], *values['ci95']], [observed['mean'], *observed['ci95']], rtol=0, atol=1e-12):
                raise ValueError('Metric mismatch: '+track+'/'+subset)
    result = dict(status='passed', fits=replay['fits'], identical_predictions=comparisons,
                  prediction_arrays=len(expected.files), seed_aggregate_metrics=42, numpy=np.__version__)
    (args.output/'reproduction_check.json').write_text(json.dumps(result, indent=2)+'\\n', encoding='utf8')
    print(json.dumps(result))

if __name__ == '__main__':
    main()
'''


def bundle():
    destination = ROOT / 'deliverables/offline_experiments_20261105'
    archive = destination.with_suffix('.zip')
    require(not destination.exists() and not archive.exists(), 'Use a new bundle version')
    destination.mkdir()

    def copy(source, relative):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    for name in ('evaluation/__init__.py', 'evaluation/offline_representation.py',
                 'conformation_grounding/__init__.py', 'conformation_grounding/io.py', 'conformation_grounding/probe_controls.py'):
        copy(ROOT / name, name)
    for lock in ('inputs.lock.json', 'encoder.lock.json'):
        copy(RUN / lock, 'data/'+lock)
        for name in load(RUN / lock)['files']:
            copy(RUN / name, 'data/'+name)
    for name, relative in [('summary.json', 'probes_summary.json'), ('predictions.npz', 'predictions.npz'),
                            ('metrics.csv', 'metrics.csv'), ('group_scores.jsonl', 'group_scores.jsonl')]:
        copy(RUN / 'probes' / name, 'reference/'+relative)
    for name in ('independent_verification.json', 'core_freeze.json', 'week3_paired_controls.json', 'heldout_contact_change.json'):
        copy(OUT / name, 'reference/'+name)
    copy(OUT / 'heldout_reanalysis/summary.json', 'reference/heldout_summary.json')
    copy(DOC / 'REPORT.md', 'docs/REPORT.md')
    copy(DOC / 'REPRODUCE.md', 'docs/REPRODUCE.md')
    copy(DOC / 'figures/representation_probes.png', 'docs/figures/representation_probes.png')
    (destination / 'reproduce.py').write_text(REPRODUCER, encoding='utf8')
    (destination / 'requirements.txt').write_text('numpy==1.26.4\n', encoding='utf8')
    (destination / 'README.md').write_text('''# 本地探针实验小型复现包

包内不含模型权重或大型原始结构文件。使用 Python 3.12 与 NumPy 1.26.4，在本目录运行：

```text
python -B reproduce.py --output replay
```

会新训练全部 420 个探针，验证 40 组折外预测数组（含变换条件）与归档结果完全一致，并比较均值和区间。已有 NumPy 时全程离线。

`data/` 是经冻结校验的开发集派生表示、元数据、标签及三组 SE(3) 特征；`reference/` 是原始参考统计。
`docs/REPORT.md` 和 `docs/REPRODUCE.md` 保存项目报告快照，其中指向完整项目的相对链接在小型包中不可用；包内结果以 `reference/` 为准。
这不是公开模型输入包；包含开发集真值。没有正式留出逐题答案。ESM3 编码器新前向的独立复现仍需要完整项目已有的结构与权重。
''', encoding='utf8')
    files = {p.relative_to(destination).as_posix(): sha256(p) for p in sorted(destination.rglob('*')) if p.is_file()}
    dump(destination / 'bundle.manifest.json', {'schema': 'offline_probe_bundle_v1', 'created_at_utc': stamp(), 'files': files})
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as stream:
        for p in sorted(destination.rglob('*')):
            if p.is_file():
                stream.write(p, p.relative_to(destination).as_posix())
    result = {'path': str(archive.relative_to(ROOT)), 'sha256': sha256(archive), 'bytes': archive.stat().st_size,
              'files': len(files)+1, 'contains_model_weights': False, 'uploaded_bytes': 0}
    dump(OUT / 'bundle.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['audit', 'report', 'bundle'])
    {'audit': audit, 'report': report, 'bundle': bundle}[parser.parse_args().stage]()
