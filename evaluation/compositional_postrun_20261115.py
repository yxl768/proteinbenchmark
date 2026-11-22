"""Summarize a frozen completed run; never repairs model answers or changes scores."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from evaluation.compositional_audit_20261114 import equivalent
from evaluation.supplementary_metrics_20261113 import strict_object

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'review/md_reaudit_20261114/compositional_qa_v2'
EXP = ROOT / 'experiments/md_reaudit_20261114/compositional_qa_v2'
OUT = BASE / 'scored'
DOC = ROOT / 'docs/md_reaudit_20261114'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def swapped(pred, task):
    p = dict(pred)
    if task.startswith('contact_'):
        p['distances_A'], p['distances_B'] = p['distances_B'], p['distances_A']
        if task == 'contact_ranking':
            p['delta_B_minus_A'] = [-v if v is not None else None for v in p['delta_B_minus_A']]
        else:
            p['all_A'], p['all_B'] = p['all_B'], p['all_A']
            p['change'] = {'gained': 'lost', 'lost': 'gained', 'retained': 'retained', 'absent': 'absent', None: None}[p['change']]
    else:
        p['value_A'], p['value_B'] = p['value_B'], p['value_A']
        p['delta_B_minus_A'] = -p['delta_B_minus_A'] if p['delta_B_minus_A'] is not None else None
        p['change'] = {'increased': 'decreased', 'decreased': 'increased', 'stable': 'stable', None: None}[p['change']]
    return p


def main():
    summary = load(OUT / 'summary.json')
    assert summary['complete'] and summary['actual_responses'] == summary['scheduled'] == 298
    assert summary['scorer_sha256'] == hashlib.sha256((ROOT / 'evaluation/compositional_audit_20261114.py').read_bytes()).hexdigest()
    receipt = load(BASE / 'transfer_receipt_complete_20261115.json')
    responses = {}
    for path in (BASE / 'received_complete_20261115').glob('results_*/responses/*.json'):
        r = load(path)
        assert r['request_id'] not in responses
        responses[r['request_id']] = r
    per_request = rows(OUT / 'per_request.jsonl')
    targets = {r['request_id']: r for r in rows(EXP / 'targets_private.jsonl')}
    assert set(responses) == set(targets) == {r['request_id'] for r in per_request}
    predictions = {}
    for rid, r in responses.items():
        try:
            predictions[rid] = strict_object(r['raw_response'])
        except (ValueError, TypeError):
            predictions[rid] = None

    format_rows = []
    for r in per_request:
        response = responses[r['request_id']]
        format_rows.append({k: r[k] for k in ('request_id', 'task', 'condition', 'json_valid', 'schema_valid', 'parse_error', 'at_token_limit')} | {
            'input_tokens': response['input_tokens'], 'output_tokens': response['output_tokens'],
            'starts_with_code_fence': response['raw_response'].lstrip().startswith('```'),
        })
    by_condition = defaultdict(list)
    for r in format_rows:
        by_condition[r['task'], r['condition']].append(r)
    format_summary = {
        'responses': 298, 'strict_json_valid': sum(r['json_valid'] for r in format_rows),
        'exact_schema_valid': sum(r['schema_valid'] for r in format_rows),
        'parse_failures': sum(not r['json_valid'] for r in format_rows),
        'at_token_limit': sum(r['at_token_limit'] for r in format_rows),
        'max_input_tokens': max(r['input_tokens'] for r in format_rows),
        'max_output_tokens': max(r['output_tokens'] for r in format_rows),
        'conditions': [dict(task=t, condition=c, denominator=len(rr),
            json_valid=sum(r['json_valid'] for r in rr), schema_valid=sum(r['schema_valid'] for r in rr),
            at_token_limit=sum(r['at_token_limit'] for r in rr)) for (t, c), rr in sorted(by_condition.items())],
        'failure_records': [r for r in format_rows if not r['schema_valid'] or r['at_token_limit']],
        'policy': 'Exact frozen schema; no code-fence stripping, null conversion, output repair or exclusion from denominators.',
    }
    save(OUT / 'format_failure_audit.json', format_summary)

    # Paired E3 diagnostics are reported separately from correctness. No tolerance is changed.
    keyed = {(r['question_id'], r['condition']): r for r in per_request}
    control_rows = []
    for base in per_request:
        task = base['task']
        base_condition = 'surface_facts' if task == 'interface_BSA' else 'coordinates'
        if base['condition'] != base_condition:
            continue
        controls = ('swapped_surface_facts',) if task == 'interface_BSA' else ('se3', 'swapped')
        tol = .5 if task.startswith('contact_') else 1. if task in ('interface_angle', 'interface_BSA') else 0.
        for condition in controls:
            changed = keyed[base['question_id'], condition]
            transform = condition.startswith('swapped')
            truth = targets[base['request_id']]['expected']
            reference = swapped(truth, task) if transform else truth
            assert equivalent(reference, targets[changed['request_id']]['expected'], .00001)
            eligible = base['schema_valid'] and changed['schema_valid']
            same = False
            if eligible:
                pred = predictions[base['request_id']]
                reference = swapped(pred, task) if transform else pred
                same = equivalent(reference, predictions[changed['request_id']], tol)
            control_rows.append(dict(question_id=base['question_id'], task=task, control=condition,
                both_schema_valid=eligible, full_output_consistent=same,
                both_complete_correct=base['complete_correct'] and changed['complete_correct'],
                numerical_tolerance=tol))
    control_groups = defaultdict(list)
    for r in control_rows:
        control_groups[r['task'], r['control']].append(r)
    control_summary = [dict(task=t, control=c, denominator=len(rr),
        both_schema_valid=sum(r['both_schema_valid'] for r in rr),
        full_output_consistent=sum(r['full_output_consistent'] for r in rr),
        both_complete_correct=sum(r['both_complete_correct'] for r in rr))
        for (t, c), rr in sorted(control_groups.items())]
    save(OUT / 'paired_controls.json', dict(definition='Fixed denominator; exact nonnumeric fields and original task numeric tolerance. Swaps transform labels, states and signed deltas. Consistency can be wrong in both conditions.', results=control_summary, per_question=control_rows))

    allocation_rows = []
    for line in receipt['monitor']['accounting']['stdout'].splitlines():
        fields = line.split('|')
        if not fields[0].isdigit():
            continue
        job, name, partition, account, state, exit_code, seconds, cpus = fields[:8]
        assert job in ('20547488', '20547489') and state == 'COMPLETED' and exit_code == '0:0'
        assert partition == 'freecpuQ' and account == 'free'
        allocation_rows.append(dict(job=job, partition=partition, account=account, state=state,
            elapsed_seconds=int(seconds), allocated_cpus=int(cpus), allocated_cpu_hours=int(seconds)*int(cpus)/3600))
    assert len(allocation_rows) == 2
    cost = dict(allocations=allocation_rows, allocated_cpu_hours=sum(r['allocated_cpu_hours'] for r in allocation_rows),
        additional_gpu_seconds=0, scope='Only the two allocations of job 20547488; batch/extern steps excluded. Not a currency charge.')
    save(OUT / 'cost_audit.json', cost)

    labels = {'contact_ranking': '接触变化排序', 'contact_conjunction': '多条件合取', 'interface_angle': '界面角度', 'interface_count': '界面接触计数', 'interface_BSA': '界面埋藏面积事实运算'}
    ordered_tasks = list(labels)
    lookup = {(r['task'], r['condition']): r for r in summary['results']}
    ratio = lambda m, key: f"{m[key]['success']}/{m[key]['denominator']}"
    text = [
        '# 20547488 补充问答完成与评分报告', '',
        '2026-11-15 已完成结果接收、完整性核验及冻结评分。两个数组分片均为 COMPLETED、退出码 0:0，最后结束于 2026-11-14 14:39:35（算力中心当地时间）。**298/298 条生成和逐题评分齐全，缺失 0、重复 0。**', '',
        '下载工具未完成文件重命名，但临时文件的 224,980 字节与终端记录的 SHA-256 完全一致，ZIP CRC 全部通过。读取已验证字节后另存归档；原临时文件保留，未更改浏览器或安全设置。外层包、内部请求 ID／提示哈希、运行程序、模型版本、两个分片的完成清单均已比对。', '',
        '[接收核验](../../review/md_reaudit_20261114/compositional_qa_v2/transfer_receipt_complete_20261115.json) · [原始结果包](../../review/md_reaudit_20261114/compositional_qa_v2/received_complete_20261115.zip) · [完整分项评分](../../review/md_reaudit_20261114/compositional_qa_v2/scored/summary.json) · [逐题评分](../../review/md_reaudit_20261114/compositional_qa_v2/scored/per_request.jsonl)', '',
        '## 实验范围与评分口径', '',
        'Qwen3.5-9B，冻结版本 c202236235762e1c871ad0ccb60c8ee5ba337b9a；CPU FP32、贪心生成、最多 256 输出 token、batch 8。共 50 道题：排序 16、合取 16、界面角度 8、界面计数 8、埋藏面积 2；前 48 题各 6 条件，后 2 题各 5 条件。排序与合取各 16 个独立保守组，界面角度／计数各仅 2 个家族。', '',
        '这是既有结构池上的新题型诊断，不是新盲测。按原协议分别报告任务与条件，不合并为一项模型排名。完整回答要求严格字段、类别／排序和全部数值证据同时正确；接触距离及差值容差 0.5 Å、角度 1°、计数严格整数精确相等、埋藏面积 1 Å²。保留原始失败，无剥离围栏或事后修复。', '',
        '## 直接坐标与事实输入', '',
        '| 任务 | 输入 | 严格字段合格 | 类别／排序正确 | 数值证据正确 | 完整回答正确 |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for task in ordered_tasks:
        for condition in (('surface_facts',) if task == 'interface_BSA' else ('coordinates', 'facts')):
            m = lookup[task, condition]['metrics']
            name = '坐标' if condition == 'coordinates' else '事实'
            text.append(f"| {labels[task]} | {name} | {ratio(m,'schema_valid')} | {ratio(m,'labels_correct')} | {ratio(m,'evidence_correct')} | {ratio(m,'complete_correct')} |")
    text += ['',
        '排序事实条件完整正确率为 12/16（75%），按 16 个保守组重采样的 95% 区间为 [56.25%, 93.75%]；合取事实为 1/16（6.25%），区间 [0%, 18.75%]。界面仅两个家族，保留描述性分数，不给泛化区间。零成功条件的经验重采样区间可能退化为 [0,0]，不解释为总体真实准确率必为零。', '',
        '排序坐标条件虽有 9/16 排序／应否拒答正确，全部数值证据仍为 0/16；合取事实条件有 13/16 数值证据正确，但只有 1/16 完整正确。界面角度坐标存在字段失败与数值错误，不能把低分全部归因于一种原因。计数事实条件没有完整正确回答，已计算距离并不自动保证正确计数。', '',
        '埋藏面积输入为已测单体与复合物 SASA，只评运算和对照；它不证明模型能从全原子坐标计算表面积，也不属于原生多链编码器 LLM。', '',
        '## 所有条件的完整回答', '',
        '| 任务 | 条件 | 完整正确／固定分母 |', '|---|---|---:|',
    ]
    for task in ordered_tasks:
        for r in summary['results']:
            if r['task'] == task:
                text.append(f"| {labels[task]} | {r['condition']} | {ratio(r['metrics'],'complete_correct')} |")
    text += ['',
        '仅序列条件的正确答案是适当拒答／空值，不代表从序列推断出了几何。排序的 sequence 与 missing_B 条件均有字段约束失败；例如 ranking 被输出为三个空值或数字列表而不是所要求的空值，因此不能将这两个条件的 0/16 直接解读为几何能力为零。缺失 B 条件仍要求保留可由 A 计算的证据。', '',
        '## 格式与成对控制审计', '',
        f"298 条原始输出中，{format_summary['strict_json_valid']} 条是严格 JSON 对象，{format_summary['exact_schema_valid']} 条符合精确字段约束；{format_summary['parse_failures']} 条解析失败，其中两条 interface_angle/missing_B 输出达到 256 token 上限。所有失败保留在分母。[格式审计](../../review/md_reaudit_20261114/compositional_qa_v2/scored/format_failure_audit.json)", '',
        '| 任务 | 控制 | 两端字段均合格 | 完整输出一致／分母 | 两端均完整正确／分母 |',
        '|---|---|---:|---:|---:|',
    ]
    for r in control_summary:
        n = r['denominator']
        text.append(f"| {labels[r['task']]} | {r['control']} | {r['both_schema_valid']}/{n} | {r['full_output_consistent']}/{n} | {r['both_complete_correct']}/{n} |")
    text += ['',
        '交换控制先交换状态、变换变化类别并反转有符号差值，再比较；SE(3) 比较保留原数值容差。两端回答相同可能是相同错误，故同时报告两端均正确。未用一致性代替正确率。[成对控制明细](../../review/md_reaudit_20261114/compositional_qa_v2/scored/paired_controls.json)', '',
        '## 完成状态与仍缺项目', '',
        '本批接触排序、多条件合取、界面角度和计数的直接模型问答已补上实际回答与评分；结果低分也是实验结果，不通过修改阈值或只保留正确样本使其“达标”。', '',
        '严格口袋已有 4 对、3 个保守家族，新 Fab 对的结构与独立家族证据已复核，但该对尚无模型问答，与训练／开发集的家族不相交也未建立。合格原生多链 LLM 同题生成仍为 0；本批坐标文本问答不能代替它。E6 四组各三种子的 768 次更新和 2,912 条回答已在前轮完成，本作业不是重新训练。', '',
        f"本作业只用 freecpuQ，两个分配合计 {cost['allocated_cpu_hours']:.4f} CPU 核时；不重复计入 .batch/.extern，新增 GPU 秒数为 0。这是资源用量，不是货币账单。[用量审计](../../review/md_reaudit_20261114/compositional_qa_v2/scored/cost_audit.json)", '',
        '## 复现', '',
        '在现有仓库根目录、既有 encoder 虚拟环境中运行以下两步。结果归档不含模型权重；本步骤复算已保存回答的评分，不重新生成或训练。', '',
        '```powershell',
        './.encoder_venv/Scripts/python.exe -m evaluation.compositional_audit_20261114 score --responses review/md_reaudit_20261114/compositional_qa_v2/received_complete_20261115',
        './.encoder_venv/Scripts/python.exe -m evaluation.compositional_postrun_20261115',
        '```', '',
        '[最新状态](STATUS_20261115.md) · [前轮 E1–E6 与八周任务表](../remaining_experiments_20261113/REPORT_20261114.md) · [冻结协议](../../experiments/md_reaudit_20261114/compositional_qa_v2/protocol.json)', '',
    ]
    DOC.mkdir(parents=True, exist_ok=True)
    report = DOC / 'COMPOSITIONAL_RESULTS_20261115.md'
    report.write_text('\n'.join(text), encoding='utf-8')
    save(OUT / 'postrun_manifest.json', dict(postrun_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scorer_sha256=summary['scorer_sha256'], requests_sha256=summary['requests_sha256'],
        received_sha256=receipt['sha256'], responses=298, complete=True,
        outputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT/'summary.json', OUT/'per_request.jsonl', OUT/'format_failure_audit.json', OUT/'paired_controls.json', OUT/'cost_audit.json', report)}))
    print('REPORT', report)
    print('CONTROLS', json.dumps(control_summary))
    print('CPU_HOURS', cost['allocated_cpu_hours'])


if __name__ == '__main__':
    main()
