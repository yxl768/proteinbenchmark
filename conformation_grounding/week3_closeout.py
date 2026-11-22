"""Evidence-driven closeout of the first Week 3 development baseline batch."""
from __future__ import annotations
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from .io import ROOT, dump, read_jsonl, sha256, stamp
from .paper_protocol import verify_plan
from .prompts import parse_payload
from .tool_backend import execute_tool
from .week3 import verify_packet, audit_requests, CONDITIONS


def closeout(imported):
    imported = Path(imported)
    spec, requests = verify_packet(ROOT / 'deliverables/week3_development_20261026')
    verify_plan(ROOT / 'experiments/paper_core_v2_20261026')
    audit = audit_requests(requests)
    receipt = json.loads((imported / 'import_receipt.json').read_text())
    manifest = json.loads((imported / 'results.manifest.json').read_text())
    for path, expected in manifest['files'].items():
        assert sha256(imported / path) == expected, path
    preflight = json.loads((imported / 'preflight.json').read_text())
    tokens = json.loads((imported / 'token_tensor_audit.json').read_text())
    ledger = json.loads((imported / 'accounting_after.json').read_text())
    assert preflight['preflight_passed'] and not preflight['input_truncation']
    assert tokens['all_checks_passed'] and tokens['pairs'] == 12 and tokens['questions'] == 24
    request_map = {r['request_id']: r for r in requests}
    assert len(tokens['token_rows']) == len(requests) == 456
    assert {r['request_id'] for r in tokens['token_rows']} == set(request_map)
    for row in tokens['token_rows']:
        assert row['prompt_sha256'] == request_map[row['request_id']]['prompt_sha256']
    assert ledger['final_for_listed_jobs'] and ledger['GPU_hours'] <= 8 and ledger['API_spend_USD'] == 0
    assert {r['job_id'] for r in ledger['jobs']} == set(spec['resource_policy']['historical_GPU_job_ids'] + ['20433962'])
    assert all(r['state'] == 'COMPLETED' and r['exit_code'] == '0:0' for r in ledger['jobs'] if r['job_id'] == '20433962')
    token_counts = {r['request_id']: r['input_tokens'] for r in tokens['token_rows']}
    reports, counts, verified_tools, projections = {}, {}, 0, {}
    max_tool_numeric_difference = 0.0
    for mode in spec['execution_order']:
        folder = imported / 'runs/paper_core_v2' / ('week3_qwen35_' + mode + '_20261026')
        completion = json.loads((folder / 'completion.json').read_text())
        rows = read_jsonl(folder / 'responses.jsonl')
        expected = 48 if mode in ('hf_fixed_tools', 'hf_agent') else 456
        assert completion['completed'] and len(rows) == expected
        metrics = json.loads((imported / 'scored' / mode / 'metrics.json').read_text())
        conditions = ['coordinates'] if expected == 48 else list(CONDITIONS)
        assert all(metrics['results']['contact/' + c]['status'] == 'completed' for c in conditions)
        for response in rows:
            usage = response.get('usage', {})
            if mode == 'hf' and not response['error']:
                assert usage['input_tokens'] == token_counts[response['request_id']], 'Runtime token length differs from replay'
            if mode == 'hf_fixed_tools' and not response['error']:
                assert usage['input_tokens'] <= spec['max_input_tokens']
            for call in usage.get('model_trace', []):
                assert call['usage']['input_tokens'] <= spec['max_input_tokens']
            for event in response.get('usage', {}).get('tool_trace', []):
                payload = parse_payload(request_map[response['request_id']]['prompt'])
                try:
                    actual = execute_tool(payload, event['tool'], event['arguments'])
                except ValueError as exc:
                    actual = {'error': str(exc)}
                recorded = dict(event['result'])
                if isinstance(actual.get('distance_angstrom'), (int, float)):
                    distance = actual.pop('distance_angstrom')
                    recorded_distance = recorded.pop('distance_angstrom')
                    delta = abs(distance - recorded_distance)
                    assert math.isfinite(delta) and delta <= 1e-12, 'Tool distance differs beyond platform roundoff'
                    max_tool_numeric_difference = max(max_tool_numeric_difference, delta)
                assert actual == recorded, 'Tool trace must be reproducible from supplied coordinates'
                verified_tools += 1
        counts[mode] = dict(attempt_records=len(rows),
            response_errors=sum(r['error'] is not None for r in rows),
            errors_by_type=dict(Counter(r['error']['type'] for r in rows if r['error'])),
            raw_model_outputs=sum(isinstance(r.get('raw_response'), str) for r in rows),
            model_calls=sum(r.get('usage', {}).get('model_calls', 1 if mode == 'hf' else 0) for r in rows),
            tool_calls=sum(len(r.get('usage', {}).get('tool_trace', [])) for r in rows),
            input_tokens=sum(r.get('usage', {}).get('input_tokens', 0) for r in rows),
            output_tokens=sum(r.get('usage', {}).get('output_tokens', 0) for r in rows),
            elapsed_request_seconds=sum(r['elapsed_seconds'] for r in rows))
        if mode.startswith('hf'):
            assert counts[mode]['raw_model_outputs'] > 0, 'A model backend must have produced actual outputs'
        if mode == 'hf':
            for condition in conditions:
                subset = [r for r in rows if request_map[r['request_id']]['condition'] == condition]
                mean_seconds = sum(r['elapsed_seconds'] for r in subset) / len(subset)
                future_requests = 2006 * (1 if condition in ('dual', 'dual_swapped', 'identical') else 2)
                projections[condition] = dict(observed_development_seconds_per_request=mean_seconds,
                    formal_heldout_requests=future_requests,
                    estimated_single_GPU_hours_excluding_load=mean_seconds*future_requests/3600,
                    status='planning_estimate_only; different lengths/errors/hardware can change runtime')
        reports[mode] = {k:v for k,v in metrics['results'].items() if k.startswith('contact/')}
        for result in metrics['results'].values():
            if result['status'] in ('not_evaluated', 'not_run', 'input_unsupported'):
                assert result.get('accuracy') is None
    result = dict(created_at_utc=stamp(),week3_first_batch_engineering_status='PASS',
        original_recommended_model_suite_status='PARTIAL',final_paper_experiments_complete=False,
        input_track='text_local_CA',development_pairs=12,development_questions=24,conditions=11,
        model_checkpoints=1,language_model_attempt_records=sum(counts[m]['attempt_records'] for m in counts if m.startswith('hf')),
        deterministic_attempt_records=sum(counts[m]['attempt_records'] for m in counts if not m.startswith('hf')),
        actual_token_audit_passed=True,token_audit_method='CPU replay with identical checkpoint and chat template; unassisted runtime token lengths cross-checked',
        input_audit_passed=audit['all_checks_passed'],
        raw_responses_recovered=True,scores_recomputed=True,verified_tool_events=verified_tools,
        tool_replay_absolute_tolerance_angstrom=1e-12,max_tool_numeric_difference_angstrom=max_tool_numeric_difference,
        plan_lock_sha256=spec['plan_lock_sha256'],archive_sha256=receipt['archive_sha256'],
        preflight_max_tokens=preflight['max_input_tokens_observed'],counts=counts,results=reports,
        GPU_ledger=ledger,formal_run_cost_estimates=projections,
        heldout_model_evaluation_performed=False,pocket_accuracy=None,
        unresolved=['Strong general model snapshot not evaluated',
                    'Prot2Chat native structural input/features and inference not evaluated',
                    'Full heldout primary experiments and auxiliary task model runs remain later stages'],
        reviewer_type='AI technical review',human_signatures_created=0)
    dump(imported.parent / 'acceptance.json', result)
    def pct(value): return '未评估' if value is None else f'{100*value:.2f}%'
    lines = ['# 第3周首批 baseline 验收', '',
        '首批文本坐标轨的工程接入与对照运行通过。原方案建议的完整模型覆盖尚未完成，正式留出主实验尚未执行。', '',
        '本轮固定开发集12对、24题（变化与稳定各12题），11条件456输入。Qwen3.5-9B、固定工具与提示式agent合计552条模型回答记录；程序及恒定先验合计1,368条。', '',
        '| 流程 | 条件 | PairAcc（蛋白宏平均） | 证据PairAcc | 技术失败率 |',
        '|---|---|---:|---:|---:|']
    for mode in ('geometry','constant_contact','constant_no_contact','hf','hf_fixed_tools','hf_agent'):
        for condition in (('coordinates','facts','se3','anonymized','structure_replaced') if mode == 'hf' else ('coordinates',)):
            r=reports[mode]['contact/'+condition]
            lines.append(f"| {mode} | {condition} | {pct(r['pair_acc_macro_protein'])} | {pct(r['evidence_pair_acc_macro_protein'])} | {pct(r['technical_failure_rate'])} |")
    seq = reports['hf']['contact/sequence_only']
    lines += ['',f"纯序列是信息不足诊断：正确拒答率 {pct(seq['refusal_protocol_accuracy'])}，几何准确率保持 null。缺失原子与口袋未评估也不会写成模型0分。",'',
        '文件检查、提示词审计、实际聊天模板token审计、A/B替换、匿名化、SE(3)、稳定区域和序列对照已完成。最长输入 '+str(result['preflight_max_tokens'])+' tokens，无输入截断。token ID审计是在CPU用同一检查点及聊天模板重建，并与456条原始模型运行的token长度逐条核对；没有宣称捕获原生蛋白编码器特征。模型检查点及全部回收文件逐文件校验通过。', '',
        f"固定工具实际调用 {counts['hf_fixed_tools']['tool_calls']} 次，提示式agent实际调用 {counts['hf_agent']['tool_calls']} 次。工具结果在本地用坐标复算，最大差 {max_tool_numeric_difference:.3g} Å（跨平台浮点复算容差1e-12 Å）；agent配置存在不等于实际使用了工具。", '',
        f"累计 GPU 分配 {ledger['GPU_hours']:.6f} 小时，剩余 {ledger['remaining_GPU_hours']:.6f} 小时；API费用0。主GPU作业20433962；CPU回收20434200因设备检测兼容问题失败，零GPU修复作业20434448完成归档。",'',
        '这些结果只用于首批接入和开发诊断，不能作为正式跨家族结论。强通用模型快照与Prot2Chat原生轨仍为未评估，多个配置并不等于多个独立模型。', '',
        '后续顺序：第4周固定最终论文模型/输入覆盖与资源计划；第5周在不改冻结测试题的前提下运行主评测。原生轨需先完成完整骨架适配和实际编码器输入/特征审计。辅助门控与界面分层报告，真实口袋开放真值缺失时不进入能力准确率。', '',
        f"按本轮坐标条件的实测吞吐粗估，2,006题/4,012次单态请求约需 {projections['coordinates']['estimated_single_GPU_hours_excluding_load']:.2f} 单卡小时，尚不含加载时间；当前余额 {ledger['remaining_GPU_hours']:.2f} 小时不足以按同配置完成完整坐标主评测。第4周应先做开发集推理加速验证或补充预算，不能直接启动并期待完整主表。此处只是规划估算，正式数据长度和硬件会改变耗时。", '',
        '审查身份：AI技术评审，无虚构真人签名。完整数值、逐条回答、工具轨迹和哈希见 acceptance.json 与 cluster_results；复算使用原冻结paper_core_v2评分器。']
    (imported.parent / 'acceptance_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--imported',type=Path,required=True)
    r=closeout(p.parse_args().imported)
    print(json.dumps({k:r[k] for k in ('week3_first_batch_engineering_status','original_recommended_model_suite_status','language_model_attempt_records','GPU_ledger')},ensure_ascii=False))
