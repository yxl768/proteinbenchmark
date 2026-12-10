"""Inventory all published response datasets and separate non-answer analyses."""
from collections import Counter
import hashlib
import json
from pathlib import Path

DESCRIPTIONS={
 'contact':('残基接触主测试','1-残基接触与证据可靠性'),
 'distance':('一般距离与输入／工具对照','2-输入消融与工具作用'),
 'functional':('原功能距离面板','2-输入消融与工具作用'),
 'gpt_distance_controls':('GPT-OSS距离与功能位点对照','2-输入消融与工具作用'),
 'fullchain':('局部与完整结构输入','2-输入消融与工具作用'),
 'training':('四种监督及三个训练种子','3-表示瓶颈与迁移和改进'),
 'bsa_six_groups':('原六对界面面积面板','3-表示瓶颈与迁移和改进'),
 'contact_tools':('接触固定工具与agent','4-对照证据与输入协议'),
 'pocket_ppt':('PPT口袋六条件及采样','3-表示瓶颈与迁移和改进'),
 'pocket_prpp':('PRPP口袋六条件及采样','3-表示瓶颈与迁移和改进'),
 'composition':('原组合推理面板','2-输入消融与工具作用'),
 'atlas':('ATLAS模拟压力测试','3-表示瓶颈与迁移和改进'),
 'native_interface_json':('原生多链自由问答','原生多链问答'),
 'native_interface_choice':('原生多链选择题与选项交换','原生多链问答'),
 'native_regional_count':('原生多链区域计数','原生多链问答'),
 'prot2chat':('Prot2Chat原生单链四条件','1-残基接触与证据可靠性'),
 'legacy_gate':('历史门控距离','2-输入消融与工具作用'),
 'legacy_heavyatom':('历史重原子接触','二已运行实验'),
 'legacy_heterointerface':('历史异源界面接触','二已运行实验'),
 'legacy_atcase':('ATCase跨链接触','二已运行实验'),
 'functional_extension':('核糖激酶与T4功能距离','3-表示瓶颈与迁移和改进'),
 'composition_extension':('界面角度／计数诊断体系','3-表示瓶颈与迁移和改进'),
 'composition_confirmation':('barnase–barstar确认体系','3-表示瓶颈与迁移和改进'),
 'bsa_extension':('BSA独立家族补测','3-表示瓶颈与迁移和改进'),
 'guide_gate_controls':('方向提示与合成背景对照','4-对照证据与输入协议'),
 'functional_cinnamomin':('β-cinnamomin功能距离','3-表示瓶颈与迁移和改进'),
 'visual_contact':('V/C/F/S及视觉必要对照','视觉输入'),
 'natural_outside':('天然区域外变化','天然区域外变化'),
 'visual_choice':('视觉单字母自由生成与受限读出','视觉输入'),
}


def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def rows(path):return [json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def compute(base,output):
    base,output=Path(base),Path(output)
    registry=load(base/'data_manifest/dataset_registry.json')
    datasets=[r for r in registry if r['id']!='probes']
    assert set(DESCRIPTIONS)=={r['id'] for r in datasets}
    records=[]
    for item in datasets:
        path=base/item['response_path'];actual=rows(path)
        assert len(actual)==item['rows'],item['id']
        assert dict(Counter(r['model'] for r in actual))==item['models'],item['id']
        description,anchor=DESCRIPTIONS[item['id']]
        records.append(dict(id=item['id'],description=description,questions=item['questions'],responses=len(actual),
            report='docs/PROGRESS_REPORT.md#'+anchor,response_path=item['response_path'],
            labels_path=item['labels_path'],response_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            models=item['models'],conditions=item['conditions']))
    sequence=load(output/'sequence_controls_results.json' if (output/'sequence_controls_results.json').exists()
                  else base/'results/sequence_controls_results.json')
    sequence_path=output/'sequence_controls_records.jsonl'
    if not sequence_path.exists():sequence_path=base/'results/sequence_controls_records.jsonl'
    additional=rows(sequence_path)
    assert len(additional)==sequence['completed_response_records']==54
    records.append(dict(id='sequence_27b_cpu_20261210',description='27B CPU同配置序列阴性对照',questions=54,
        responses=54,report='docs/PROGRESS_REPORT.md#6-序列对照与待完成项',
        response_path='results/sequence_controls_records.jsonl',
        source_manifest='data_manifest/sequence_controls_20261210.json',
        response_sha256=hashlib.sha256(sequence_path.read_bytes()).hexdigest()))
    calibration=load(base/'data_manifest/completion_results_20261210.json')
    assert calibration['calibration_responses']==len(calibration['calibration'])==18
    probe=next(r for r in registry if r['id']=='probes')
    assert probe['heads']==28 and probe['questions']==2006
    other=[
        dict(id='probes',description='结构表示与序列对照探针',heads=28,questions=2006,states_per_head=4012,
             artifact=probe['response_path'],report='docs/PROGRESS_REPORT.md#3-表示瓶颈与迁移和改进'),
        dict(id='ESM3_reconstruction',description='清晰接触与近阈值重建诊断',questions=146,boundary_questions=430,
             artifact='labels_private/evidence/local_completion_20261108/boundary_results_private.jsonl',
             report='docs/PROGRESS_REPORT.md#3-表示瓶颈与迁移和改进'),
        dict(id='contact_frequency',description='训练标签频率与恒定预测事后对照',questions=2006,model_calls=0,
             artifact='results/reference_baselines.json',sources='data_manifest/reference_baselines_20261210.json',
             report='docs/PROGRESS_REPORT.md#1-残基接触与证据可靠性'),
        dict(id='visible_program',description='仅使用题面信息的确定性距离程序',requests=601,model_calls=0,
             artifact='results/reference_baselines.json',report='docs/PROGRESS_REPORT.md#2-输入消融与工具作用'),
        dict(id='strict_pocket_screen',description='四批严格口袋物理筛查',records=1081,unique_sites=1080,
             artifact='results/completion_metrics.json',report='docs/PROGRESS_REPORT.md#5-口袋筛选与数据核验'),
        dict(id='paired_and_family_analyses',description='共同支持、隔离敏感性与家族配对区间',
             artifacts=['results/common_panel_metrics.json','results/probe_family_audit.json',
                        'results/confirmation_precision.json','results/single_dual_comparison.json',
                        'results/tool_error_audit.json','results/continuous_errors.json','results/success_cost.json']),
    ]
    result=dict(schema='published_experiment_inventory_v1',status='passed',
        registry_question_answer_datasets=len(datasets),registry_answer_records=sum(r['responses'] for r in records[:-1]),
        additional_sequence_records=54,question_answer_datasets=len(records),model_answer_records=sum(r['responses'] for r in records),
        question_answer_datasets_detail=records,non_answer_analyses=other,
        calibration=dict(responses=18,included_in_formal_answer_total=False,archive=calibration['archive_path'],
                         source_manifest='data_manifest/completion_results_20261210.json',members=calibration['calibration']),
        pending=dict(sequence_requests=426,included_in_completed_answer_total=False),
        result_artifacts=sorted({p.relative_to(base).as_posix() for p in (base/'results').glob('*')
                          if p.is_file() and p.suffix in ('.json','.jsonl','.csv')} |
                          {'results/experiment_inventory.json','results/reference_baselines.json'}))
    assert result['registry_question_answer_datasets']==29 and result['question_answer_datasets']==30
    assert result['registry_answer_records']==22579 and result['model_answer_records']==22633
    for item in records:
        assert (base/item['report'].split('#')[0]).exists()
    (output/'experiment_inventory.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return dict(status='passed',question_answer_datasets=30,model_answer_records=22633,probe_heads=28,
                calibration_records_separate=18,non_answer_analyses=len(other))
