"""Render the additional numeric and cost tables from replayed results."""
from pathlib import Path
import json


def number(value):
    if value is None:return '—'
    if value!=0 and abs(value)<.0001:return f'{value:.3g}'
    return f'{value:.4f}'.rstrip('0').rstrip('.')


def render(base):
    base=Path(base)
    numeric=json.loads((base/'results/continuous_errors.json').read_text(encoding='utf-8'))
    cost=json.loads((base/'results/success_cost.json').read_text(encoding='utf-8'))
    lines=['# 连续误差、阈值敏感性与成本','',
        '2026年12月10日，从22,579条归档答卷补算角度、面积、体积和计数的连续误差，并统一统计每个成功答案的资源消耗。',
        '', '## 连续数值误差','',
        '下表合并A、B两态数值字段。MAE为有限数值输出的平均绝对误差；平均相对绝对误差为|预测−真值|/|真值|，真值为零时不计算相对误差。数值覆盖的分母为应回答的数值字段数；缺失或格式失败仍保留在分母中。两态差值、每个字段、每种配置和全部控制条件见机器可读表。',
        '', '| 任务／模型 | 条件 | 数值覆盖 | MAE | 平均相对绝对误差 | 相对误差覆盖 |',
        '|---|---|---:|---:|---:|---:|']
    conditions={'full_atoms':'坐标','surface_facts':'表面积事实','coordinates':'坐标','facts':'事实'}
    titles={'BSA':'BSA／GPT-OSS-20B（Å²）','interface_angle':'界面角度／Qwen3.5-9B（°）','interface_count':'区域计数／Qwen3.5-9B（个）'}
    selected=[]
    for r in numeric['summary']:
        if r['field']!='states_A_B':continue
        take=(r['dataset'] in ('BSA_matched','interface_matched') and r['condition'] in conditions) or (
            r['task']=='pocket_volume' and r['model']=='fixed_13_configurations' and r['condition'] in ('full_atoms','facts'))
        if not take:continue
        selected.append(r)
        title=titles.get(r['task'],('PPT' if r['dataset']=='pocket_ppt' else 'PRPP')+'体积／13配置（Å³）')
        relative='—' if r['mean_relative_absolute_error'] is None else number(100*r['mean_relative_absolute_error'])+'%'
        lines.append(f"| {title} | {conditions[r['condition']]} | {r['numeric_available']}/{r['expected_numeric']} | {number(r['MAE'])} | {relative} | {r['relative_available']}/{r['expected_numeric']} |")
    lines += ['', 'BSA坐标条件与两个口袋的坐标条件均没有可评分数值，MAE不可估计。BSA事实条件的两态面积MAE为1.0007 Å²，覆盖10/14个字段；差值MAE为2.0017 Å²，覆盖5/7。界面角度坐标输入的两态MAE为65.8700°，事实输入为2.44×10⁻⁷°，相应覆盖为29/40和38/40。',
        '', '口袋13配置包括基础模型及四种监督方式各三个种子；它们共享一个构象对。体积误差描述这些答卷的数值表现，独立家族数仍分别为1。',
        '', '[逐字段原始数值、误差和汇总](../results/continuous_errors.json) · [完整误差表](../results/continuous_errors.csv)',
        '', '## 口袋判定阈值','',
        'PRPP独立几何复核比较三组绝对／相对体积变化阈值，其他几何要求保持固定。',
        '', '| 体积变化阈值 | 是否通过完整敏感性判定 |','|---|---|',
        '| 40 Å³／15% | 是 |','| 50 Å³／20%（主阈值） | 是 |','| 60 Å³／25% | 否 |','',
        'PRPP在主阈值下入选，但对60 Å³／25%的更严格准入条件不稳健。该扫描评价几何准入规则，网格间距与探针半径的参数扫描另见原始几何记录。',
        '', '[独立几何及阈值扫描](../labels_private/evidence/gap_closure_20261127/pocket/independent_geometry.json)',
        '', '## 每成功答案成本','',
        f"全表覆盖{len(cost['rows'])}个数据集／模型／条件组合，其中{cost['zero_success_conditions']}个组合成功数为零。每成功答案成本=该条件全部回答的消耗÷成功数，失败回答计入分子，成功数为零时比值不定义。Agent按全部生成轮次累计token。资源字段未完整记录时，显示缺失及覆盖数。",'',
        '接触成本的成功端点为有证据PairAcc，分母是配对题；视觉JSON采用TripletAcc，选择题采用自由生成选项正确，缺态条件采用正确拒答。其他任务采用冻结协议的完整正确率。',
        '', '| 新批次／条件 | 成功／呈现数 | 输入＋输出token | 每成功答案token | 分摊批次秒／成功 |',
        '|---|---:|---:|---:|---:|']
    cost_selected=[]
    for r in cost['rows']:
        if r['dataset'] in ('visual_contact','visual_choice') and r['condition'] in ('V','C','F','S'):
            title=('视觉JSON' if r['dataset']=='visual_contact' else '单字母')+'／'+r['condition']
        elif r['dataset']=='functional_cinnamomin' and r['model']=='Qwen3.5-27B CPU FP32' and r['condition'] in ('paired','facts','fixed_tools','agent'):
            title='β-cinnamomin 27B／'+r['condition']
        else:continue
        cost_selected.append(r)
        lines.append(f"| {title} | {r['success']}/{r['n']} | {number(r['totals']['total_tokens'])} | {number(r['per_success']['total_tokens'])} | {number(r['per_success']['seconds'])} |")
    a=cost['completion_accounting']
    lines += ['', '同一批次的wall time按实际批次成员等额分摊，各回答分摊后只累计一次；它表示成本归属，不能作为单次请求延迟。缺少批次成员的历史计时不按回答重复相加。',
        '', f"本轮回收的{len(a['jobs'])}条调度记录合计分配CPU {a['allocated_cpu_seconds']:,}核秒（{a['allocated_cpu_seconds']/3600:.2f}核时），记录中的GPU分配为{a['allocated_gpu_seconds']}卡秒。合计含校准及取消作业；货币费用未取得。该清单范围为本轮回收作业。",'',
        '[统一成本JSON](../results/success_cost.json) · [统一成本CSV](../results/success_cost.csv) · [调度原始记录](../configs/delivery_20261210/completion_accounting.txt)',
        '', '历史12面板、171端点／条件的成本表保留为[历史结果](../results/evidence/delivery_20261210/historical_success_cost.json)，与本表按不同端点分别查询。', '']
    (base/'docs/NUMERIC_AND_COST.md').write_bytes('\n'.join(lines).encode('utf-8'))
    return dict(numeric_rows=selected,cost_rows=cost_selected)


if __name__=='__main__':render(Path(__file__).resolve().parents[1])
