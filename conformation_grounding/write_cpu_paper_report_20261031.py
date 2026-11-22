"""Write repository research documents from the checked CPU reanalysis."""
from pathlib import Path
from collections import Counter
import argparse
from .io import ROOT,load,dump,sha256

LITERATURE=[
 {'id':'Prot2Chat','title':'Prot2Chat: protein large language model with early fusion of text, sequence, and structure',
  'publication':'Bioinformatics 2025, 41(8):btaf396','url':'https://academic.oup.com/bioinformatics/article/41/8/btaf396/8215464',
  'verified_url':'https://arxiv.org/abs/2502.06846','locator':'arXiv v2 abstract; publisher search record; pinned author architecture already staged locally',
  'task':'序列、结构和问题融合后生成蛋白质问答。','relation':'原生问答比较对象；需实测输入结构替换是否改变答案。当前不能填写复现分数。'},
 {'id':'ProteinGPT','title':'ProteinGPT: Multimodal LLM for Protein Property Prediction and Structure Understanding',
  'publication':'arXiv 2024; ICLR 2025 MLGenX workshop spotlight, not main conference','url':'https://arxiv.org/abs/2408.11363',
  'verified_url':'https://arxiv.org/abs/2408.11363','locator':'title, abstract, Comments and submission history',
  'task':'序列与结构编码器连接语言模型，进行属性问答。','relation':'相关模型接口；语言答案质量不能直接证明同序列两态几何识别。'},
 {'id':'ProMiSE','title':'ProMiSE: Protein Multi-State Evaluation Benchmark in Biological Contexts',
  'publication':'ICML 2026; PMLR 306:61215–61235','url':'https://proceedings.mlr.press/v306/ku26a.html',
  'verified_url':'https://proceedings.mlr.press/v306/ku26a.html','locator':'PMLR title, venue, abstract and BibTeX',
  'task':'生物学装配背景下的多状态结构预测与采样评测。','relation':'多构象资源与相关评测；本项目输入既有构象，判断可由坐标验证的几何关系。'},
 {'id':'CryptoBench','title':'CryptoBench: cryptic protein-ligand binding sites dataset and benchmark',
  'publication':'Bioinformatics 41(1):btae745; online 2024-12-26','url':'https://pubmed.ncbi.nlm.nih.gov/39693053/',
  'verified_url':'https://pubmed.ncbi.nlm.nih.gov/39693053/','locator':'journal/date/DOI and abstract; DOI 10.1093/bioinformatics/btae745',
  'task':'apo/holo 配对资源上的隐蔽结合位点残基预测。','relation':'候选来源；原文1107指结构数，不是本项目合格配对数；apo/holo不能直接作为开闭真值。'},
 {'id':'Fold2Reason','title':'Does Learning Protein Folding Generalize to Broader Reasoning?',
  'publication':'arXiv:2609.38879v1, 2026-09-30; preprint','url':'https://arxiv.org/abs/2609.38879',
  'verified_url':'https://arxiv.org/html/2609.38879v1','locator':'abstract; main training/transfer comparisons and input/target methodology excerpts',
  'task':'蛋白结构监督后训练，以及向外部推理任务的迁移。','relation':'几何监督与诊断思路相关；本项目目前评估冻结检查点的构象输入依据能力，不声称新的训练迁移结果。具体输入view须逐实验区分。'},
 {'id':'VenusX','title':'VenusX: Unlocking Fine-Grained Functional Understanding of Proteins',
  'publication':'ICLR 2026; author project page links conference paper','url':'https://ai4protein.github.io/venusx/',
  'verified_url':'https://ai4protein.github.io/venusx/','locator':'project task definitions, family split description and conference citation',
  'task':'残基、片段和功能相似性评测，包含跨家族划分。','relation':'借鉴分层任务和家族隔离；本项目控制同序列并改变输入构象，目标不同。'}]


def pct(v):return '未评估' if v is None else f'{v*100:.2f}%'
def ci(v):return '—' if v is None else f'[{v[0]*100:.2f}, {v[1]*100:.2f}]'
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',
                       *['| '+' | '.join(map(str,r))+' |' for r in rows]])


def main(analysis,docs,refresh=False):
    analysis=Path(analysis).resolve();docs=Path(docs).resolve()
    if docs.exists():
        if not refresh:raise ValueError('Use a new documents directory')
        previous=load(analysis/'document_generation.json')['documents']
        present={p.relative_to(ROOT).as_posix():sha256(p) for p in docs.glob('*.md')}
        if present!=previous:raise ValueError('Generated documents changed; preserve user edits and use a new directory')
    s=load(analysis/'summary.json');p=s['primary'];e=s['exploratory_errors'];d=load(ROOT/'review/week3_20261026/acceptance.json')
    base=s['analytic_references'];delta=s['posthoc_model_minus_always_contact'];pairs=[]
    for r in load(analysis/'tables/data_inventory.json'):
        pairs.append([r['pool'],r['tier'],r['structure_pairs'],r['questions'],r['homology_components']])
    inventory=table(['集合','任务层','构象对数','题数','同源分组数'],pairs)
    main=table(['配置','组宏平均 PairAcc','95% 区间','类别'],[
        ['Qwen3.5-9B',pct(p['pair_acc_macro_group']),ci(p['pair_acc_ci95']),'既有模型原始响应重算'],
        ['始终回答接触',pct(base['always_contact']['macro_group']),ci(base['always_contact']['ci95']),'固定预测解析参照'],
        ['始终回答不接触',pct(base['always_no_contact']['macro_group']),ci(base['always_no_contact']['ci95']),'固定预测解析参照'],
        ['坐标确定性复算','100.00%','[100.00, 100.00]','程序校准参照']])
    transitions=table(['真实变化类别','题数','逐题 PairAcc','蛋白宏平均','分组宏平均'],[
        [label,sum(s['transition_confusion_counts'][label].values()),pct(s['strata'][label]['micro']),
         pct(s['strata'][label]['macro_protein']),pct(s['strata'][label]['macro_group'])] for label in ('gained','lost','retained','absent')])
    dev=table(['运行配置或输入条件','开发 PairAcc','分母或说明'],[
        [condition,pct(m['pair_acc_macro_group']),'24题；单态48请求或双态24请求'] for condition,m in d['results']['hf'].items() if m['accuracy'] is not None]+[
        ['序列单独输入','不计算几何准确率','证据不足诊断；合规拒答 '+pct(d['results']['hf']['contact/sequence_only']['refusal_protocol_accuracy'])],
        ['缺失原子','不计算几何准确率','证据不足诊断；合规拒答 '+pct(d['results']['hf']['contact/missing_atom']['refusal_protocol_accuracy'])],
        ['固定工具',pct(d['results']['hf_fixed_tools']['contact/coordinates']['pair_acc_macro_group']),'48请求；48次真实工具调用'],
        ['提示式Agent',pct(d['results']['hf_agent']['contact/coordinates']['pair_acc_macro_group']),'48请求；0次真实工具调用']])
    modelstatus=table(['配置','当前证据状态','可否纳入正式模型比较'],[
        ['Qwen3.5-9B 文本局部 Cα','开发对照与正式留出坐标轨已完成','可纳入当前这一轨'],
        ['Qwen3.5-27B','权重就绪、开发运行包已准备；未实跑','暂不可'],
        ['Prot2Chat 原生结构轨','20条开发请求、10个审计结构已准备；未实跑','暂不可'],
        ['强模型 Agent／固定工具','代码已准备；未实跑','暂不可'],
        ['口袋开放能力','未评估；无可信开闭真值','准确率为null']])
    contradictions=e['label_distance_contradictions']/e['nonabstaining_states']
    same=e['changed_same_answer_fraction_conditional_on_valid_both']
    headline=(f"Qwen3.5-9B 在223个构象对、2006题上的组宏平均 PairAcc 为 {pct(p['pair_acc_macro_group'])}，"
              f"95%区间 {ci(p['pair_acc_ci95'])}。始终回答接触的解析参照为 {pct(base['always_contact']['macro_group'])}。")
    relative=lambda path:__import__('os').path.relpath(path,docs).replace('\\','/')
    a=relative(analysis)
    docs.mkdir(parents=True,exist_ok=True)
    def write(name,text):(docs/name).write_text(text.strip()+'\n',encoding='utf-8',newline='\n')
    runtime=load(analysis/'runtime_audit.json')
    runtime_table=table(['项目','正式留出记录'],[
        ['检查点身份摘要',runtime['checkpoint_identity_sha256']],
        ['GPU',runtime['gpu_as_recorded']],['实际记录精度',runtime['dtype_as_recorded']],
        ['Torch / Transformers / CUDA',runtime['torch']+' / '+runtime['transformers']+' / '+runtime['cuda']],
        ['实际最长输入 / 输入上限 / 输出上限',str(runtime['maximum_formal_input_tokens'])+' / '+str(runtime['input_limit'])+' / '+str(runtime['output_limit'])],
        ['逐条输入长度核对',str(runtime['token_lengths_cross_checked'])],['正式输入token ID另行重分词','本轮未执行']])
    report=f'''# 同序列构象评测的本地分析进展 2026年10月31日

{headline} 当前数据支持“该检查点在此输入协议下存在明显的接触回答偏向”，尚不足以概括其他通用或蛋白质原生模型。

本轮已完成冻结完整性核查、全部4012条坐标输入独立复算、原始响应与解析结果逐条比对、分组统计与误差分层、3幅图、文献核对及论文阶段稿。没有新增模型推理或训练。第三周原方案整体继续记为未完成。

## 正式留出结果

{main}

PairAcc要求同一题的A、B两态分类均正确。先在每个构象对内平均，再在由同源关系或数据依赖关系连接的保守分组内平均，最后对132组等权平均。误差条为2000次分组bootstrap的百分位区间；题目不是2006个独立样本。历史代码把构象对统计单元称作protein，本报告明确写作“构象对宏平均”。

模型相对“始终回答接触”的组宏平均差为 {delta['macro_block_difference']*100:+.3f} 个百分点，事后配对分组bootstrap的95%区间为 [{delta['ci95'][0]*100:.3f}, {delta['ci95'][1]*100:.3f}] 个百分点（10000次，seed=20261031）。区间包含0，当前比较未显示模型优于该参照；也不能据此证明统计等价或显著劣于参照。两个固定策略及坐标程序不是额外语言模型。

![正式留出PairAcc及解析参照]({a}/figures/formal_pair_accuracy.png)

## 变化类别与证据误差

{transitions}

变化题共672题，稳定题共1334题。667道变化题的两态均得到有效、未拒答的分类，其中654道给出相同答案，占 {pct(same)}。另5道变化题至少一态拒答，保留在主评分分母中。此比例描述输出未随真实变化正确改变，不直接确定内部表示或因果瓶颈。

3990条未拒答、格式有效的单态回答中，3165条的分类与自身所报距离在8 Å阈值下矛盾，占 {pct(contradictions)}；其中349条距离距坐标真值不超过0.5 Å，但分类仍错。高置信错误（事后阈值confidence≥0.9）为1993条。数值距离绝对误差中位数为 {e['distance_absolute_error_quantiles_angstrom']['p50']:.3f} Å。这些是事后描述，不取代冻结主指标。

分类正确且原子标识、距离与分类一致的证据 PairAcc，按构象对宏平均为 {pct(p['evidence_pair_acc_macro_protein'])}。分类分数与证据分数必须同时报告。

![真实与预测变化类型]({a}/figures/transition_confusion.png)

可追溯案例见 [private_auditable_cases.json]({a}/private_auditable_cases.json)。每个条件取按ID排序的前三条，展示真实坐标、程序距离和原始回答；该选择用于复核，不作为随机代表性样本。

## 已有开发对照

{dev}

![开发对照]({a}/figures/development_controls.png)

开发集只含12对、24题。准确几何事实和固定工具下的改善提示输入定位、数值计算或输出一致性是候选问题，尚不能据此定位唯一机制。相同的SE(3)或匿名化分数不能单独证明可靠不变性，因为错误常量预测也可能不变。Agent没有调用工具，不能用这一配置声称规划优于或劣于固定工具。

## 冻结集合与覆盖

{inventory}

各任务层可能复用同一构象对，不能把表中对数直接相加。冻结主开发池为57对、606题，实际已运行诊断子集为12对、24题；与较早的数据版本及其开发核心统计分别解释。主留出为223对、2006题、132个保守统计块。主开发与主留出在构象对ID、序列组、同源组、依赖组上交叉均为0；这不证明模型预训练从未见过相关蛋白。

界面留出只有2对、19题且未运行；门控以有限家族的几何辅助任务为主，不能据此提出广泛跨家族能力结论。口袋开闭没有可信真值，准确率为null。

## 待完成的模型与论文结论

{modelstatus}

当前可写数据构建、几何标签、实验协议、单检查点结果与错误分析。原生编码器瓶颈、强模型比较、Agent规划收益和训练迁移结论仍需对应实跑证据。Prot2Chat的10结构只用于接口审计，20开发请求也不是论文规模的原生评测。

## 阅读与复现入口

- [方法与阶段性结果初稿](MANUSCRIPT_DRAFT.md)
- [当前数据卡](DATA_CARD.md)
- [相关工作核对](RELATED_WORK.md)
- [复算说明](REPRODUCE.md)
- [数值汇总]({a}/summary.json)、[223对统计]({a}/tables/protein_macro.json)、[132块统计]({a}/tables/conservative_blocks.json)

这些材料含正式留出答案或答案的派生信息，仅供内部研究分析；不作为待跑模型输入。本轮不调整划分、题目、提示、阈值或检查点，也不从事后结果选择下一轮测试样本。
'''
    write('REPORT.md',report)
    draft=f'''# 同序列蛋白构象几何依据评测 阶段性论文初稿

## 摘要

蛋白质问答系统的语言答案质量并不直接说明其是否依据当前输入构象进行判断。我们以严格同序列的两构象为配对单位，构建可由坐标复算的Cα接触问题，并将两态判断正确性与数值证据正确性分开评估。当前完成的Qwen3.5-9B文本局部坐标轨包含223个留出构象对、2006道配对题和4012次单态请求。其组宏平均PairAcc为 {pct(p['pair_acc_macro_group'])}，95%区间为 {ci(p['pair_acc_ci95'])}；无需读取坐标的恒定接触参照达到 {pct(base['always_contact']['macro_group'])}。模型在绝大多数有效变化题上给出相同两态分类，并存在大量分类与自报距离矛盾。12对开发诊断中的准确几何事实和固定工具配置表现较好，提示需要进一步区分输入解析、数值计算和输出一致性。结果仅适用于该检查点与局部坐标协议；强通用模型和Prot2Chat比较尚待完成。

## 研究问题与相关工作

我们检验：当序列、查询原子及任务定义保持固定时，改变实际输入构象能否使模型正确改变几何判断。研究关注当前结构状态，不推断真实动力学、结合自由能或模型已形成完整蛋白质世界模型。

[Prot2Chat](https://arxiv.org/abs/2502.06846) 与 [ProteinGPT](https://arxiv.org/abs/2408.11363) 提供将蛋白质序列和结构连接到语言问答的路线；本研究需要额外检验答案是否依赖配对构象中的实际几何。[ProMiSE](https://proceedings.mlr.press/v306/ku26a.html) 评估多状态结构预测与采样，[CryptoBench](https://pubmed.ncbi.nlm.nih.gov/39693053/) 聚焦隐蔽结合位点预测；二者与给定构象后的几何判断目标不同。[Fold2Reason](https://arxiv.org/abs/2609.38879) 研究蛋白结构监督后训练及外部推理迁移；当前实验不包含新训练。[VenusX](https://ai4protein.github.io/venusx/) 的功能层级任务与跨家族划分可作为评测设计参考。本文不主张首次提出蛋白质几何问答。

## 数据与标签

候选构象经序列与原子映射、几何质量检查和既有AI辅助审查后分配至冻结集合。当前主开发池为57对606题；留出池为223对2006题。主开发与留出的序列组、同源组和依赖组不重叠。统计独立性按132个保守分组处理，不把同一蛋白上的相关残基问题视作独立样本。

接触定义为两指定Cα原子的欧氏距离严格小于8 Å；真值来自实际沉积坐标。本轮对所有4012条已运行输入独立复算距离，和冻结标签的最大绝对差为 {s['validation']['coordinate_truth_max_abs_delta_angstrom']:.3g} Å。报告的真值描述选定沉积构象的几何，不校正电子密度、不保证生物学总体代表性。没有可信口袋开闭标签的项目保持未评估。当前界面与门控覆盖仅支持有限辅助诊断。

## 输入协议与运行设置

单态隔离协议分别输入同一问题的两份构象，在评测器侧配对输出。文本轨包含序列、查询原子及其相邻序列窗口内的局部Cα坐标，两态使用相同裁剪规则；这不是完整全原子结构轨。12对开发诊断覆盖坐标、几何事实、SE(3)、重编号、匿名化、序列单独输入、缺失原子、结构替换、双态、顺序交换和相同输入对照。正式留出本次仅运行coordinates条件。

当前语言模型为固定Qwen3.5-9B检查点；开发多个运行配置不能计为多个模型。输入上限4096 token，输出上限512 token，确定性生成、不启用thinking且不静默截断；开发审计最长输入1240 token。原始响应、解析JSON、请求与缓存身份以及运行信息保留，评分在本地读取评测器标签执行。原生模型后续需另行核验完整主链、实际编码器张量和特征。

## 指标与统计

PairAcc要求配对题的A、B两态分类均正确。证据PairAcc进一步要求原子标识正确，所报距离在0.5 Å容差内，且分类与所报距离在8 Å阈值下相符。主报告先在构象对内平均，再在同源或依赖关系连通的分组内平均，对分组等权。主95%区间复用冻结评分器的2000次分组bootstrap；变化类别和输出错误分层属于事后分析。拒答和技术失败分别报告；序列单独输入等证据不足任务不报告几何准确率。

## 阶段性结果

{main}

模型相对恒定接触参照的事后配对分组差为 {delta['macro_block_difference']*100:+.3f} 个百分点，95%区间 [{delta['ci95'][0]*100:.3f}, {delta['ci95'][1]*100:.3f}]，未显示优于该参照。该结果不等于统计等价证明。

变化题672道，稳定题1334道。在两态均有有效、未拒答输出的667道变化题中，654道仍给出相同分类（{pct(same)}）。模型的有效未拒答单态回答3990条，其中3165条分类与自身距离陈述相矛盾（{pct(contradictions)}）。这些观察支持对输出的结构依据和证据一致性提出质疑，不能直接断言内部编码器不含构象信息。

开发集原始坐标PairAcc为33.33%，几何事实和固定工具配置均为100%；前者是信息访问条件变化，后者提供了真实几何计算能力，不能把改善全部归因于语言推理增强。提示式Agent未实际调用工具，当前记录不足以评价规划优势。

## 局限与待补实验

当前正式结果只有一个语言模型检查点、一类几何任务和一种输入条件。主留出类别分布为gained=325、lost=347、retained=665、absent=669，主分数可能掩盖变化类别与稳定类别的巨大差异；保留冻结主指标，同时报告分层结果。分组隔离不排除预训练暴露或所有生物学依赖。原生模型、强模型及其工具对照尚未运行；现阶段不提出跨模型普遍性、编码器因果瓶颈、Agent收益或训练泛化结论。AI辅助审查不能写成人类专家签署；口袋能力不计算准确率。公开发布前需沿既有权利清单完成实际署名及所有剩余发布事项。

## 下一步实验

在可用GPU环境完成CPU预检与短测后，补齐强模型的原始输入、固定工具及Agent开发配置，并完成Prot2Chat十结构真实编码器审计及20条开发请求。开发接入通过后，再按冻结范围进行相应正式评测。保留局部坐标轨与完整原生骨架轨的信息访问差异。表示探针和轻量训练以核心实验证据与资源为前提，不用于替代未完成的基线比较。
'''
    write('MANUSCRIPT_DRAFT.md',draft)
    card=f'''# 当前分析数据卡 2026年10月31日

本数据卡描述本轮冻结评测与已有结果分析，供内部论文准备使用。它不替代旧版本数据卡或最终公开许可文件。

## 用途与统计单位

主要用途为给定实际构象后的同序列Cα接触判断与两态证据核验。当前主留出223个构象对、2006题、4012条单态输入，保守统计块132个。蛋白质、多状态关系与数据来源依赖使问题相关，不能按2006个独立样本报告置信度。

{inventory}

## 输入与标签

文本轨使用序列、查询原子和局部Cα坐标，窗口为查询残基周围序列半径2的并集，两态一致。标签阈值严格为8 Å，数值证据容差0.5 Å。标签仅描述所选沉积坐标。精确序列与原子映射、质量及排除来源以冻结输入清单为准；本轮复算不重新放行隔离项目。

当前冻结主开发池57对606题与实际已跑12对24题不同。原生准备包另有1个开发构象对的20条请求及10个真实结构审计输入；后者不增加问答样本数。不同任务层可能复用构象对，表中对数不作简单求和。

## 划分与偏差

本轮确认主开发与主留出在构象对、序列组、同源组、依赖组ID上无交叉。该核查不等于预训练无污染，也不保证所有远程同源或生物学依赖已排除。留出四类题数为325、347、665、669，变化与稳定合计分别672和1334；分层结果必须与总分一起阅读。

## 审查和可用性

审查沿用程序与AI辅助证据链，人类签署仍为0。本轮没有补造人工批准。门控与界面只保留已有明确定义的辅助几何；当前不足以支持广泛跨家族能力结论。口袋开放标签不可用，status=not_evaluated、accuracy=null；不能写成模型得分0。

## 来源、许可与安全边界

候选来源和第三方条款沿用项目 [来源权利清单](../publication_candidate/source_rights.md) 与 `review/release_completion_20261025` 的后续记录；旧清单的历史未决状态不在本卡中自动宣告闭合。用户已同意自有代码MIT与新增标注CC BY 4.0，实际版权署名仍待补充。当前文档和分析含正式留出真值及派生信息，只用于内部统计与论文准备，不上传给待评测模型、不改变其提示或选题。

## 版本与复现

冻结计划SHA256：`{s['validation']['frozen_plan_hash']}`。本轮检查 {s['validation']['frozen_plan_artifacts_checked']} 项冻结计划工件和65项文本验收文件；4012条输入距离复算与原始JSON核对通过。数值汇总见 [summary.json]({a}/summary.json)，运行入口见 [复算说明](REPRODUCE.md)。本卡不是最终公开发布声明。
'''
    write('DATA_CARD.md',card)
    literature=table(['工作','发表状态','已有目标','本项目定位与边界','核对来源'],[
        [r['id'],r['publication'],r['task'],r['relation'],f"[来源]({r['verified_url']})"] for r in LITERATURE])
    write('RELATED_WORK.md',f'''# 相关工作与评测边界核对

核对日期：2026年10月31日。此次更新围绕6项直接相关工作核对书目、官方摘要、任务定义和必要方法片段；不将资源可访问写成性能复现，也不将所有记录写成全文精读。

{literature}

ProteinGPT的MLGenX workshop与ICLR主会明确区分；Fold2Reason仍按预印本记录。CryptoBench的在线发表日期与卷期标识分别记录，1107为原文结构数。ProMiSE的多状态采样、VenusX的功能理解，以及本项目给定构象后的几何判断不能混用评分目标。上述区别支持研究定位，不构成“首次提出”声明。

与现有工作的差异应落实为同序列A/B配对、实际输入替换、数值证据核验和独立样本统计。当前正式结果只有一个检查点；文献中的其他模型不是已完成实验行。需要新证据后再补相应比较表。
''')
    dump(analysis/'literature_verification.json',{'checked_date':'2026-10-31','records':LITERATURE,'scope':'bibliography, official abstract/task descriptions and necessary method excerpts; not a fulltext reading or performance reproduction','primary_sources_only':True})
    write('REPRODUCE.md',rf'''# 本地结果分析复算说明

本分析复用已保存的模型响应，不产生模型推理、GPU作业或API费用。工作目录为项目根目录 `E:/proteinbenchmark`。保留本次产物，复算时选择新的输出目录：

```powershell
.\.venv\Scripts\python.exe -m conformation_grounding.cpu_paper_progress_20261031 --output review/cpu_paper_progress_20261031_recheck
.\.venv\Scripts\python.exe -m conformation_grounding.write_cpu_paper_report_20261031 --analysis review/cpu_paper_progress_20261031_recheck --docs docs/paper_progress_20261031_recheck
```

第一步校验冻结计划、源数据与65项文本验收文件；从冻结配置选取4012条请求，独立计算可见查询坐标的欧氏距离，并逐条重解析原始回答。主分数必须与历史评分相同，才生成派生表与图。新目录中包含正式留出标签和原始回答，不可整体上传给待跑模型。

## 文件与统计定义

{runtime_table}

检查点完整性采用独立preflight中的逐文件SHA256与all_matched=true记录。旧backend元数据中的weight_sha256_status文本不作为此项核验证据。正式留出输入长度逐条与运行记录一致；本轮没有另外重分词生成正式输入token ID，不能把长度一致写成独立token张量重建。实际记录的精度照录，不据此推断硬件是否原生加速该精度。

- `summary.json`：历史主分数、解析参照和事后错误描述。
- `private_state_analysis.jsonl`、`private_paired_analysis.jsonl`：逐单态与逐配对题的可追溯派生记录。
- `tables/protein_macro.json`：223个构象对的结果。
- `tables/conservative_blocks.json`：132个保守统计块，先平均构象对，再对统计块等权。
- `tables/data_inventory.json`：冻结准入集合按任务层汇总。
- `private_auditable_cases.json`：按明确谓词和ID排序确定的示例，非随机代表性抽样。
- `figures/`：3幅图各含300dpi PNG与矢量PDF、SVG。

主PairAcc及区间复用冻结评分器；模型减恒定接触参照的事后差异使用同一批保守统计块配对重采样，seed=20261031、10000次。错误比例的分母分别列明，拒答不当作有效分类。恒定策略不读取坐标，坐标校准参照直接复算查询距离；二者都不是额外LLM。

本次没有改变模型、阈值、划分或评分器，不以事后错误选择未来测试题。依赖本机既有Python、NumPy和Matplotlib。强模型与Prot2Chat实际运行，以及最终论文模型覆盖验收仍另行完成。
''')
    dump(analysis/'document_generation.json',{'documents':{p.relative_to(ROOT).as_posix():sha256(p) for p in docs.glob('*.md')},
        'source_summary_sha256':sha256(analysis/'summary.json'),'generator_sha256':sha256(Path(__file__))})
    print(docs)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--analysis',type=Path,default=ROOT/'review/cpu_paper_progress_20261031')
    p.add_argument('--docs',type=Path,default=ROOT/'docs/paper_progress_20261031')
    p.add_argument('--refresh-generated',action='store_true');a=p.parse_args();main(a.analysis,a.docs,a.refresh_generated)
