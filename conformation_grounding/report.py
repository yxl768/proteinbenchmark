from __future__ import annotations

import csv
from collections import Counter

from .io import ROOT, load, read_jsonl


def percent(value):
    return "—" if value is None else f"{value * 100:.2f}%"


def main():
    base = ROOT / "runs" / "pilot_v1"
    data = load(base / "data_summary.json")
    manifest = read_jsonl(ROOT / "data_manifest" / "pilot_manifest.jsonl")
    truths = read_jsonl(ROOT / "labels_private" / "pilot_labels.jsonl")
    models = [load(path) for path in sorted(base.glob("*/metrics.json"))]
    language_runs = [model for model in models if model["is_language_model"]]
    language_status = ("已记录语言模型先导调用；请求数和技术失败见各运行结果，不据此作正式家族隔离测试结论。"
                       if language_runs else "语言模型 GPU 推理尚未运行，不能据此判断 LLM 是否忽略构象。")
    same_accession = sum(row["source_candidate"]["pdb_A"] == row["source_candidate"]["pdb_B"] for row in manifest)
    lines = ["# 同序列异构象：真实结构先导实验记录", "", "记录日期：2026-10-08（Asia/Shanghai）。", "",
        "当前完成数据准备、坐标真值、输入对照、确定性与恒定预测控制实验。" + language_status, "",
        "## 实际数据", "",
        f"- 审计 {data['attempted_candidates']} 个候选，保留 {data['accepted_pairs']} 对，覆盖 {data['exact_sequence_groups']} 个完整序列组。",
        f"- 来源：ProMiSE {data['sources'].get('ProMiSE', 0)} 对，CryptoBench {data['sources'].get('CryptoBench', 0)} 对。",
        f"- {data['questions']} 道配对问题；每道生成12条单态请求与3条双态请求，共 {data['questions'] * 15} 条/系统。",
        f"- 标签分布：形成 {data['labels'].get('gained', 0)}、消失 {data['labels'].get('lost', 0)}、持续接触 {data['labels'].get('retained', 0)}、持续不接触 {data['labels'].get('absent', 0)}。",
        f"- {same_accession} 对来自相同 PDB 条目的不同链；其余来自不同条目。所有任务仅比较单链内部 Cα 几何。",
        "- 主阈值为距离 <8 Å；清晰集合仅保留 ≤7 Å 或 ≥9 Å；同链序列间隔 ≥6。",
        "- 稳定题要求两态距离差 ≤0.5 Å；持续不接触题的距离不超过14 Å，用于减少过于容易的负例。",
        "- 查询点按标签分层抽样，是诊断性题集，不代表天然结构中四类接触的发生率。",
        "- 裁剪仅按所问残基的序列位置 ±2，A/B可见原子集合一致；完整序列相同。", "",
        "## 已运行的控制结果", "",
        "以下按完整序列组宏平均。确定性控制程序各处理全部4,905条请求；语言模型若仅运行子集，会列出请求数，不能作为完整先导集排名。恒定预测的数值证据为空，因此证据评分为零。", "",
        "不同子集/协议的行不构成共同排名；尤其候选测试集的几何控制不是语言模型正式测试。", "",
        "| 系统 | 题集/协议 | 请求数 | 技术失败率 | 单态准确率 | PairAcc | 变化题 PairAcc | 有证据 PairAcc | 双态 TripletAcc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    names = {"geometry": "确定性几何程序", "constant_contact": "恒定接触", "constant_no_contact": "恒定不接触"}
    for result in models:
        coordinate = result["metrics"].get("coordinates", {})
        dual = result["metrics"].get("dual", {})
        config_path=base/result["run_name"]/"run_config.json"
        import_path=base/result["run_name"]/"metrics.import.source.json"
        request_set=load(config_path).get("request_set", "pilot_v1") if config_path.exists() else (load(import_path).get("request_set","pilot_v1（远端汇总）") if import_path.exists() else "pilot_v1（远端汇总）")
        lines.append("| " + names.get(result["run_name"], result["run_name"]) + f" | {request_set} | {result['selected_requests']} | " + " | ".join(percent(value) for value in (
            coordinate.get("technical_failure_rate"), coordinate.get("accuracy_macro_sequence"), coordinate.get("pair_acc"), coordinate.get("changed_pair_acc"),
            coordinate.get("evidence_pair_acc"), dual.get("triplet_acc"))) + " |")
    if language_runs:
        request_index = {row["request_id"]: row for row in read_jsonl(ROOT / "questions" / "pilot_requests.jsonl")}
        truth_index = {row["question_id"]: row for row in truths}
        lines += ["", "## 语言模型运行范围与诊断", ""]
        for result in language_runs:
            directory = base / result["run_name"]
            lines += [f"### {result['run_name']}", "", "| 条件 | 单态准确率 | PairAcc | 变化 PairAcc | 有证据 PairAcc |", "|---|---:|---:|---:|---:|"]
            for variant in ("coordinates","sequence_only","facts","se3","renumber"):
                metric=result["metrics"].get(variant)
                if metric:
                    lines.append(f"| {variant} | " + " | ".join(percent(metric.get(key)) for key in
                        ("accuracy_macro_sequence","pair_acc","changed_pair_acc","evidence_pair_acc")) + " |")
            lines.append("")
            if not (directory / "run_config.json").exists() or not (directory / "responses.jsonl").exists():
                flags="已回收并校验全部逐题评分标记，但不是完整预测/回答文本；配对统计见 metrics_paired_exploratory.json。" if (directory/"scored_flags.import.json").exists() else "逐题评分尚未回收。"
                lines += [f"运行 `{result['run_name']}`：已回收远端汇总 {result['received_responses']}/{result['selected_requests']} 条；{flags}原始回答保留在集群，不据汇总生成虚构的逐条回答诊断。", ""]
                continue
            config = load(directory / "run_config.json")
            if config.get("request_set"):
                custom_lock = load(ROOT / config["request_set"])
                request_index.update({row["request_id"]:row for row in read_jsonl(ROOT / custom_lock["requests_path"])})
            selected = [request_index[key] for key in config["selected_request_ids"]]
            question_ids = {row["question_id"] for row in selected}
            composition = Counter(truth_index[key]["change"] for key in question_ids)
            lines.append(f"运行 `{result['run_name']}`：{len(question_ids)}道问题，{result['received_responses']}/{result['selected_requests']}条响应；问题类型 {dict(composition)}；逐调用耗时合计 {result['elapsed_seconds']:.2f}秒（不含加载和调度）。")
            responses = read_jsonl(directory / "responses.jsonl")
            diagnostics = Counter()
            denominators = Counter()
            for response in responses:
                request = request_index[response["request_id"]]
                prediction = response.get("prediction") or {}
                distance = (prediction.get("evidence") or {}).get("distance_angstrom")
                if response.get("error") or prediction.get("abstain") or prediction.get("answer") not in ("contact", "no_contact"):
                    continue
                if isinstance(distance, (int, float)) and not isinstance(distance, bool):
                    variant = request["variant"]
                    denominators[variant] += 1
                    diagnostics[variant] += prediction["answer"] != ("contact" if distance < 8 else "no_contact")
            for variant in ("coordinates", "sequence_only", "facts"):
                metric = result["metrics"].get(variant)
                if metric:
                    lines.append(f"- {variant}：单态准确率 {percent(metric['accuracy_macro_sequence'])}，PairAcc {percent(metric.get('pair_acc'))}，变化题PairAcc {percent(metric.get('changed_pair_acc'))}，有证据PairAcc {percent(metric.get('evidence_pair_acc'))}；自己报告的距离与接触标签矛盾 {diagnostics[variant]}/{denominators[variant]}条有效数值回答。")
            if not (composition.get("gained") or composition.get("lost")):
                lines.append("- 本运行没有变化题；纯序列在稳定题上正确不能说明能区分相同序列的不同构象。")
            lines.append("")
        lines += ["v1双态提示列出了gained/lost/retained/absent，但未逐项定义；尤其retained/absent有解释歧义，双态结果只作为流程诊断。后续双态版本应明确定义：gained=no_contact→contact，lost=contact→no_contact，retained=contact→contact，absent=no_contact→no_contact。现有冻结输入与响应保留，不事后改写；当前核心对照仅使用定义明确的单态二分类。", ""]
    status_path = base / "cluster_status.json"
    if status_path.exists():
        status = load(status_path)
        core = status.get("qwen_core")
        if core:
            lines += ["## 核心评测提交与预算", "",
                f"作业 {core['job_id']}，运行名 `{core['run_name']}`，{core['questions']}题、{core['requests']}条坐标/纯序列请求。最近记录状态：{core['status_last_observed']}；完整结果是否已收回：{core['metrics_received_locally']}。",
                f"用户预算8 GPU小时；全部已完成本项目GPU作业的实际分配用量 {status['gpu_budget'].get('actual_completed_gpu_hours',0):.4f} GPU小时，剩余 {status['gpu_budget'].get('remaining_gpu_hours_final',0):.4f} GPU小时。当前没有本项目GPU任务继续运行。加载与失败调用计入，排队及重复job-step记录不计；最终源记录见 followup_audit.import.json。完整研究仍受模型资源及人审限制。", ""]
    audit_path=base/"followup_audit.import.json"
    if audit_path.exists():
        audit=load(audit_path)
        lines += ["## 同题工具流程对照与接口诊断", "", "三个运行使用逐字相同的请求ID序列，16道配对题、32次单态请求、8个完整序列组。这里的agent是提示式JSON工具协议，不是原生function-calling框架。strict_json_v2在观察旧接口失败后新增，属于探索性接口修复，原始失败和成本保留。", "",
            "| 运行 | PairAcc | 有证据PairAcc | 技术失败 | 模型调用 | 实际工具调用 | 输入/输出token | 调用秒数 |", "|---|---:|---:|---:|---:|---:|---|---:|"]
        for name,cost in audit["tool_runs"].items():
            metric=load(base/name/"metrics.json")["metrics"]["coordinates"]
            lines.append(f"| {name} | {percent(metric['pair_acc'])} | {percent(metric['evidence_pair_acc'])} | {percent(metric['technical_failure_rate'])} | {cost['model_calls']} | {cost['tool_calls']} | {cost['input_tokens']}/{cost['output_tokens']} | {cost['elapsed_call_seconds']:.2f} |")
        lines += ["", "固定流程用真实几何工具计算距离，再交给同一模型读出；其100%结果归于工具辅助流程，不证明LLM内部算出了距离。旧agent的全部失败属于JSON格式问题；修正后虽可解析，但依旧0次实际工具调用，证据PairAcc仍为0%。因此目前不能宣称成功建立了可靠的自主工具agent，也不能把结果外推到其他agent框架。", ""]
        lines += ["## 执行完成与发布门槛", "", "- 核心坐标/序列、代表事实/变换/缺失证据、固定工具与两种提示式agent运行均已执行并保存。检查点13个文件的SHA-256已回收。", "- 原始回答保留在集群；本地汇总是标明来源的语义JSON副本，核心逐题评分标记已完整路由校验，不冒充本地原始响应。", "- 原先导30对和新增候选19对完成AI辅助图像审查，但人类研究者批准仍为0；外部专家审核按用户决策暂缓。", "- 155对/142操作性家族组件的候选测试输入已冻结并完成几何控制；家族组件聚合与bootstrap另存于 geometry_holdout_candidate_v2/metrics_family.json，仅为程序QA。人审及结构域泄漏检查未完成，禁止语言模型正式评分。", "- Prot2Chat原生接口已准备、严格先导覆盖仅1对，完整权重/集群传输仍未就绪，尚无原生实测结果。较大通用模型仍需集群权重或内部推理服务；用户选择不使用付费API，费用上限0。", "- ESM3结构编码器/DPLM原生表示探针及小型ESM3 codec重建的实际CPU结果见后续章节；完整模型/任务覆盖、正式门控/腔体/匹配伙伴界面与LLM训练仍缺，不能称为整份研究方案全部完成。", ""]
    paired_path=base/"qwen35_csu_core327/metrics_paired_exploratory.json"
    if paired_path.exists():
        paired=load(paired_path)
        lines += ["## 核心对照的探索性配对统计", "", "按相同30个完整序列组配对bootstrap 10,000次；不是正式家族测试，也不是事前注册比较。序列提示明确要求无坐标时拒答，分数差包含拒答行为影响。", "",
                  "| 指标 | 坐标−序列差值 | 配对95%区间 |", "|---|---:|---|"]
        for item in paired["comparisons"]:
            lines.append(f"| {item['metric']} | {item['difference']*100:+.2f}个百分点 | [{item['ci95'][0]*100:+.2f}, {item['ci95'][1]*100:+.2f}]个百分点 |")
        lines += ["", "序列轨数值偶然接近真值不等于来自实际结构的证据；不根据坐标相对优势推断普遍的结构理解或动力学能力。", ""]
    lines += ["", "确定性程序通过旋转平移、重编号、A/B交换、同结构重复和缺失原子诊断。序列输入下该程序没有坐标，选择拒答；这不构成序列模型的性能结果。",
        "", "恒定预测的单态准确率为50%，却不能答对任何真值变化的完整配对。它们仍可获得100%的旋转/重编号答案一致率，说明必须同时检查正确性。",
        "", "## 标签核验与排除", "",
        "完整构建体序列来自 mmCIF 的 entity_poly_seq，逐位置比较化学残基名；没有只比较已解析残基或 UniProt 编号。",
        "链和残基映射使用 label_seq_id，并保留作者编号和插入码。ProMiSE装配链通过官方同样的 Gemmi AddNumber 规则核实；不跨链计算接口。",
        "原子解析分别使用 Biopython MMCIF2Dict 与 Gemmi；距离分别使用 NumPy 向量范数与逐坐标标量计算。所选327道问题两种计算的最大差异为 "
        + f"{data['max_independent_distance_error_angstrom']:.3g} Å。该一致性不代表实验坐标没有测量误差。",
        "", "| 排除原因 | 个数 |", "|---|---:|"]
    translations = {"full_construct_sequence_mismatch": "完整构建体序列不一致",
        "noncanonical_or_modified_polymer": "非标准或修饰残基", "author_chain_not_found": "上游链在当前原始文件中无法定位",
        "disulfide_topology_mismatch": "二硫键注释不一致（保守排除）", "no_clear_contact_change": "没有跨越缓冲区的接触变化",
        "covalent_adduct_or_crosslink": "共价加合物或交联", "insufficient_common_ca_coverage": "共同Cα覆盖率不足"}
    for reason, count in sorted(data["rejection_reasons"].items(), key=lambda item: -item[1]):
        lines.append(f"| {translations.get(reason, reason)} | {count} |")
    example = next(row for row in truths if row["change"] == "lost")
    entry = next(row for row in manifest if row["pair_id"] == example["pair_id"])
    lines += ["", "## 一道真实测量示例", "",
        f"问题 `{example['question_id']}`：规范残基 {example['residues'][0]} 和 {example['residues'][1]}。",
        f"A为 `{entry['raw_A']}`，原始链 `{entry['metadata_A']['auth_chain']}`；B为 `{entry['raw_B']}`，原始链 `{entry['metadata_B']['auth_chain']}`。",
        f"距离从 {example['distance_A_angstrom']:.4f} Å 变为 {example['distance_B_angstrom']:.4f} Å，变化 {example['delta_distance_angstrom']:+.4f} Å；接触消失。上述PDB身份仅在报告/评测器中可见，未放入模型提示。",
        "", "## 当前适用范围与尚未完成的实验", "",
        "1. 原30对全部作为先导开发集，不进入未见家族测试。新增216对的家族/Pfam操作性隔离已完成；155对、142个组件的测试候选及输入已锁定，但人审和结构域复查未完成，正式语言模型评分禁止。不能把30个序列组当作30个无同源关系的真家族。",
        "2. 原30对完成自动核验及AI辅助逐对图像审查；14对带警告，人类专家批准仍为0。检查表在 review/visual_review.csv，AI意见在 review/agent_visual_decisions.json。两处短CA相邻距离的原始肽键角度落在顺式范围，并非断链证据，详见 review/source_backbone_anomalies.json。",
        "3. 语言模型核心仍只有Cα接触轨。新增开发集位点距离代理、固定ROI诊断和真实ESM3结构token编码器CPU探针见下节；它们不是正式生物学门控/口袋标签，也不是完整ESM3问答实验。Prot2Chat完整权重/原生推理、较大通用模型、匹配伙伴界面、重建、DPLM与LLM训练尚待资源/注释。",
        "4. 中南大学实验包已上传。环境作业20355888在gpu2Q/normal中以1 CPU、0 GPU运行并产生日志，确认现有Python3.11环境、PyTorch2.6.0+cu118、Transformers5.19.0和Qwen3.5-9B本地分片。现有环境与权重只读复用。",
        "5. 核心对照全327题完成；实际用量通过sacct审计。13个检查点文件SHA-256已在远端审计文件中保存，共享权重/环境未改动。本地原始回答未全部回收这一限制保持显式。",
        "6. 候选来源偏向构象变化，标签按诊断需求采样；本实验不估计天然状态概率，也不推断运动路径、亲和力或自由能。",
        "", "## 可复现文件", "",
        "- data_manifest/pilot_manifest.jsonl：来源、链、完整序列组、原始结构及标准化输入哈希。",
        "- data_manifest/audit.jsonl：完整候选审计与排除记录。",
        "- structures/raw/：原始mmCIF及下载URL、UTC时间和SHA-256。",
        "- mapping/：规范序列位置到原始链/编号/插入码的映射。",
        "- questions/pilot_requests.jsonl：模型输入及评测器路由信息；模型只收到prompt。",
        "- labels_private/：坐标真值、独立复算与请求目标。",
        "- runs/pilot_v1/：参数、数据锁、完整响应、逐条评分和汇总指标。",
        "- tests/test_pilot.py：距离、阈值、无证据、错误证据、输入隔离和控制变换检查。",
        "", "候选清单依据 [ProMiSE官方仓库](https://github.com/seoklab/promise-bench) 与 [CryptoBench官方数据](https://osf.io/pz4a9/)；实验坐标下载自 [RCSB PDB](https://www.rcsb.org/)。实际版本和哈希保存在 data_manifest/upstream/ 与每个原始结构的 source.json 文件中。", ""]
    extension=ROOT/'experiments/esm3_encoder_probes_dev_v1/summary.json'
    comparison=ROOT/'experiments/esm3_encoder_comparison_dev_v1.json'
    if extension.exists() and comparison.exists():
        esm=load(extension); comp=load(comparison); primary=comp['results']['h0_seed7']
        roi=load(ROOT/'experiments/geometry_extension_dev_v1/summary.json')
        lines += ['## 新增开发集扩展：已执行与仍待执行', '',
            '用户明确暂不使用付费API，API费用上限0；本轮新增GPU用量0，累计仍3.371944/8 GPU小时。', '',
            f"- 位点筛查：{roi['site_candidates']}个来源位点候选，{roi['gate_geometry_computed']}个距离代理、{roi['fixed_ROI_diagnostics_computed']}个固定ROI自由空间诊断已计算。距离代理不是专家标注的入口，ROI不是已验证的口袋体积；三例网格/Monte Carlo变化方向一致也不能推断亲和力。界面候选0，当前全链完整性规则排除了19对；需另寻匹配伙伴条目/审核合理的局部规则，不补假原子。",
            f"- 真实ESM3结构token编码器：训练/开发{esm['pairs_attempted']}对，{esm['eligible_questions']}/{esm['total_questions']}题支持；正式测试样本0。仅量化局部结构token特征，不包含1.4B多模态transformer或decoder。",
            f"- 线性探针按全部开发734题（5道不支持题记为不正确）家族宏平均PairAcc {percent(primary['full_development_denominator']['pair_macro_family'])}、变化PairAcc {percent(primary['full_development_denominator']['changed_pair_macro_family'])}。相同支持子集729题分别为{percent(primary['common_support']['pair_macro_family'])}和{percent(primary['common_support']['changed_pair_macro_family'])}。",
            '- 两种探针容量：线性65参数、MLP32 2113参数；64维冻结投影，400步、三种子、训练家族加权、训练归一化。序列/直接距离控制在同一CPU运行环境重跑，按同一支持子集配对比较；序列控制的变化PairAcc为0。零初始化的凸线性三次拟合相同，不能把相同值当作独立随机性证据。',
            '- 匹配支持子集的线性PairAcc相对序列控制提高26.18个百分点，49个操作性家族组件配对bootstrap 95% CI [19.59, 32.91]个百分点；仅探索性开发集，不是预注册正式检验。固定投影可能损失信息，弱探针结果不证明表示没有信息。',
            '- Token诊断：训练/开发429道可支持的接触变化题，未观察到两个查询端点token同时完全不变。这不是全结构token审计；也不能据此保证模型正确回答或正确重建。',
            '- 原始全forward与查询中心优化token相同，最大量化向量差1.19e-7；另在先导pair_0030两态的17个查询残基上验证共同刚体变换后token一致。仅组件回归检查，不是完整数据集SE3鲁棒性结论。',
            '- LLM训练：23对/17操作性家族、244配对单元/488独立事实，四组消融及三种子数据协议已冻结；尚未训练。实际token打包/内存与步时预算待预检，SE3增强不等于显式一致性损失。',
            '- 专家审查：49对审查包v2和邀请稿已准备；无收件人/截止日期，未发送，人类批准0。阶段一无标签测量，阶段二参考答案/图，不是全程参考盲审。正式测试候选仍NOT_APPROVED。',
            '- Prot2Chat官方组件下载校验成功；完整约17.5 GB权重、传输入口尚待确定。较大本地对照拟Qwen3.5-27B（官方清单约55.6 GB），门户本项目目录仅见9B；不是全中心库存证明。', '',
            '可复现入口：`experiments/esm3_encoder_probes_dev_v1/summary.json`、`experiments/esm3_encoder_comparison_dev_v1.json`、`experiments/training_ablation_dev_v1/protocol.json`、`deliverables/expert_review_v2.zip`。', '',
            'ESM3组件依据[官方ESM3说明](https://github.com/Biohub/esm/blob/main/_assets/ESM3_README.md)与[官方模型构造代码](https://github.com/Biohub/esm/blob/main/esm/pretrained.py)；精确权重修订、SHA、发行包版本及本次实际加载源码SHA保存于实验摘要。', '']
    decision_path=ROOT/'review/expert_review_decision.json'
    if decision_path.exists():
        decision=load(decision_path)
        if decision['status']=='external_expert_review_deferred_at_user_request':
            lines += ['## 外部专家审核：用户暂缓决策', '',
                '2026-10-08用户决定“先跳过”。上文所列审查包/邀请为已准备的历史材料，现暂缓外部邀请、排期和审核，不再要求专家联系方式作为开发集实验前置条件。包、表单和邀请稿均保留，未修改历史材料或填写人类批准。',
                '开发结果注明“未经外部专家审核”；自动质量核验及歧义/缺失条目隔离继续执行。人工批准仍0，155对正式测试候选继续NOT_APPROVED，评分门禁未解除。API费用上限0、GPU总上限8小时不变。',
                '决策记录：`review/expert_review_decision.json`。', '']
    reconstruction_path=ROOT/'experiments/esm3_reconstruction_dev_v1/summary.json'
    dplm_path=ROOT/'experiments/dplm2_matched_comparison_dev_v1.json'
    if reconstruction_path.exists():
        rec=load(reconstruction_path); numeric=load(ROOT/'experiments/esm3_reconstruction_numeric_dev_v1.json')
        tolerance=next(r for r in numeric['tolerances'] if r['tolerance_angstrom']==.5)
        lines += ['## 后续实际执行：结构重建、DPLM与几何稳健性', '',
            '本节更新前文历史待办状态；外部专家审核继续暂缓，正式测试集仍未解封。全部新增实验为本机CPU开发集实验，不增加GPU或API用量。', '',
            f"- ESM3结构codec重建：全部{rec['selected_pairs']}对完整N/CA/C且≤512残基的开发候选均纳入，{rec['metrics']['paired_questions']}道配对题，4个操作性家族组。PairAcc/变化PairAcc/变化类别正确率均100%，技术失败0。",
            f"- 数值复核：家族宏平均距离MAE {rec['metrics']['distance_MAE_macro_family_angstrom']:.4f} Å、B−A差值MAE {rec['metrics']['delta_MAE_macro_family_angstrom']:.4f} Å。两态距离及差值均在0.5 Å误差内的配对率{percent(tolerance['both_state_distances_and_delta_correct_macro_family'])}，所以不能把100%接触标签正确写成精确重建。",
            '- 完整位置保留、无缺失补齐或重新编号；decoder只接收token，不接收原始坐标。刚体拟合只用于RMSD诊断，不用于任务距离。严格小子集结果不能外推到全部91对或完整ESM3语言问答。',
            '- 新界面来源筛查：固定种子从ProMiSE protein-induced抽取16个候选，排除既有冻结测试PDB。10个目标完整序列不一致、5个源链/化学审计失败、1个伙伴或化学计量不一致；无合格界面任务，未放宽条件。',
            '- 固定ROI敏感性：3对×2种预定义对齐锚点×3种半径×3种探针尺度，共54组协议；50组可算、4组因局部重原子缺失排除。48/50组网格与Monte Carlo变化方向一致，另2组小幅变化相反。原主诊断和标签未修改，不作为真实口袋开闭/亲和力标签。', '']
    if dplm_path.exists():
        comparison=load(dplm_path); dplm=load(ROOT/'experiments/dplm2_native_probes_dev_v1/summary.json')
        lines += [f"### DPLM原生表示对照：{comparison['common_development_questions']}道共同支持开发题", '',
            f"实际提取{dplm['pairs_attempted']}对训练/开发结构，支持{dplm['questions_supported']}/{dplm['questions_total']}题；匹配训练{comparison['matched_train_examples']}单态例。原生DPLM GVP/LFQ分词器、150M多模态模型及完整masked-structure序列对照均实际执行；未使用ESM3 token替代8192结构词表。", '',
            '| 表示/条件 | 线性PairAcc | 线性变化PairAcc | 三种子MLP PairAcc范围 |',
            '|---|---:|---:|---:|']
        for prefix,label in [('DPLM2/DPLM2_multimodal','DPLM2多模态完整最后隐层'),
                             ('DPLM2/DPLM2_sequence','同DPLM2，无提供结构的masked-S输入'),
                             ('DPLM2/DPLM2_native_tokenizer','DPLM2原生结构分词器组件'),
                             ('ESM3_token_encoder','ESM3结构分词器组件')]:
            key=(prefix+'_h0_seed7') if prefix.startswith('DPLM2/') else prefix+'/h0_seed7'
            linear=comparison['results'][key]['common_support']
            mlp=[comparison['results'][(prefix+f'_h32_seed{s}') if prefix.startswith('DPLM2/') else prefix+f'/h32_seed{s}']['common_support']['pair_macro_family'] for s in (7,17,27)]
            lines.append(f"| {label} | {percent(linear['pair_macro_family'])} | {percent(linear['changed_pair_macro_family'])} | {percent(min(mlp))}–{percent(max(mlp))} |")
        contrast=next(r for r in comparison['paired_family_bootstrap_comparisons'] if r['left']=='DPLM2/DPLM2_multimodal_h0_seed7' and r['right']=='DPLM2/DPLM2_sequence_h0_seed7' and r['metric']=='pair')
        lines += ['',f"DPLM同模型结构相对序列的线性PairAcc差{contrast['difference']*100:+.2f}个百分点，配对操作性家族bootstrap 95%区间[{contrast['ci95'][0]*100:.2f}, {contrast['ci95'][1]*100:.2f}]个百分点；探索性开发统计，不是正式未见家族检验。", '',
            '- 全部头64维固定投影、线性/MLP32、400步、种子7/17/27、训练归一化和家族加权；零初始化线性重复拟合相同。共同支持集和完整734题分母（不支持题记为不正确）均已报告。',
            '- 表中混合了完整DPLM最后隐层与两个结构分词器组件，仅为分阶段诊断，不是ESM3与DPLM完整模型排名。ESM3重建使用全部token流；端点token探针只看两个查询位置，信息范围不同，不能直接定位为LLM对齐瓶颈。',
            '- DPLM固定权重/源码修订、严格加载键数、mask/位置处理、原生full-forward一致性及运行环境均保存于protocol.json。新依赖隔离使用，本次并未训练基础模型或LLM适配器。', '',
            '结果入口：`experiments/dplm2_matched_comparison_dev_v1.json`、`experiments/dplm2_native_probes_dev_v1/summary.json`、`experiments/esm3_reconstruction_dev_v1/summary.json`、`experiments/ROI_parameter_sensitivity_dev_v1/summary.json`。', '',
            '实现依据[DPLM作者官方仓库](https://github.com/bytedance/dplm)、[原生结构分词器](https://huggingface.co/airkingbd/struct_tokenizer)及[官方ESM3解码代码](https://github.com/Biohub/esm/blob/main/esm/models/vqvae.py)，精确修订与实际下载SHA保存在resources。', '']
    (base / "pilot_report.md").write_text("\n".join(lines), encoding="utf-8")
    review_path = ROOT / "data_manifest" / "manual_review.csv"
    # Preserve review decisions when report generation is repeated.
    previous = {}
    if review_path.exists():
        with review_path.open(encoding="utf-8-sig", newline="") as stream:
            previous = {row["pair_id"]: row for row in csv.DictReader(stream)}
    with review_path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["pair_id", "source", "pdb_A", "chain_A", "pdb_B", "chain_B", "sequence_length", "common_ca_count", "questions", "review_status", "review_notes"]
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in manifest:
            writer.writerow({"pair_id": row["pair_id"], "source": row["source"],
                "pdb_A": row["raw_A"].split("/")[-1].split(".")[0], "chain_A": row["metadata_A"]["auth_chain"],
                "pdb_B": row["raw_B"].split("/")[-1].split(".")[0], "chain_B": row["metadata_B"]["auth_chain"],
                "sequence_length": row["sequence_length"], "common_ca_count": row["common_ca_count"], "questions": row["question_count"],
                "review_status": previous.get(row["pair_id"], {}).get("review_status", "pending"),
                "review_notes": previous.get(row["pair_id"], {}).get("review_notes", "")})
    print("Wrote", base / "pilot_report.md")


if __name__ == "__main__":
    main()
