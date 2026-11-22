# 第2周复算说明

本轮产物是现有工作区上的独立标签验证补充包。原始 CIF、第一周映射/质量审查、候选清单和冻结划分仍位于原项目；补充 ZIP 包不包含全部历史数据。每个组件保存所用来源的 SHA-256，原始数据不一致时停止复算。

在 `E:\proteinbenchmark` 的 PowerShell 中执行。使用项目现有 `.venv`，本轮不安装新依赖、不访问模型 API。包版本记录在 [protocol.json](../../review/week2_20261025/protocol.json)。以下使用新的输出目录；若已经存在，请换一个新目录名，不覆盖已验收结果。

```powershell
.\.venv\Scripts\python.exe -m conformation_grounding.week2_contact_gate --out review/week2_reproduction/contact_gate
.\.venv\Scripts\python.exe -m conformation_grounding.week2_interface prepare --out review/week2_reproduction/interface
.\.venv\Scripts\python.exe -m conformation_grounding.week2_interface run --out review/week2_reproduction/interface
.\.venv\Scripts\python.exe -m conformation_grounding.week2_pocket --out review/week2_reproduction/pocket
.\.venv\Scripts\python.exe -m conformation_grounding.week2_closeout test --out review/week2_reproduction/validation
```

接触/门控会重新读取原始 CIF，并分别生成数值、类别和输入对照证据。界面先冻结参数再运行装配与原子复算。口袋需要运行三档网格与 Monte Carlo，耗时更长；每个候选完成后会输出进度。不同运行的时间戳和输出哈希会变化，数值、标签、隔离理由及计数应一致。

## 输出入口

| 内容 | 文件 |
|---|---|
| 跨轨道标签目录和用途限制 | [label_catalog.json](../../review/week2_20261025/label_catalog.json) |
| 接触与门控数值、独立复算和原子映射 | [labels_and_independent_evidence.jsonl](../../review/week2_20261025/contact_gate/labels_and_independent_evidence.jsonl) |
| 推荐接触题与逐对限制 | [recommended_contact_index.json](../../review/week2_20261025/contact_gate/recommended_contact_index.json) |
| 严格门控候选与旧题路由 | [gate_admission_registry.jsonl](../../review/week2_20261025/contact_gate/gate_admission_registry.jsonl) |
| 界面全部位置对与筛选 | [界面报告](../../review/week2_20261025/interface/report.md) |
| 口袋各候选的隔离理由 | [candidate_decisions.jsonl](../../review/week2_20261025/pocket/candidate_decisions.jsonl) |
| 口袋逐参数数值与数值不确定性 | [measurements.jsonl](../../review/week2_20261025/pocket/measurements.jsonl) |
| 全套单元测试 | [tests.json](../../review/week2_20261025/tests.json)、[tests.log](../../review/week2_20261025/tests.log) |

## 新确定性参考程序

接触与门控可调用 `conformation_grounding.week2_contact_gate.solve_v2(payload)`。输入明确写出 `task`（`contact` 或 `gate`）、`unit="angstrom"`、`groups`，以及 `coordinates_A` 和 `coordinates_B`。事实输入另用 `distance_fact_A_angstrom`、`distance_fact_B_angstrom`。该函数不读取答案文件；缺失原子、非法数值、无单位或接触缓冲区返回拒答。

```python
from conformation_grounding.week2_contact_gate import solve_v2

result = solve_v2({
    "task": "contact", "unit": "angstrom", "groups": [["i"], ["j"]],
    "coordinates_A": {"i": [0, 0, 0], "j": [6, 0, 0]},
    "coordinates_B": {"i": [0, 0, 0], "j": [10, 0, 0]}
})
assert not result["abstain"] and result["label"] == "lost"
```

旧 `gating.solve_prompt` 保留为历史实验实现。新的参考调用使用上述 `solve_v2`，避免旧函数对非有限距离事实与 `NaN` 方向判定的缺陷。既有真实样本的几何真值没有因此改变。

模型输入不得包含这些评测器侧真值文件。新界面标签仍需后续家族/结构域准入才能参加模型评估；本阶段的几何验收不改变正式测试权限。
