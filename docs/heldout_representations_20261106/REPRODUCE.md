# 正式留出表示实验复现

在 `E:\proteinbenchmark` 项目根目录执行。真实编码使用已有 `.encoder_venv`（Python 3.12.14、NumPy 1.26.4、CPU PyTorch 2.6.0、transformers 4.39.2、esm 3.1.6）及本地冻结权重、原始结构。DPLM2 分词器需要独立进程中的 fair-esm 命名空间，因此 ESM3 与 DPLM2 分开启动。既有结果保持只读；下面使用新的复现目录。

## 从开发特征训练并重跑编码

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$heldoutReplay='experiments/heldout_representations_replay'
.\.encoder_venv\Scripts\python.exe -B -m evaluation.heldout_representations_20261106 prepare --output $heldoutReplay
.\.encoder_venv\Scripts\python.exe -B -m evaluation.heldout_representations_20261106 train --input $heldoutReplay
.\.encoder_venv\Scripts\python.exe -B -m evaluation.heldout_representations_20261106 extract --input $heldoutReplay --kind esm3
.\.encoder_venv\Scripts\python.exe -B -m evaluation.heldout_representations_20261106 extract --input $heldoutReplay --kind dplm2
.\.encoder_venv\Scripts\python.exe -B -m evaluation.score_heldout_representations_20261106 --input $heldoutReplay --output "$heldoutReplay/scored" --kind all
.\.encoder_venv\Scripts\python.exe -B -m evaluation.audit_heldout_representations_20261106 --input $heldoutReplay --scored "$heldoutReplay/scored" --output "$heldoutReplay/audit"
```

`prepare` 核验冻结主协议、开发缓存和原始结构哈希，写入不含留出标签的输入。`train` 只用开发集训练 28 个头；检测到提取阶段已开始便拒绝重新拟合。`extract` 校验训练头、输入和源码哈希，逐对原子化保存特征与摘要。中断后可执行同一条提取命令续跑，已有分片必须通过 SHA-256；已经完成的提取仅做完整性检查。

所有 223 对都安排处理，最长序列 1,158；不截断、不补造原子。查询端点必须在 A/B 两态均有满足固定要求的 N/CA/C 主链。低占有率、歧义或缺失原子被掩码，不支持题和技术失败保留在总分分母内。评分阶段才读取留出真值。

## 只复算保存的特征与预测

不必再次执行编码器。使用另一个评分输出目录即可复算全部 28 个头、分组统计和 5,000 次 bootstrap。

```powershell
.\.encoder_venv\Scripts\python.exe -B -m evaluation.score_heldout_representations_20261106 --input experiments/heldout_representations_20261106 --output experiments/heldout_representations_20261106/scored_replay --kind all
.\.encoder_venv\Scripts\python.exe -B -m evaluation.audit_heldout_representations_20261106 --input experiments/heldout_representations_20261106 --scored experiments/heldout_representations_20261106/scored_replay --output review/heldout_completion_replay
```

评分只需 NumPy 及项目模块。独立核验还会读取原始 mmCIF 以解释不支持题，因此需要 Biopython；不加载模型权重。`audit` 独立计算保存头的矩阵前向、逐题两态正确性，再与原冻结评分器核对，不重新训练模型。

追加的单次 SE(3) 诊断使用原运行的锁定输入与探针。复现时可以将该模块的输出指向新目录，保留原始源码字节与原结果：

```powershell
@'
from pathlib import Path
import evaluation.heldout_esm3_se3_20261106 as run
run.OUT = Path('experiments/heldout_representations_20261106/se3_replay')
run.main()
'@ | .\.encoder_venv\Scripts\python.exe -B -
```

变换矩阵在前向之前写入协议，只比较原始与变换后的几何、token 和冻结头预测；不会重新训练或修改主结果。

原运行的报告由下列命令生成，输入路径固定为日期版本。只有两个编码器、全套评分、独立核验和回归测试全部完成后才会生成完成记录。

```powershell
.\.venv\Scripts\python.exe -B -m evaluation.report_heldout_representations_20261106
```

## 文件与适用范围

- `protocol.json`、`inputs.lock.json`：协议、源码摘要和输入锁。
- `heads/`：28 个冻结探针、训练完成时间、开发标准化参数和权重摘要。
- `encoding_esm3/`、`encoding_dplm2/`：逐对特征、原生支持掩码、端点 token、计算时间、前向核对与失败记录。
- `scored/metrics.csv`、`scored/group_scores.jsonl`：组宏平均表和逐组结果。
- `scored/summary.json`：完整主分母、共同支持子集、长度敏感性、逐种子、配对差值、覆盖率和限制。
- `review/heldout_completion_20261106/audit/`：独立预测核对、逐题支持证据、token 碰撞和预测层状态替换对照。
- `review/heldout_completion_20261106/missing_QA_runs.json`：既有执行包中仍未回收的语言模型请求，未运行成绩保持 `null`。

原始结构、权重和留出标签没有上传。`training_samples_private.jsonl` 与 `scored/evaluation_rows_private.jsonl` 含答案，仅供训练或评分各自规定的阶段；不把分析目录整体发送给待评语言模型。该实验是后续建立的冻结表示探针协议，输入与已有 9B 局部坐标问答不同，不能用来替代 27B 或 Prot2Chat 语言问答成绩。
