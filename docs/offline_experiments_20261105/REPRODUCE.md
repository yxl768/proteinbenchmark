# 复现本地实验

工作目录 `E:/proteinbenchmark`。本次真实运行环境为 Python 3.12.14、NumPy 1.26.4、CPU PyTorch 2.6.0、esm 3.1.6。

## 从现有项目完整重跑

先选择不存在的新目录；冻结的旧结果不会被覆盖。没有上传、下载或付费 API 调用。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
.\.encoder_venv\Scripts\python.exe -B -m evaluation.offline_representation prepare --output experiments/offline_replay_new
.\.encoder_venv\Scripts\python.exe -B -m evaluation.offline_representation encode --input experiments/offline_replay_new
.\.encoder_venv\Scripts\python.exe -B -m evaluation.offline_representation probes --input experiments/offline_replay_new --output experiments/offline_replay_new/probes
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
.\.venv\Scripts\python.exe -B -m conformation_grounding.verify_core_freeze
.\.venv\Scripts\python.exe -B -m evaluation.week3_paired_controls
.\.venv\Scripts\python.exe -B -m evaluation.contact_change_diagnostic
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```

未改动原冻结数据、问题、阈值或主评测配置；报告中的新增推断仅限开发集诊断。条件 bootstrap 不包含重新训练的不确定性。
