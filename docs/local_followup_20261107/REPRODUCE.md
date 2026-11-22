# 本地复现

## 从小包复算数表

将[内部复算包](../../deliverables/local_followup_20261107.zip)解压到空目录，使用 Python 3.12 和 NumPy 1.26.4 运行以下命令。模型权重和网络均无需加载。程序先验 SHA-256，再从两模型原文、两态原始及解码端点坐标、原生输出、结构 token 和探针判定重新计算各表。原始留出答案及 6 个争议案例随包保存，仅供评测者使用。[干净目录复算凭据](../../experiments/local_followup_20261107/verification.json)

原包共 575,355 字节（561.9 KiB），SHA-256 为 `5dfd27695c6e486a59992bc08f58562e5999150a893c8082703c9253d7ddd73a`。

```powershell
python -I -B replay.py
```

小包中的标识来自冻结问题和模型运行记录。坐标问答按每题两个独立单态请求配对。组宏平均依次对题、构象对和完整冻结池中的统计组等权，在 5,000 次配对分组 bootstrap 中固定随机种子 20261106。所有区间都以已得到的预测和已锁定的组为条件。本轮查阅过该留出集的既有结果。

小包重算 Prot2Chat 特征比较时，读取每个状态保存的参考张量平方和、差张量平方和和元素数，再独立求相对范数及中位数。要重新获得整条特征张量，需要执行下方的原生编码器命令。DPLM2 的小包读取原始与变换后的端点 token 和逐头预测。制包时已从保存的 64 维特征和各头权重再次计算这些预测，并与原留出评分文件逐项比对。

## 从项目内冻结输入复跑

在项目根目录执行。`.encoder_venv` 含 CPU PyTorch、ESM3、DPLM2 和原生编码依赖，`.venv` 含 Gemmi 和 Biopython。ESM3 与 DPLM2 各自单独启动进程以加载对应的 `esm` 命名空间。以下命令把结果写入新的本地目录。

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$replayDir='experiments/local_followup_replay'
.\.encoder_venv\Scripts\python.exe -B -m evaluation.heldout_matched_followup --output "$replayDir/matched_qa"
.\.encoder_venv\Scripts\python.exe -B -m evaluation.current_esm3_reconstruction encode --output "$replayDir/esm3_reconstruction"
.\.encoder_venv\Scripts\python.exe -B -m evaluation.current_esm3_reconstruction score --output "$replayDir/esm3_reconstruction"
.\.encoder_venv\Scripts\python.exe -B -m evaluation.heldout_dplm2_motion --output "$replayDir/dplm2_se3"
.\.encoder_venv\Scripts\python.exe -B -m evaluation.dplm2_identity_control --output "$replayDir/dplm2_identity"
.\.encoder_venv\Scripts\python.exe -B -m evaluation.native_heldout_feature_motion --output "$replayDir/prot2chat_features"
.\.venv\Scripts\python.exe -B -m evaluation.auxiliary_geometry_controls --output "$replayDir/auxiliary_geometry"
```

结构重建分两步完成。第一步只按原始主链质量和长度判断能否重建，第二步读取评测真值。DPLM2 的旋转矩阵和平移向量取自已保存的 ESM3 留出变换协议。所有已锁定的结构相关探针都在同一组受支持的单态输入上比较变换前后的预测。Prot2Chat 的组件实验使用原包里的结构 PDB 和固定随机种子，在 CPU 上独立重算九个 ProteinMPNN 分支的特征。界面与距离题使用核验过 SHA-256 的原始 mmCIF 和装配变换。

原运行的小包可以从下列模块重新生成。该模块读取 `experiments/local_followup_20261107` 下的原结果锁，再使用独立解压目录运行包内复算程序。完整前向所需的模型权重、原始 mmCIF、原有探针和源码哈希均可沿各实验协议找到。

```powershell
.\.encoder_venv\Scripts\python.exe -B -m evaluation.package_local_followup --output "$env:TEMP/local_followup_20261107.zip"
```

原项目的 414 项回归测试全部通过。独立数值核验另用 Gemmi 重查了 280 对构象的长度条件和其中 500 个合格长度的单态主链记录，并复算 6 个问答分歧案例的原始距离。[回归记录](../../experiments/local_followup_20261107/regression.json) · [数值核验记录](../../experiments/local_followup_20261107/verification.json)
