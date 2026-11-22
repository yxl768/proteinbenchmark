# 算力中心运行

账号主目录为 `/public/home/hpc8205250602`。Qwen3.5-9B 正式留出作业 `20458916` 的结果已回收。2026-11-07 已完成 Qwen3.5-27B 与 Prot2Chat 全部 1,868 条冻结问答的补跑、回收和本地评分。[执行与验收状态](../review/missing_runs_20261107/status.json) · [项目进度](../README.md)

本轮 27B 权重全部 23 个文件已通过 SHA-256 校验；原 CPU 预检 `20503018` 遇到 torch 2.6.0 的无加速器导入问题，限定在 CPU 进程内的兼容预检 `20503166` 已正常完成（456 条请求，最长 1,240 token）。GPU 试跑 `20503225` 完成 26 条请求。Prot2Chat 修复作业 `20503174` 正常完成：复用 3,326 个已有分片和八个替换片，完整归档 17,479,547,089 字节及 SHA-256 均匹配原包；CPU 环境预检 `20503226` 与 GPU 开发试跑 `20503258` 均已完成。后者完成 20 条请求及 10 个真实结构编码器审计，20 条均发生 JSON 格式失败。46 条原始响应已回收并通过本地冻结导入器校验。[接口复核决定](../review/missing_runs_20261107/native_interface_review.json)保留实测失败，允许按原协议补跑冻结留出请求，不改写回答或调整提示。

27B 开发三项共回收 552 条回答。留出作业 `20503582` 于 11 月 7 日 08:11 完成 128 条。Prot2Chat 首个留出作业 `20503434` 于 09:41 完成前 759 条，守候程序提交 `20504083` 续跑剩余 409 条，于 10:33 完成。三个留出作业均正常退出，共用 34,346 GPU 秒。项目累计实耗为 **95,121 GPU 秒（26.42 GPU 小时）**，付费 API 调用为 0。[守候启动记录](../review/missing_runs_20261107/watch_activation.json) · [作业与计量凭据](../review/missing_runs_20261107/received/heldout_results_20261107/completion_audit.json)

留出归档为 270,906 字节，外层与两个内层 ZIP 的 SHA-256 均已和集群终端独立读数核对。27B 在 32 对/64 题坐标诊断上的组宏平均 PairAcc 为 35.94%。Prot2Chat 在 16 对/146 题原生子集及对照共生成 1,168 条回答，全部为 JSON 格式失败。三个结构条件的 PairAcc 均为 0%，纯序列条件的合规拒答率为 0%。[留出汇总与各项原始记录数](../review/missing_runs_20261107/heldout_summary.json) · [回收归档](../review/missing_runs_20261107/received/heldout_results_20261107.zip)

在本地项目根目录运行以下命令，可从已回收的归档向新的 `review` 目录重算两项留出成绩。

```powershell
$summary = Get-Content -Raw 'review/missing_runs_20261107/heldout_summary.json' | ConvertFrom-Json
foreach ($track in 'strong','native') {
    $bundle = "review/missing_runs_20261107/received/heldout_results_20261107/$track"
    $digest = $summary.heldout_archive.inner_remote_sha256.$track
    py -3.13 -m conformation_grounding.extension_import_20261027 --packet "deliverables/${track}_evaluation_20261027" --archive "$bundle/results.zip" --manifest "$bundle/results.manifest.json" --observed-sha256 $digest --output "review/recomputed_${track}_heldout_20261107"
    if ($LASTEXITCODE -ne 0) { throw "Import failed for $track" }
}
```

## 运行器与监控脚本

仓库跟踪基础运行器和[各独立版本的源码差异与 SHA-256](frozen_runner_variants.json)。新克隆补齐本地实验数据后，在项目根目录执行下列命令，可按原文件名逐字节恢复运行器，再运行历史打包及评分入口。

```
python -m cluster.frozen_cpu_runners --output cluster
```

命令恢复补充问答、ATCase、入口距离（含 512 token 批次）、第八周 CPU、组合问答、口袋分块两版、Fab 重试两版及原生扩展的运行器。不同批次的分片、预算、预填充校验和输入控制由各自的版本定义保留。命令也恢复 EvolLlama 的原版运行器和第二阶段准备脚本、Week 3 初版恢复脚本及固定 ROI 历史命令副本。口袋 v2 的部署与监控入口、原生稳定题的替代作业入口也由该命令恢复。省略 `--output` 时只验证生成内容。

Fab 两次重试使用同一个打包入口。运行 `python -m evaluation.build_fab_retry_20261115 --attempt 1` 或将参数改为 `--attempt 2`。各自的运行器、修订记录和交付文件沿用原名称。

阶段回执和结果归档使用 [slurm_result_snapshot.py](slurm_result_snapshot.py)。在项目根目录运行 `python -m cluster.slurm_result_snapshot <批次>`。若在超算单独复制脚本，则运行 `python slurm_result_snapshot.py <批次>`。各批次沿用原归档名称。

| 批次 | 归档 |
|---|---|
| `guide-original` | `guide_completion_snapshot.zip` |
| `guide-512` | `guide_completion_512_snapshot.zip` |
| `native-completion` | `native_completion_snapshot.zip` |
| `native-supplement` | `native_supplement_snapshot.zip` |

若要核对历史交付清单的脚本 SHA-256，可从[首次导入提交](https://github.com/yxl768/proteinbenchmark/tree/fe8e844e2a0c66441e44d786609fd9cb3f5f1676/cluster)取回当时的独立脚本。以下命令恢复 512 token 批次的监控脚本。

```
git -c core.autocrlf=false restore --source=fe8e844 --worktree -- cluster/guide_completion_monitor_512_20261116.py
```

`monitor_experiments_20261115_v5.py` 汇总 11 月 15 日的各阶段。复制口袋分块监控入口时，同目录放置 [pocket_retry_snapshot.py](pocket_retry_snapshot.py)。

## 本轮 27B

[原启动包](../deliverables/week3_27b.pyz)提交的 CPU 准备作业 `20483826` 在 12 秒后以 `FAILED 1:0` 退出；获取 Hugging Face 上的第一个 `LICENSE` 文件时三次出现域名解析错误。改用魔搭的 CPU 作业 `20484498` 也在 6 秒后以 `FAILED 1:0` 退出；用户回传的错误记录为 `urllib.error.URLError`，含 `service not known`。这两次都没有提交 GPU 推理，不要在网络和权重条件都未改变时再次提交。账号缓存及已查公共目录（深度最多四层）未返回候选名称；这不能排除中心在其他位置保存了相同权重。

若中心确认准备节点可以访问魔搭，可复用已上传的[魔搭启动包](../deliverables/week3_27b_ms.pyz)（136,686 字节，不含权重），在黑色终端执行：

```bash
~/proteinvlm_smoke/.venv/bin/python ~/week3_27b_ms.pyz retry-stage
```

这个包在原来失败的 CPU 作业之后创建一次新的准备作业。它从 [Qwen 官方魔搭仓库](https://www.modelscope.cn/models/Qwen/Qwen3.5-27B)的固定版本取文件，复用通过校验的现有文件，大权重支持按字节续传。本机已核对 23 个条目的字节数和 SHA-256，并从 11 个大分片各取末尾 64 字节与本地文件比对。[源核验](../review/week3_full_20261029/modelscope_source_20261104.json) 只证明本机访问成功。远端仍需要能访问仓库及其文件服务，并有约 55.59 GB 可用权重空间及程序预留空间。已配置的题目、模型、双卡试跑和预算不变；如果节点不能取文件，CPU 作业会报告错误，此次准备不会提交 GPU。不要反复执行提交命令；请保留新的作业号。

另一条无需从个人电脑上传的路径是请中心提供相同检查点的共享副本，并在 `~/qwen35_27b_20261027/` 就位；启动包可直接校验并复用这 23 个文件，全部就位时没有下载请求。模型是 `Qwen/Qwen3.5-27B`，Hugging Face 修订 `fc05daec18b0a78c049392ed2e771dde82bdf654`。可向[中心的官方咨询渠道](https://nic.csu.edu.cn/info/1012/1425.htm)询问共享路径。学校公开 API 的 `Qwen` 是[另一模型](https://nic.csu.edu.cn/info/1045/2379.htm)。以下命令只查询状态和最新失败的日志。

```bash
~/proteinvlm_smoke/.venv/bin/python ~/week3_27b.pyz status
tail -n 5 ~/pb_27b_fetch.20484498.{out,err} | cut -c1-250
```

GPU 作业完成后检查状态、已处理条数及错误。11 月 7 日的 30 小时授权通过外部控制脚本执行：[开发续跑](continue_strong_20261107.py)、[留出续跑](continue_heldout_20261107.py)。旧 `week3_27b.pyz resume` 仍保留原 50,328 秒上限，不应用来执行新增额度。新入口要求显式指定前一个成功作业，阻止同轨重叠与重复提交，并按完整排队预留核算累计预算。全部完成后，从相应 packet 目录回收 `results.zip` 和 `results.manifest.json`，在终端独立读取归档 SHA-256，再运行本地冻结导入器。推理包、请求 ID 和评分规则保持不变。

## 原生轨部署与补包

- [原生轨开发包](../deliverables/week3_native_20261029.zip)：10 个真实结构输入核验及20条开发请求。
- [强模型开发包](../deliverables/week3_strong_20261029.zip)：456条基础请求、48条固定工具请求、48条agent请求。
- [部署脚本](../deliverables/deploy_week3_20261030.py)：默认仅提交 CPU 准备与校验。
- [分片核对脚本](recover_scow_upload_20261102.py)检查上传目录的分片数量和长度。[本次补包](../deliverables/prot2chat_patch.zip)提供缺少或截短的八片，并在 CPU 作业中验证、合并整包。[补包构建与合并代码](repair_scow_parts_20261103.py)

2026-11-03 的终端清单显示，应有 3,334 片，实有 3,328 片。第 3329–3334 片缺失，第 1280、3104 片长度异常。已根据本地冻结原包构建补包，大小为 41,971,818 字节，SHA-256 为 `55bdae0027ce7581fce610d0cc9a46507084472fb2ea3b2002a59087ad775744`。在本地复现相同的缺失编号和异常总字节数后，补包与其余 3,326 片还原出了完整的 17,479,547,089 字节文件，重新读取还原文件得到原包 SHA-256 `c06bb71fa3a22f525c8dc643feaf105a7d914d7416c738afd9538d8e7ba224b0`。

在[算力中心主目录](http://i.hpc.csu.edu.cn/files/csuhpc/public/home/hpc8205250602)选择「上传文件」，在 Windows 文件选择器里选择 `E:\proteinbenchmark\deliverables\prot2chat_patch.zip`。等主目录中显示这个文件，再在黑色终端执行以下一行。

```bash
~/proteinvlm_smoke/.venv/bin/python ~/prot2chat_patch.zip submit
```

保存返回的 CPU 作业号。作业会逐片读取、校验 SHA-256，只在完整归档匹配原包时生成 `~/prot2chat_assets_20261027.zip`。原上传分片保留。核对 `~/scow_upload_recovery_20261102.complete.json` 中的作业号及最终 SHA-256 后，上传部署脚本并准备原生轨。

```bash
~/proteinvlm_smoke/.venv/bin/python ~/deploy_week3_20261030.py native
```

强模型本地权重位于 `resources/qwen35_27b_20261027`。算力中心主目录下的同名目录齐备后，运行 `~/proteinvlm_smoke/.venv/bin/python ~/deploy_week3_20261030.py strong` 提交 CPU 校验。

每条轨道的准备作业都会给出作业号。待其日志出现 `WEEK3_CPU_STAGE_COMPLETE native` 或 `WEEK3_CPU_STAGE_COMPLETE strong`，确认下方预算后，再给对应准备命令加上 `--profile`。这一步提交双卡、15 分钟上限的首个 GPU 作业。以归档中的逐项响应和完成标记判断是否跑完。若只跑出部分结果，先核对已完成的请求、当前队列和实际消耗，再决定续跑时长。

## 资源和结果

用户于 2026-11-07 明确将累计授权从 50,328 GPU 秒提高到 **108,000 GPU 秒（30 GPU 小时）**。完成两项试跑后实际累计消耗为 40,969 秒；两项 200 分钟双卡续跑全部预留后合计 88,969 秒。新提交前仍须刷新 `sacct` 和已有排队任务，累计多卡占用按卡数乘墙钟时间计算。冻结包中的旧预算字段保留作历史记录，新增授权与实时核算由外部控制脚本留档。付费 API 预算为 0。

使用已有检查点时保持只读。核对文件哈希、实际精度、上下文长度、请求数及缓存身份；超长输入记录为技术失败，不静默截断。回收完整响应、运行配置、完成标记、工具轨迹与资源记录后再评分。

通用 Slurm 模板为 `submit_slurm.sh`；分区、账户、GPU类型、Python和模型路径必须按实际环境设置。已完成作业不重复提交。模型请求只含规定输入，私有评测答案留在评测器侧。
