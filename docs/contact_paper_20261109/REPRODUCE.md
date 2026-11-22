# 从原始坐标和模型回答重算论文结果

内部复算包 `deliverables/contact_paper_20261109.zip` 包含 9B 主留出原题及原文、27B 同题问答和工具调用轨迹、Prot2Chat 留出原文、辅助结构 mmCIF、原始配体标注、冻结 ESM3 的实际解码坐标及代码。压缩包内的 `MANIFEST.sha256.json` 给出每个文件的 SHA-256。项目目录中的 `deliverables/contact_paper_20261109.manifest.json` 记录整包指纹与独立解压复算输出。公开来源和模型输出的分发范围见数据卡。本轮没有公开上传或投稿。[数据卡](DATA_CARD.md) · [来源与许可](../publication_candidate/source_rights.md)

## 一次核验

使用 Python 3.12。本项目已有对应环境，在项目根目录执行下列命令即可依次验证文件哈希，并在新的临时目录中解压、重算。结果记录到指定的本地 JSON。所用环境已装好数值和分词依赖，复算可离线执行。

```powershell
.\.encoder_venv\Scripts\python.exe -B -m evaluation.contact_paper_package verify
.\.encoder_venv\Scripts\python.exe -B -m evaluation.contact_paper_package isolated --report deliverables/contact_paper_20261109.manifest.json
```

独立使用压缩包时，把它解压到空目录并在该目录打开终端。安装依赖后，第二条命令只使用随包文件。复算中新生成的数据写入临时目录。

```powershell
python -m pip install -r docs/contact_paper_20261109/requirements-replay.txt
python -B -m evaluation.replay_contact_paper --report replay-report.json
```

| 项目 | 验算对象 | 应得到 |
|---|---|---|
| 9B 正式留出 | 从每个可见输入的两组 Cα 坐标重算距离，重解析全部 4,012 条回答，并按冻结分组重评分 | 两态分类 659/2,006、证据 13/2,006、变化题 6/672，组宏 33.89% |
| 27B 留出工具 | 核对两份远端文件的独立指纹，重建每轮消息和 token ID，以原坐标重算工具返回并重评分 | GPU 直接、固定、自主分类 23、64、58/64，证据 3、64、46/64。CPU 共同前缀分类 8、28、25/28 |
| Prot2Chat 原生留出 | 对照冻结请求和原始输出，核验输入标识、解析状态、两态配对、序列生成长度 | 1,168 份原文均无可评分 JSON，三种含结构条件各 0/146，序列合规拒答 0/292 |
| 配体通路 | 从原始 CIF 定位配体、拟合两态、重算单链和装配的全网格连通性 | 8 对、96 组单链设定；装配 1 的双态覆盖 5 对，按目标链枚举装配后覆盖 8 对 |
| 跨链重排 | 按装配算符重建原子坐标，复算稀疏及稠密接触图、双侧埋藏面积、面积数值校准 | 两个二聚体的 19 道冻结标签全部一致 |
| 独立开发界面 | 从接触开发池 57 对复核原有分组与二聚体装配，重新计算所有入选结构的跨链接触及边界 | 两个新增分组共 5 个变化，应用两侧 0.5 Å 的严格余量后为 0 个 |
| ESM3 辅助读出 | 从 CIF 逐原子核验实际模型输入与缺失掩码，用已保存的解码骨架、独立刚体配准重测 83 道题 | 门控等距离 54/64。界面给定原位 18/19，改用 A 态位置 13/19，交换亚基匹配也为 13/19 |

复算程序只重建产生评价结果所需的距离、判定和问答轨迹。ESM3 的 20 次模型编码、20 次模型解码和 27B 的实际生成均有原始运行记录。重复这些模型前向需要已校验的模型权重。[离线复算入口](../../evaluation/replay_contact_paper.py) · [ESM3 输出、权重指纹和执行记录](../../review/contact_paper_20261109/representation/summary.json)

## 单独重放 27B 对照

以下为集群终端独立读取的两份 SHA-256。评分器会重算文件哈希、核对检查点及适配器身份、复算工具返回、重分词，并要求每个完成的配对题 A、B 齐全。GPU 的直接轨取自原冻结运行。CPU 前缀按共同已完成的连续批次选择。

```powershell
python -B -m evaluation.score_contact_tools_20261109 gpu --archive review/contact_paper_20261109/received/heldout_tools_20261109_results.zip --sha256 bcf19622da2752eee31f75e67c59b7a24bc3b96c71c169d1c332c4e64e5595ff --output replay-tools
python -B -m evaluation.score_contact_tools_20261109 cpu_prefix --archive review/contact_paper_20261109/received/heldout_cpu_20261109_results.zip --sha256 30f62540d45b354b9d3c5b70cdf96acffb67f490b978f636fda6cae2ede6a30c --output replay-tools
```

保存的出错题中包含模型原话、实际工具次数、原子标识、两组三维坐标与来自这些坐标的判定。AI 对所有单态做十进制复算，并在 18 道证据失败题逐一保留两个状态。[AI 复核程序](../../evaluation/contact_tool_review.py) · [GPU 原始评分与分组区间](../../review/contact_paper_20261109/gpu/summary.json)

## 重复辅助推理及绘图

在项目原有的 ESM3 环境中，下面第一条命令会重新核对冻结权重 SHA-256 并执行模型前向。权重位置和许可取自原项目的资源清单。绘图另使用已安装 matplotlib 的项目环境。重建后的结构误差应从距离与分类核验，跨系统的压缩文件字节可能不同。

```powershell
.\.encoder_venv\Scripts\python.exe -B -m evaluation.auxiliary_reconstruction_20261109 --output replay-esm3
.\.venv\Scripts\python.exe -B -m evaluation.contact_paper_figure --output replay-figures
```

如需从完整项目重新生成内部包，可执行 `python -B -m evaluation.contact_paper_package build`。该命令只收集列明的本地输入、响应、源码、图表、来源说明和许可文件。[打包代码](../../evaluation/contact_paper_package.py) · [原始研究方案](../../同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md)
