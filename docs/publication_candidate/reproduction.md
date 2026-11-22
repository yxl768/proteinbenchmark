# 内部复现候选包使用说明

项目保留原始坐标与必要输入，供本地审查复算；公开发行范围以许可说明为准。请先阅读 [DATA_CARD.md](DATA_CARD.md) 和 [source_rights.md](source_rights.md)。无需模型权重、GPU、API 密钥或远程服务器。

以项目根目录为工作目录，使用 Python 3.12 和 `requirements.lock.txt` 对应的依赖；现有 `.venv` 可直接使用。新建环境时执行前两条命令。依赖安装可需要网络；下列标签复算本身离线。输出目录必须是新的项目内目录，冻结产物拒绝覆盖。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m conformation_grounding.publication_contact --output review/recheck/contact
.\.venv\Scripts\python.exe -m conformation_grounding.week2_contact_gate --out review/recheck/contact_gate
.\.venv\Scripts\python.exe -m conformation_grounding.week2_interface prepare --out review/recheck/interface
.\.venv\Scripts\python.exe -m conformation_grounding.week2_interface run --out review/recheck/interface
.\.venv\Scripts\python.exe -m conformation_grounding.week2_pocket --out review/recheck/pocket
.\.venv\Scripts\python.exe -m conformation_grounding.publication_admission --out review/recheck/admission
```

`publication_splits` 的原 CLI 固定冻结输出，不能直接在冻结目录再次执行。下列离线调用将输出重定向到新目录，并从包内缓存重建域图；同时重新运行附带的 Windows MMseqs 工具，复算新增 HIV 序列比对。原 246 条序列的全量比对结果、阈值、日志与版本已随包冻结；本轮未再运行原始全量 all-vs-all 搜索。

```powershell
@'
from pathlib import Path
import shutil, sys
import conformation_grounding.publication_splits as audit
old = audit.OUT
audit.OUT = audit.ROOT / 'review/recheck/splits'
audit.OUT.mkdir(parents=True, exist_ok=False)
shutil.copy2(old/'supplement_instance_annotations.jsonl', audit.OUT/'supplement_instance_annotations.jsonl')
audit.align_supplement()
sys.argv = ['publication_splits']
audit.main()
'@ | .\.venv\Scripts\python.exe -
```

MMseqs 二进制为 Windows 版本；其他平台请安装同一提交 `8cc5ce367b5638c4306c2d7cfc652dd099a4643f` 并明确记录路径适配。数据库注释缓存是冻结输入，不依赖当前网站最新内容。若刷新缓存，必须新建数据版本重新审计，不能混入本版。

历史独立复算记录保存在 `review/publication_candidate_20261025/isolated_reproduction.json` 和 `reproduction_comparison.json`。日常复算直接使用项目内输入，输出至新的目录，并将标签、排除原因、原子证据、划分及准入结果与冻结文件比较；无需保留旧交付包的解压副本。

口袋程序分别复算代理量的几何掩码、标量检查、参数/方法冲突及整体刚体变换，真实口袋标签保持隔离。不同口袋算法无需具有同一绝对体积；冲突不通过多数投票消除。

数据使用先查 `admission` 清单，再取 evaluator-only 真值；不要直接把历史 `qualified` 或旧 `test_candidate` 当作正式测试授权。`splits/question_dependencies.jsonl` 只是依赖图，不是可评分样本清单。复算不会开启正式测试，也不会添加人类签名。
