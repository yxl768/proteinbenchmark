# 目录使用与迁移

项目根目录为 `E:\proteinbenchmark`。`conformation_grounding/` 为 Python 实现包。分类入口及其实体位置由 [layout.json](layout.json) 定义。

`baselines/cluster`、`baselines/model_inputs`、`baselines/resources`、`configs/experiments`、`results` 下的入口及部分数据版本入口使用 Windows 目录联接。它们访问原文件，不额外复制数据。实体目录设为隐藏，仍由冻结路径和代码使用。

原始 CIF 中字节相同的副本通过 NTFS 硬链接共享存储，保留所有原路径。它们作为冻结输入读取；修改时创建新版本或以新文件替换路径，避免原地写入共享文件。目录属性按路径累加的大小不代表实际物理占用。

迁移后，在新项目根目录核对并修复联接：

```powershell
powershell -NoProfile -File docs/organization/repair_links.ps1
.\.venv\Scripts\python.exe docs/organization/verify_layout.py
```

修复脚本会拒绝覆盖目标不同的现有入口；先核实并移除旧联接本身，再重建。Linux/macOS 可按 `layout.json` 建立对应符号链接或直接使用实体路径。统计和备份避免重复跟随联接。

冻结论文协议与结果的哈希由各自的实验锁和验收锁管理；目录验证只检查目录入口和运行入口，不依赖清理历史记录。
