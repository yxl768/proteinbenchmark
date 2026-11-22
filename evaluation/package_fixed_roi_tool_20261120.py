"""Package the completed fixed program experiment, including its preserved v1 history."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
STEM = 'fixed_roi_tool_verified_20261120'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    files = {}
    names = ['evaluation/__init__.py', 'evaluation/fixed_roi_tool_20261120.py',
             'evaluation/fixed_roi_tool_20261120_v2.py', 'evaluation/score_followup_20261119.py',
             'evaluation/score_native_positive_20261119.py',
             'experiments/fixed_roi_tool_20261120/protocol.json',
             'experiments/fixed_roi_tool_20261120_v2/protocol.json',
             'experiments/fixed_roi_blind_qa_20261119/requests.jsonl',
             'experiments/fixed_roi_blind_qa_20261119/targets_private.jsonl',
             'experiments/fixed_roi_blind_qa_20261119/protocol.json',
             'experiments/fixed_roi_blind_qa_20261119/scoring_plan.json',
             'experiments/fixed_roi_blind_qa_20261119/family_exposure.json',
             'review/fixed_roi_blind_20261119/summary.json',
             'review/fixed_roi_blind_20261119/measurements.jsonl']
    for version in ('fixed_roi_tool_20261120', 'fixed_roi_tool_20261120_v2'):
        names += ['review/' + version + '/' + name for name in
                  ('answers.jsonl', 'per_request.jsonl', 'scored_summary.json', 'runtime.json', 'independent_controls.json')]
    for name in names:
        files[name] = (ROOT / name).read_bytes()
    files['REPLAY.py'] = (ROOT / 'evaluation/replay_fixed_roi_capsule_20261120.py').read_bytes()
    files['requirements.txt'] = b'numpy==1.26.4\nscipy==1.14.1\n'
    files['README.md'] = '''# 连续口袋固定工具复算包（内部）

本包包含6个家族、36个冻结请求、完整目标链原子题面、内部标准答案、两个固定程序版本的原始输出及评分。它不包含新LLM结果、agent结果、权重或训练，不是公开测试集发行包。私有标准答案仅供本地复核，不应输入待评模型。

现有Python3.12、NumPy1.26.4、SciPy1.14.1环境已实跑。未声称从空白环境重新安装依赖。

```powershell
python REPLAY.py
python REPLAY.py --recompute --receipt replay_receipt.json
```

默认核对每个文件的字节数与SHA-256；`--recompute`在独立的新临时目录生成全部36个响应，再用原冻结判分逻辑评分，与归档响应逐题数值核对。临时目录保留供检查，原归档输出不覆盖。

v1在原容差内36/36，但完整坐标SE(3)精确数值一致仅1/6，记录保留。v2将相同6Å球的边界判断改为0.5Å网格整数偏移平方和≤144，消除世界坐标浮点消减，仍36/36，精确数值一致6/6。原几何标签、模型回答、样本选择和评分容差未修改。

固定程序直接读取题面，不调用LLM或agent。6对原严格开闭分类均为evidence_insufficient；不能据此声称新增严格打开阳性或LLM正确率100%。144个原敏感性条件另附，完整来源筛查、原始mmCIF与家族准入资料仍在主工作区中。
'''.encode('utf-8')
    manifest = {name: dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest()) for name, data in files.items()}
    files['manifest.json'] = (json.dumps(dict(files=manifest), indent=2) + '\n').encode()
    destination = ROOT / 'deliverables' / (STEM + '.zip')
    assert not destination.exists(), 'Do not overwrite a delivered capsule'
    with ZipFile(destination, 'w', ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(name, data)
    with ZipFile(destination) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(files)
        for name, record in manifest.items():
            data = archive.read(name)
            assert len(data) == record['bytes'] and hashlib.sha256(data).hexdigest() == record['sha256']
    receipt = dict(archive=destination.relative_to(ROOT).as_posix(), bytes=destination.stat().st_size,
                   sha256=sha(destination), files=len(files), internal_private_targets_included=True,
                   language_model_outputs_included=0, complete=True)
    (ROOT / 'review/followup_20261120/tool_capsule_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
