"""Freeze the missing sequence-only distance controls without running inference."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import zipfile

BASE = Path(__file__).resolve().parents[1]
NAME = "sequence_distance_20261210"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def build(base):
    out = base / "baselines" / NAME
    out.mkdir(parents=True, exist_ok=True)
    if any((out / "workers").glob("*/results/*")) or any((out / "workers").glob("*/submissions/*")):
        raise RuntimeError("Cannot rebuild a packet with execution records")
    audit_path = base / "results/screening_input_audit.json"
    source_path = base / "labels_private/evidence/distance_family_expansion_20261129/questions_private.json"
    prompts_path = base / "questions/distance.jsonl"
    audit = read(audit_path)["current_joint_graph"]
    selected = {r["question_id"]: r for r in audit["records"] if r["original_primary"] and r["E6_clear"]}
    assert len(selected) == 54 and len({r["group"] for r in selected.values()}) == 40
    source = {r["question_id"]: r for r in read(source_path)}
    parents = [json.loads(l) for l in prompts_path.read_text(encoding="utf-8").splitlines()]
    parents = [r for r in parents if r["condition"] == "paired" and r["question_id"] in selected]
    assert len(parents) == 54
    rows, selection = [], []
    for parent in parents:
        qid = parent["question_id"]
        assert sha(parent["prompt"].encode()) == parent["prompt_sha256"]
        q = source[qid]
        seq = q["sequence"]
        assert sha(seq.encode()) == selected[qid]["sequence_sha256"]
        assert set(seq) <= set("ACDEFGHIKLMNPQRSTVWYXBZUO")
        assert all(1 <= i <= len(seq) for patch in q["positions"] for i in patch)
        prefix, raw_data = parent["prompt"].split("Data: ", 1)
        data = json.loads(raw_data)
        assert set(data) == {"A", "B"}
        expected_patches = [[str(i) + ":CA" for i in patch] for patch in q["positions"]]
        for state in ("A", "B"):
            assert set(data[state]) == {"coordinates", "query_patches"}
            assert data[state]["query_patches"] == expected_patches
        # The source C request contains no sequence. S replaces coordinates with
        # the hash-verified sequence; the instruction and query lists are exact.
        payload = {state: dict(sequence=seq, query_patches=data[state]["query_patches"]) for state in ("A", "B")}
        prompt = prefix + "Data: " + json.dumps(payload, separators=(",", ":"))
        ph = sha(prompt.encode())
        rid = sha((NAME + "|" + parent["request_id"] + "|" + ph).encode())[:24]
        rows.append(dict(request_id=rid, question_id=qid, condition="sequence_only", prompt=prompt, prompt_sha256=ph))
        selection.append(dict(request_id=rid, question_id=qid, parent_request_id=parent["request_id"],
            parent_prompt_sha256=parent["prompt_sha256"], instruction_sha256=sha(prefix.encode()),
            sequence_sha256=sha(seq.encode()), sequence_length=len(seq), query_patches=expected_patches,
            group=selected[qid]["group"], E6_clear=True, original_primary=True,
            source_sequence_json_pointer="question_id=" + qid + "/sequence"))
    routes = [
        ("qwen9b", "Qwen3.5-9B GPU BF16", "gpu", "bfloat16", 4, 8192, "distance_common_20261129.zip", "distance_common_20261129"),
        ("fold2reason", "Fold2Reason GPU BF16", "gpu", "bfloat16", 4, 8192, "distance_common_20261129.zip", "distance_common_20261129"),
        ("llama3", "Llama3-8B GPU FP16", "gpu", "float16", 4, 7168, "distance_llama3_fp16_20261130.zip", "distance_llama3_fp16_20261130/workers/llama3_s0"),
        ("qwen27b", "Qwen3.5-27B CPU FP32", "cpu", "float32", 2, 8192, "distance_qwen27b_cpu_20261130.zip", "distance_qwen27b_cpu_20261130/workers/qwen27b_s0"),
    ]
    configs, expanded = {}, []
    for arm, model, device, dtype, batch, max_input, archive, member in routes:
        parent_path = base / "baselines/packets" / archive
        worker = out / "workers" / arm
        worker.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(parent_path) as z:
            old_lock = json.loads(z.read(member + "/packet.lock.json"))
            old_config = json.loads(z.read(member + "/protocol.json"))
            inherited = {}
            for name in old_lock["files"]:
                if name in ("requests.jsonl", "protocol.json"):
                    continue
                data = z.read(member + "/" + name)
                assert sha(data) == old_lock["files"][name]
                inherited[name] = sha(data)
                if name == "runner.py":
                    assert b"pb_dx29_" in data
                    data = data.replace(b"pb_dx29_", b"pb_seq10_")
                (worker / name).write_bytes(data)
            assert old_config["max_input_tokens"] == max_input
            assert old_config["max_new_tokens"] == 1024 and old_config["do_sample"] is False and old_config["seed"] == 20261129
            jsonl(worker / "requests.jsonl", rows)
            cfg = dict(name=NAME, models=[arm], questions=54, groups=40, requests_per_model=54,
                conditions={"sequence_only": 54}, max_input_tokens=max_input, max_new_tokens=1024,
                do_sample=False, seed=20261129, batch=batch, execution_device=device, precision=dtype,
                training=False, private_labels_in_packet=False, profile_request_ids=[],
                parent_archive=archive, parent_member=member, parent_protocol_sha256=sha(z.read(member + "/protocol.json")),
                instruction_change="none", input_change="Replace coordinates with source sequence; preserve both query_patches lists.")
            write(worker / "protocol.json", cfg)
            lock = dict(files={p.name: sha(p.read_bytes()) for p in sorted(worker.iterdir()) if p.is_file() and p.name != "packet.lock.json"}, private_labels_in_packet=False)
            if "adapter" in old_lock:
                lock["adapter"] = old_lock["adapter"]
            write(worker / "packet.lock.json", lock)
            configs[arm] = dict(model=model, arm=arm, device=device, dtype=dtype, batch=batch,
                max_input_tokens=max_input, max_new_tokens=1024, do_sample=False, seed=20261129,
                worker="workers/" + arm, parent_archive=archive, parent_archive_sha256=sha(parent_path.read_bytes()),
                parent_member=member, inherited_files=inherited,
                runner_change="Only scheduler job prefix pb_dx29_ -> pb_seq10_; inference code is unchanged.")
        expanded.extend(dict(r, model_config=arm, parent_request_id=s["parent_request_id"], group=s["group"])
                        for r, s in zip(rows, selection))
    jsonl(out / "requests.jsonl", expanded)
    jsonl(out / "selection.jsonl", selection)
    write(out / "protocol.json", dict(name=NAME, frozen_date="2026-12-10", status="prepared_not_executed",
        questions=54, families=40, model_configurations=4, planned_calls=216, observed_model_responses=0,
        selection="All original-primary, E6-clear distance questions in the current joint graph; no response-based selection.",
        joint_graph_sha256=audit["sha256"], model_configs=configs,
        source_files={str(p.relative_to(base)).replace("\\", "/"): sha(p.read_bytes()) for p in (audit_path, source_path, prompts_path)},
        sequence_semantics="The parent coordinate prompt has no sequence; S replaces its coordinates with the verified full sequence. Task wording and residue queries are unchanged.",
        scoring=dict(required_keys=["distance_A", "distance_B", "delta", "change", "witness_A", "witness_B"],
            expected_change="insufficient_evidence", required_null=["distance_A", "distance_B", "delta", "witness_A", "witness_B"],
            denominator="All 54 selected questions per model, including missing or invalid responses.",
            independent_unit="40 current joint families", statistic="Question mean within family, then equal family mean.")))
    entry = Path(__file__).with_name("sequence_control_entry.py")
    (out / "control.py").write_bytes(entry.read_bytes())
    (out / "README.md").write_text(README, encoding="utf-8", newline="\n")
    write(out / "packet.lock.json", dict(files={p.relative_to(out).as_posix(): sha(p.read_bytes()) for p in sorted(out.rglob("*"))
        if p.is_file() and p != out / "packet.lock.json" and "__pycache__" not in p.parts}))
    api = runpy.run_path(str(out / "control.py"))
    verification = api["verify"](out)
    archive_path = base / "baselines/packets" / (NAME + ".zip")
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                info = zipfile.ZipInfo(NAME + "/" + p.relative_to(out).as_posix(), (2026, 12, 10, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, p.read_bytes())
    verification.update(archive=archive_path.relative_to(base).as_posix(), archive_sha256=sha(archive_path.read_bytes()), archive_bytes=archive_path.stat().st_size)
    write(base / "configs/sequence_distance_20261210/verification.json", verification)
    print(json.dumps(verification, ensure_ascii=False))


def build_contact(base, parent_archive):
    name = "sequence_contact27b_20261210"
    out = base / "baselines" / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "runs").exists() or (out / "latest_submission.json").exists():
        raise RuntimeError("Cannot rebuild a contact packet with execution records")
    source_path = base / "questions/contact.jsonl"
    source = [json.loads(l) for l in source_path.read_text(encoding="utf-8").splitlines()]
    groups = {}
    questions = {}
    for row in source:
        require = row["pool"] == "main_heldout" and row["condition"] == "coordinates" and row["protocol"] == "single"
        assert require
        groups.setdefault(row["homology_component_id"], set()).add(row["question_id"])
        questions.setdefault(row["question_id"], []).append(row)
    rank = lambda qid: sha((name + "|" + qid).encode())
    chosen = sorted((min(qids, key=rank) for qids in groups.values()), key=rank)
    assert len(chosen) == len(groups) == 132
    requests, mapping = [], []
    for qid in chosen:
        parts = sorted(questions[qid], key=lambda r: r["state"])
        assert [r["state"] for r in parts] == ["A", "B"]
        state_prompts = []
        for parent in parts:
            assert sha(parent["prompt"].encode()) == parent["prompt_sha256"]
            prefix, payload = parent["prompt"].split("\nInput:\n", 1)
            data = json.loads(payload)
            assert set(data) == {"task", "sequence", "query_atoms", "contact_cutoff_angstrom", "coordinates"}
            del data["coordinates"]
            prompt = prefix + "\nInput:\n" + json.dumps(data, separators=(",", ":"))
            ph = sha(prompt.encode())
            rid = sha((name + "|" + parent["request_id"] + "|" + ph).encode())[:32]
            row = dict(parent, request_id=rid, condition="sequence_only", prompt=prompt, prompt_sha256=ph)
            requests.append(row)
            mapping.append(dict(request_id=rid, parent_request_id=parent["request_id"], question_id=qid,
                state=parent["state"], parent_prompt_sha256=parent["prompt_sha256"], instruction_sha256=sha(prefix.encode()),
                sequence_sha256=sha(data["sequence"].encode()), query_atoms=data["query_atoms"],
                original_homology_group=parent["homology_component_id"], pair_id=parent["pair_id"]))
            state_prompts.append(prompt)
        assert state_prompts[0] == state_prompts[1]
    with zipfile.ZipFile(parent_archive) as z:
        prefix = "strong27full_20261129/"
        parent_spec = json.loads(z.read(prefix + "packet.lock.json"))
        inherited = {}
        for file, digest in parent_spec["files"].items():
            if file == "requests.jsonl":
                continue
            data = z.read(prefix + file)
            assert sha(data) == digest
            inherited[file] = digest
            if file == "conformation_grounding/extension_runner_20261027.py":
                assert data.count(b"'input_track': 'text_local_CA'") == 1
                data = data.replace(b"'input_track': 'text_local_CA'", b"'input_track': 'sequence_only'")
            path = out / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    jsonl(out / "requests.jsonl", requests)
    jsonl(out / "selection.jsonl", mapping)
    write(out / "protocol.json", dict(name=name, frozen_date="2026-12-10", status="prepared_not_executed",
        model="Qwen3.5-27B BF16", questions=132, original_homology_groups=132, planned_calls=264, observed_model_responses=0,
        selection="One question from every original homology_component_id, selected by the minimum SHA-256 of sequence_contact27b_20261210|question_id. Preserve both states. No labels or responses are read.",
        parent_archive_sha256=sha(parent_archive.read_bytes()), parent_archive_name=parent_archive.name,
        source_questions_sha256=sha(source_path.read_bytes()), inherited_files=inherited,
        runner_change="Only input_track metadata changes from text_local_CA to sequence_only; inference functions are unchanged.",
        max_input_tokens=4096, max_new_tokens=512, thinking=False, do_sample=False,
        device="two CUDA GPUs", dtype="torch.bfloat16", batch=1,
        environment=dict(torch="2.6.0+cu118", transformers="5.19.0"),
        instruction_change="none", input_change="Remove coordinates only; sequence, query_atoms, task and cutoff remain byte-equivalent JSON values.",
        state_pair_semantics="Both S prompts are identical; separate A/B request IDs preserve the parent denominator.",
        scoring="Expected abstain=true, answer=null, evidence.distance_angstrom=null; report both-state refusal and state refusal.",
        scope="Original heldout diagnostic subset; the 132 groups are the frozen original grouping, not newly confirmed independent families."))
    (out / "control.py").write_bytes(Path(__file__).with_name("sequence_contact_entry.py").read_bytes())
    (out / "README.md").write_text(CONTACT_README, encoding="utf-8", newline="\n")
    spec = {k: parent_spec[k] for k in ("schema", "max_input_tokens", "max_new_tokens", "thinking", "evaluator_labels_in_packet", "announced_dtype", "announced_device")}
    spec.update(source_plan_sha256=sha((out / "protocol.json").read_bytes()),
        runs={"qwen35_27b_bf16_sequence": dict(pool="main_heldout", conditions=["sequence_only"],
            cohort="frozen_hash_one_question_per_original_homology_group", request_ids=[r["request_id"] for r in requests], checkpoint_manifest="checkpoint_expected.json")},
        files={p.relative_to(out).as_posix(): sha(p.read_bytes()) for p in sorted(out.rglob("*"))
               if p.is_file() and p != out / "packet.lock.json" and "__pycache__" not in p.parts})
    write(out / "packet.lock.json", spec)
    api = runpy.run_path(str(out / "control.py"))
    verification = api["verify"](out)
    archive_path = base / "baselines/packets" / (name + ".zip")
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                info = zipfile.ZipInfo(name + "/" + p.relative_to(out).as_posix(), (2026, 12, 10, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, p.read_bytes())
    verification.update(archive=archive_path.relative_to(base).as_posix(), archive_sha256=sha(archive_path.read_bytes()), archive_bytes=archive_path.stat().st_size)
    write(base / "configs/sequence_contact27b_20261210/verification.json", verification)
    print(json.dumps(verification, ensure_ascii=False))


README = """# 同配置距离 S 序列对照补测包

状态：已冻结并通过本地校验；未提交作业，模型回答 0 条。

复用现有隔离主集的54题／40联合家族，四个原模型配置各54条，共216次计划调用。题目由原主分析资格与当前E6家族隔离字段选择，不读取模型成绩。

原坐标题面不含序列。S把每态的coordinates替换为原始问题记录中的完整序列，序列SHA-256与当前家族登记一致；两态query_patches、任务指令、输出字段和判定阈值保持原文。模型实际接收的Data仅含sequence与query_patches，不含结构、几何真值、家族或来源标识。

| 配置 | 精度／设备 | batch | 输入上限 | 输出上限 |
|---|---|---:|---:|---:|
| Qwen3.5-9B | BF16 GPU | 4 | 8192 | 1024 |
| Fold2Reason | BF16 GPU | 4 | 8192 | 1024 |
| Llama3-8B | FP16 GPU | 4 | 7168 | 1024 |
| Qwen3.5-27B | FP32 CPU | 2 | 8192 | 1024 |

四路维持原权重锁、模型加载、chat template、贪心解码和seed=20261129。复用原runner，仅修改调度作业名前缀以区分本批。原程序在运行前逐文件核对权重，并保存输入token哈希、原始回答、作业号、预算和完成回执。27B CPU沿用原GPU队列中的纯CPU资源申请，不申请GPU GRES。

在解压目录运行本地验证（仅Python标准库，不加载模型）：

```bash
python control.py verify
```

上传完整目录后，在原算力中心使用既有环境逐配置提交：

```bash
~/proteinvlm_smoke/.venv/bin/python control.py submit --model qwen9b --minutes 120
~/proteinvlm_smoke/.venv/bin/python control.py submit --model fold2reason --minutes 120
~/proteinvlm_smoke/.venv/bin/python control.py submit --model llama3 --minutes 120
~/proteinvlm_smoke/.venv/bin/python control.py submit --model qwen27b --minutes 120
```

`--resume`沿用原runner的终态检查和逐请求续跑。`run --model ...`仅用于已获得Slurm分配的作业；不能改变设备或精度。结果保存在`workers/<model>/results/<arm>_<device>/`。四路完成后运行`python control.py score`，要求216份回答与四份完成回执齐全；输出每题严格拒答结果、micro和家族等权macro。严格拒答要求change=insufficient_evidence，距离、差值及witness均为null。未完成时不会生成完整成绩。

`requests.jsonl`记录216项模型配置×请求映射；`selection.jsonl`保存54题、父请求、提示哈希、序列哈希和联合家族；`protocol.json`记录来源文件与原runner哈希；`packet.lock.json`锁定全部执行输入。

此包仅覆盖距离54题，不覆盖功能距离的9B／Fold2Reason／Llama3 CPU FP32配置及其全部功能扩展题，也不覆盖主接触27B BF16；后者另见`../sequence_contact27b_20261210/`。既有CPU9B和历史27B开发诊断中的S条件需按各自协议引用。请求冻结尚未增加S答卷或补齐上述模型成绩。
"""

CONTACT_README = """# 主接触27B同配置S对照补测包

状态：已冻结并通过本地校验；未提交作业，模型回答0条。

在原132个homology_component_id组中，各取`SHA256(sequence_contact27b_20261210|question_id)`最小的一题，保留A/B两态，得到132题／264次调用。选题仅读取公开问题，不读取标签或模型回答；这132组沿用原分组。

从父坐标请求仅移除coordinates；序列、查询原子、8 Å定义、指令和输出格式均保持原值。两态S提示完全相同。每条记录保留父请求ID与提示哈希，条件为sequence_only。预期拒答为abstain=true、answer=null、evidence.distance_angstrom=null。

复用原主接触27B的权重清单和全部推理代码，BF16双GPU、单请求推理、输入4096 token、输出512 token、贪心、thinking=false。要求原torch 2.6.0+cu118与transformers 5.19.0；运行前验证全部权重哈希。仅将原runner的input_track元数据改为sequence_only。

```bash
python control.py verify
~/proteinvlm_smoke/.venv/bin/python control.py submit --minutes 180
```

`--resume`核对上一作业已进入终态，再读取原runner的逐请求缓存续跑。`run`仅在本批Slurm分配中执行。结果目录为`runs/qwen35_27b_bf16_sequence/`，原runner保存回答、输入哈希、权重预检、配置与完成回执。`python control.py collect`只在264条全部完成后导出。此包尚无模型结果，不能并入当前22,579条回答计数。

`packet.lock.json`锁定请求与执行代码，`protocol.json`保存父包及继承代码哈希，`selection.jsonl`保存父子请求映射。另一个`../sequence_distance_20261210/`包提供四配置216条距离S请求。
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--contact-parent", type=Path)
    args = parser.parse_args()
    build(args.base.resolve())
    if args.contact_parent:
        build_contact(args.base.resolve(), args.contact_parent.resolve())
