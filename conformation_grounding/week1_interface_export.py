"""Export all screened records and deduplicated local-interface developer examples."""
from collections import Counter
import math

from .io import ROOT, dump, load, read_jsonl, write_jsonl, sha256, stamp
from .week1_audit import check, write_tsv
from .week1_interface_curated import safe_match


def main():
    base = ROOT / "experiments/week1_interface_followup_20261023"
    out = base / "exports"
    check(not (out / "exports.lock.json").exists(), "Export already frozen")
    out.mkdir(exist_ok=True)
    records, accepted, questions, seen = [], [], [], set()
    for directory in (base, base / "additional_sources", base / "curated_hiv_protease"):
        for rel, digest in load(directory / "results.lock.json")["files"].items():
            check(sha256(directory / rel) == digest, "Source audit changed")
        for row in read_jsonl(directory / "candidate_audit.jsonl"):
            records.append(row)
            if row["status"] != "candidate_local_CA_interface_change_review_pending":
                continue
            source = row["source_row"]
            path = directory / "assemblies" / (row["candidate_id"] + ".json")
            assembly = load(path)
            safe_match(assembly["a"], assembly["b"], source["chain_a"], source["chain_b"])
            for partner in row["partners"]:
                if partner.get("status") != "local_geometry_verified":
                    continue
                state_keys = [(source["pdb_" + s].upper(), str(source["asm_" + s]),
                               tuple(sorted((source["chain_" + s], partner["partner_" + s.upper()])))) for s in ("a", "b")]
                if state_keys[0] == state_keys[1]:
                    continue
                key = tuple(sorted(state_keys))
                if key in seen:
                    continue
                seen.add(key)
                pid = "w1_interface_" + str(len(accepted) + 1).zfill(3)
                accepted.append({"pair_id": pid, "source_candidate_id": row["candidate_id"],
                    "pdb_A": source["pdb_a"].upper(), "pdb_B": source["pdb_b"].upper(),
                    "assembly_A": source["asm_a"], "assembly_B": source["asm_b"],
                    "target_A": source["chain_a"], "partner_A": partner["partner_A"],
                    "target_B": source["chain_b"], "partner_B": partner["partner_B"],
                    "target_sequence_sha256": row["states"]["A"]["target_metadata"]["sequence_sha256"],
                    "metric": partner.get("metric", "directed_interchain_CA_distance"),
                    "assembly_mapping_path": path.relative_to(ROOT).as_posix(),
                    "common_target_CA": len(partner["common_target_positions"]),
                    "common_partner_CA": len(partner["common_partner_positions"]),
                    "AI_review": "accept_with_restrictions: local coordinate geometry only; human and family/domain approval absent"})
                for q in partner["questions"]:
                    witnesses = {}
                    for s in ("a", "b"):
                        target = assembly[s][source["chain_" + s]]
                        other = assembly[s][partner["partner_" + s.upper()]]
                        i, j = str(q["target_position"]), str(q["partner_position"])
                        value = min(math.dist(target["coords"][i], other["coords"][j]),
                                    math.dist(target["coords"][j], other["coords"][i]))
                        check(abs(value - q["distance_" + s.upper() + "_angstrom"]) < 1e-6, "Export measurement mismatch")
                        witnesses[s.upper()] = {"target_chain": source["chain_" + s], "partner_chain": partner["partner_" + s.upper()],
                            "target_i": target["mapping"][i], "partner_j": other["mapping"][j],
                            "target_j": target["mapping"][j], "partner_i": other["mapping"][i]}
                    questions.append({"question_id": pid + "_q" + str(sum(x["pair_id"] == pid for x in questions) + 1).zfill(2),
                        "pair_id": pid, **q, "atom_witness_mapping": witnesses,
                        "assembly_mapping_path": path.relative_to(ROOT).as_posix(),
                        "source_state_metadata": row["states"], "human_approved": False})
    write_jsonl(out / "all_candidate_decisions.jsonl", records)
    write_tsv(out / "accepted_candidates.tsv", accepted)
    write_jsonl(out / "questions.jsonl", questions)
    summary = {"created_at_utc": stamp(), "candidate_rows": len(records), "pinned_ProMiSE_source_rows": 577,
        "protected_source_rows": sum(r["status"] == "quarantined_protected_PDB_no_geometry" for r in records),
        "original_pilot_rows": 30, "curated_panel_rows": 10, "unique_structure_pairs": len(accepted),
        "exact_target_sequence_groups": len({r["target_sequence_sha256"] for r in accepted}),
        "questions": len(questions), "question_label_counts": dict(Counter(r["label"] for r in questions)),
        "independent_max_error_angstrom": max([r["independent_max_error_angstrom"] for r in questions] + [0]),
        "human_approved_pairs": 0, "all_atom_BSA_pairs": 0, "formal_test_authorized": False,
        "scope": "Selected single-family symmetric local CA development feasibility; no independent family generalization, BSA or biological-state approval"}
    dump(out / "summary.json", summary)
    report = """# 局部界面缺口补全

本轮审计617条记录：577条固定ProMiSE来源、原30对、另选固定HIV蛋白酶5结构的10组合。ProMiSE中82条保护隔离、495条完成筛查，没有合格同目标同伙伴配对；原30对生物装配20对单体、10对无明确引用。不能将ASU多链当生物界面。

新增唯一可行样本为**1HHP/1HSG，1对、1个精确序列组、9题**：3题获得接触、3题保留接触、3题维持非接触。两态均为99残基同源二聚体，所有共同Cα均存在；完整沉积化学序列及二硫键拓扑一致，查询Cα全占有率且无备选构象。其他9组合按7条化学不符、2条序列不符排除。

任务是无序位置{i,j}的两种对称跨链距离最小值；不是任意命名链的有向接触。逐态交换两条同源链不会改变答案。A2B等target身份不明的混合/高阶寡聚体拒绝。复合物内部保持原生装配相对位置，没有各链单独拟合。Gemmi装配与原CIF矩阵独立逐点验证，9题独立测距最大差异8.88e-16 Å。

**AI审查意见：附条件接受为局部坐标几何开发例子。** 1HHP为2.7 Å未结合结构，1HSG为2.0 Å抑制剂复合物；不把不同配体状态直接作为几何真值或因果标签。单一蛋白和人工选定来源不能支持总体覆盖/跨家族结论。没有电子密度重精修、真人签名，也没有全原子界面/BSA标签；模型实验前仍须家族/结构域审查。

官方来源：[1HHP](https://www.rcsb.org/structure/1HHP)、[1HSG](https://www.rcsb.org/structure/1HSG)。选源规则已在计算前冻结；候选失败后没有调整距离阈值。

入口：[样本表](accepted_candidates.tsv)、[逐题真值与原子证据](questions.jsonl)、[617条完整审计](all_candidate_decisions.jsonl)、[汇总](summary.json)。原始数据缓存和装配映射位于上级目录，均有来源和哈希。此补充不修改原冻结30对、不解除正式测试、不运行模型。
"""
    (out / "report.md").write_text(report, encoding="utf-8")
    dump(out / "exports.lock.json", {"script_sha256": sha256(__file__), "files": {p.name: sha256(p) for p in out.iterdir() if p.is_file() and p.name != "exports.lock.json"}})
    print(summary)


if __name__ == "__main__":
    main()
