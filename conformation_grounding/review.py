"""Build auditable structure-review panels; never impersonate human approval."""
from __future__ import annotations

import argparse
import csv
from collections import Counter

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from .geometry import column, distance_independent
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl


def align_ca(a, b):
    """Proper Kabsch rotation for intrachain display only; labels use raw coordinates."""
    ac, bc = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(bc.T @ ac)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    fitted = bc @ u @ correction @ vt + a.mean(0)
    return fitted, float(np.sqrt(np.mean(np.sum((a - fitted) ** 2, axis=1))))


def backbone_inventory(doc, label_chain):
    size = len(column(doc, "_atom_site.id"))
    fields = [column(doc, key, size) for key in (
        "_atom_site.label_asym_id", "_atom_site.label_seq_id", "_atom_site.label_atom_id",
        "_atom_site.label_alt_id", "_atom_site.pdbx_PDB_model_num", "_atom_site.occupancy")]
    atoms, ambiguous = {}, set()
    for chain, pos, atom, alt, model, occupancy in zip(*fields):
        if chain != label_chain or not pos.isdigit() or model != "1" or atom not in ("N", "CA", "C", "O"):
            continue
        position = int(pos)
        if float(occupancy) <= 0:
            continue
        if alt not in (".", "?") or atom in atoms.get(position, set()):
            ambiguous.add(position)
        atoms.setdefault(position, set()).add(atom)
    return {pos for pos, names in atoms.items() if len(names) == 4 and pos not in ambiguous}


def update_review_sheet(path, reports):
    """Refresh panel paths without erasing independently entered review decisions."""
    previous = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            previous = {r["pair_id"]: r for r in csv.DictReader(stream)}
    rows = []
    for report in reports:
        old = previous.get(report["pair_id"], {})
        rows.append({"pair_id": report["pair_id"], "panel": report.get("panel", old.get("panel", "")),
                     "visual_review_status": old.get("visual_review_status", "pending"),
                     "human_review_status": old.get("human_review_status", "pending"),
                     "notes": old.get("notes", "")})
    # Preserve any historical rows even if an audit filters its rendered subset.
    rows.extend(r for key, r in previous.items() if key not in {x["pair_id"] for x in rows})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["pair_id", "panel", "visual_review_status", "human_review_status", "notes"])
        writer.writeheader(); writer.writerows(rows)
    return rows


def render_panel(entry, pair, queries, output, rmsd, fitted):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    positions = pair["positions"]
    a = np.array([pair["coordinates_A"][str(p)] for p in positions])
    colors = ("#1666b3", "#df781e")
    fig = plt.figure(figsize=(12, 8.5))
    changed = next(q for q in queries if q["change"] in ("gained", "lost"))
    stable = next(q for q in queries if q["change"] == "retained")
    display = ((a, fitted, positions, "Entire common CA chain; display alignment only"),
               (a, fitted, positions, "Second view; distances measured before alignment"))
    for index, (x, y, ids, title) in enumerate(display, 1):
        ax = fig.add_subplot(2, 2, index, projection="3d")
        # Do not join across unresolved sequence gaps.
        for xyz, color, label in ((x, colors[0], "A"), (y, colors[1], "B")):
            ax.scatter(*xyz.T, s=2, c=color, alpha=.5, label=label)
            for i in range(len(ids) - 1):
                if ids[i + 1] == ids[i] + 1:
                    ax.plot(*xyz[i:i + 2].T, color=color, linewidth=.5, alpha=.45)
        ax.view_init(elev=25 if index == 1 else 70, azim=25 if index == 1 else 110)
        ax.set_title(title, fontsize=9)
        ax.set_box_aspect(np.maximum(np.ptp(np.vstack([x, y]), axis=0), 1))
        ax.legend(fontsize=8)
        ax.set_xlabel("X / A"); ax.set_ylabel("Y / A"); ax.set_zlabel("Z / A")
    for index, query in enumerate((changed, stable), 3):
        ax = fig.add_subplot(2, 2, index, projection="3d")
        chosen = [p for p in positions if any(abs(p - q) <= 2 for q in query["residues"])]
        for state, color in zip(("A", "B"), colors):
            xyz = np.array([pair[f"coordinates_{state}"][str(p)] for p in chosen])
            ends = np.array([pair[f"coordinates_{state}"][str(p)] for p in query["residues"]])
            # Independently translate local groups for legibility; never recompute labels here.
            xyz -= ends.mean(0); ends -= ends.mean(0)
            ax.scatter(*xyz.T, c=color, s=22, alpha=.6)
            ax.plot(*ends.T, c=color, linewidth=3, label=f"{state}: {query[f'distance_{state}_angstrom']:.3f} A")
            for position, point in zip(query["residues"], ends):
                ax.text(*point, str(position), color=color, fontsize=8)
        ax.set_title(f"{query['question_id']} | {query['change']} | delta={query['delta_distance_angstrom']:+.3f} A", fontsize=9)
        ax.legend(fontsize=8); ax.set_xlabel("X / A"); ax.set_ylabel("Y / A"); ax.set_zlabel("Z / A")
        ax.view_init(elev=25, azim=35)
    fig.suptitle(f"{entry['pair_id']} | {entry['raw_A'].split('/')[-1]}:{entry['metadata_A']['auth_chain']} vs "
                 f"{entry['raw_B'].split('/')[-1]}:{entry['metadata_B']['auth_chain']}\n"
                 f"Full sequence length {entry['sequence_length']}; common CA {entry['common_ca_count']}; fitted RMSD {rmsd:.3f} A\n"
                 "C-alpha geometry review only; no function, pocket, or interface approval", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .9))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=str(ROOT))
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-pairs", type=str, help="Comma-separated frozen audit selection; all pairs still numerically checked")
    args = parser.parse_args()
    from pathlib import Path
    root = Path(args.root).resolve()
    manifests = read_jsonl(root / "data_manifest" / "pilot_manifest.jsonl")
    render_pairs=set(args.render_pairs.split(",")) if args.render_pairs else None
    if render_pairs is not None and not render_pairs <= {r["pair_id"] for r in manifests}:
        parser.error("Unknown render pair")
    truths = read_jsonl(root / "labels_private" / "pilot_labels.jsonl")
    reports = []
    directory = root / "review"
    for entry in manifests:
        pair = load(root / "structures" / "normalized" / (entry["pair_id"] + ".json"))
        queries = [row for row in truths if row["pair_id"] == entry["pair_id"]]
        positions = pair["positions"]
        ca_a = np.array([pair["coordinates_A"][str(p)] for p in positions])
        ca_b = np.array([pair["coordinates_B"][str(p)] for p in positions])
        fitted, rmsd = align_ca(ca_a, ca_b)
        mapping = load(root / "mapping" / (entry["pair_id"] + ".json"))
        checks, warnings, context, backbone = [], [], {}, {}
        checks.append(sha256(root / "structures" / "normalized" / (entry["pair_id"] + ".json")) == entry["normalized_sha256"])
        for state in ("A", "B"):
            path = root / entry[f"raw_{state}"]
            checks.append(sha256(path) == entry[f"raw_sha256_{state}"])
            doc = MMCIF2Dict(str(path))
            complete = backbone_inventory(doc, entry[f"metadata_{state}"]["label_chain"])
            backbone[state] = complete
            context[state] = {"title": column(doc, "_struct.title"), "method": entry[f"metadata_{state}"]["experimental_method"],
                              "resolution": entry[f"metadata_{state}"]["resolution_angstrom"],
                              "nonpolymer_components": sorted(set(column(doc, "_pdbx_entity_nonpoly.comp_id"))),
                              "complete_unambiguous_backbone_positions": len(complete)}
            xyz = np.array([pair[f"coordinates_{state}"][str(p)] for p in positions])
            abnormal = [positions[i] for i in range(len(positions) - 1) if positions[i + 1] == positions[i] + 1
                        and not 2.8 <= np.linalg.norm(xyz[i + 1] - xyz[i]) <= 4.6]
            if abnormal:
                warnings.append({"type": "unusual_adjacent_CA_distance", "state": state, "positions": abnormal})
            query_positions = sorted({p for q in queries for p in q["residues"]})
            low_occ = [p for p in query_positions if mapping[state][str(p)]["occupancy"] < .8]
            high_b = [p for p in query_positions if mapping[state][str(p)]["b_iso"] > 80]
            if low_occ: warnings.append({"type": "query_occupancy_below_0.8", "state": state, "positions": low_occ})
            if high_b: warnings.append({"type": "query_B_above_80_not_universal_quality_cutoff", "state": state, "positions": high_b})
        for query in queries:
            for state in ("A", "B"):
                coords = {int(p): xyz for p, xyz in pair[f"coordinates_{state}"].items()}
                measured = distance_independent(coords, *query["residues"])
                checks.append(abs(measured - query[f"distance_{state}_angstrom"]) < 1e-6)
                checks.append((measured < 8) == query[f"contact_{state}"])
        common_backbone = sorted(backbone["A"] & backbone["B"])
        report = {"pair_id": entry["pair_id"], "created_at_utc": stamp(), "automated_checks_pass": all(checks),
                  "checks": len(checks), "common_CA_fitted_RMSD_angstrom": rmsd,
                  "label_counts": dict(Counter(q["change"] for q in queries)), "context": context,
                  "warnings": warnings, "common_backbone_positions": common_backbone,
                  "prot2chat_full_sequence_complete_and_under_512": len(common_backbone) == entry["sequence_length"] and entry["sequence_length"] <= 512,
                  "visual_review_status": "pending", "human_review_status": "pending",
                  "review_scope": "intrachain CA only; biological relevance not automatically approved"}
        old_report_path=directory / "pairs" / (entry["pair_id"] + ".json")
        if old_report_path.exists():
            old_report=load(old_report_path)
            if old_report.get("panel") and (root/old_report["panel"]).exists():
                report["panel"]=old_report["panel"]
                report["panel_sha256"]=sha256(root/old_report["panel"])
        if args.render and (render_pairs is None or entry["pair_id"] in render_pairs):
            panel = directory / "panels" / (entry["pair_id"] + ".png")
            render_panel(entry, pair, queries, panel, rmsd, fitted)
            report["panel"] = panel.relative_to(root).as_posix()
            report["panel_sha256"] = sha256(panel)
        reports.append(report)
        dump(directory / "pairs" / (entry["pair_id"] + ".json"), report)
        print(entry["pair_id"], "checks", all(checks), "warnings", len(warnings), flush=True)
    write_jsonl(directory / "automated_review.jsonl", reports)
    if args.render:
        from PIL import Image, ImageDraw
        rendered=[r for r in reports if r.get("panel") and (render_pairs is None or r["pair_id"] in render_pairs)]
        for page in range((len(rendered) + 5) // 6):
            sheet = Image.new("RGB", (1800, 1950), "white")
            draw = ImageDraw.Draw(sheet)
            draw.text((20, 10), "Structure-review sheet: BLUE=A, ORANGE=B; geometry only, human approval pending", fill="black")
            for offset, row in enumerate(rendered[page * 6:(page + 1) * 6]):
                with Image.open(root / row["panel"]) as panel:
                    panel.thumbnail((900, 630))
                    sheet.paste(panel, ((offset % 2) * 900, 45 + (offset // 2) * 630))
            sheet.save(directory / f"review_sheet_{page + 1:02d}.png")
    review_rows = update_review_sheet(directory / "visual_review.csv", reports)
    dump(directory / "review_summary.json", {"pairs": len(reports), "automated_pass": sum(r["automated_checks_pass"] for r in reports),
         "pairs_with_warnings": sum(bool(r["warnings"]) for r in reports),
         "human_approved": sum(r["human_review_status"] == "approved" for r in review_rows),
         "visual_review_pending": sum(r["visual_review_status"] == "pending" for r in review_rows),
         "prot2chat_complete_sequence_eligible": sum(r["prot2chat_full_sequence_complete_and_under_512"] for r in reports)})


if __name__ == "__main__":
    main()
