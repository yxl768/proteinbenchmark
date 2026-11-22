"""Score precommitted Prot2Chat forced choices after validating the archived free-generation controls."""
from collections import defaultdict
import math

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256
from evaluation.offline_representation import require


NEW = ROOT/"experiments/ai_followup_20261109"
OUT = ROOT/"review/ai_followup_20261109"
PACK = ROOT/"deliverables/week3_native_20261029"


def assess():
    val = load(OUT/"choice_validation.json")
    require(val["passed"] and all(r["actual"] == r["expected"] for r in val["controls"]), "Unvalidated choice logits")
    choices = read_jsonl(OUT/"choice_logits.jsonl")
    design = load(NEW/"choice_inputs.json")["inputs"]
    require(val["input_lock_sha256"] == sha256(NEW/"choice_inputs.json"), "Choice inputs changed")
    sources = {r["request_id"]:r for r in read_jsonl(PACK/"requests.jsonl") if r["condition"] == "native_structure"}
    prior = {r["question_id"]:r for r in read_jsonl(ROOT/"labels_private/pilot_labels.jsonl")}
    lookup = {r["id"]:r for r in design["requests"]}
    grouped = defaultdict(dict)
    mass = defaultdict(list)
    for r in choices:
        q = lookup[r["request"]]
        require(all(r[k] == q[k] for k in ("question_id","state","positions","order")) and
                (r["form"] == "text_only" or r["pdb_sha256"] == q["pdb_sha256"]), "Choice routing differs")
        slot = (r["question_id"],r["form"],r["state"])
        require(r["order"] not in grouped[slot], "Repeated option order")
        grouped[slot][r["order"]] = r
        for mode in ("next","after_bos"):
            m = r[mode]
            logmass = {c: math.log(sum(math.exp(v) for v in tab.values())) for c,tab in m["option_logits"].items()}
            odds = logmass["A"]-logmass["B"]
            total = sum(math.exp(x-m["log_partition"]) for x in logmass.values())
            require(abs(odds-m["log_odds_A_over_B"]) < 1e-10 and abs(total-m["option_mass"]) < 1e-12,
                    "Raw logits do not reproduce option probabilities")
            mass[r["form"],mode].append(total)
    require(len(choices)==16 and len(grouped)==8 and all(len(v)==2 for v in grouped.values()),"Missing conditional choice")
    items = []
    for qid in sorted({r["question_id"] for r in choices}):
        record = dict(question_id=qid, states={}, paired={})
        for s in ("A","B"):
            request = grouped[qid,"native",s]["contact_first"]["request"]
            inp = lookup[request]
            r = sources[inp["request_id"]]
            tr = r["transport"]
            path = PACK/tr["pdb_path"]
            require(sha256(path)==tr["pdb_sha256"]==inp["pdb_sha256"] and r["sequence_group_id"]==prior[qid]["sequence_group_id"]
                    and inp["positions"]==prior[qid]["residues"], "Question, sequence or PDB mismatch")
            ca = {int(x[22:26]):[float(x[j:j+8]) for j in (30,38,46)] for x in path.read_text(encoding="ascii").splitlines()
                  if x.startswith("ATOM  ") and x[12:16].strip()=="CA" and x[21]=="A" and x[26]==" "}
            points = [ca[p] for p in inp["positions"]]
            d = math.dist(*points)
            require(abs(d-prior[qid]["distance_"+s+"_angstrom"])<.002 and (d<8)==prior[qid]["contact_"+s],
                    "Frozen geometric reference differs from PDB")
            st = dict(positions=inp["positions"],coordinates=points,pdb_sha256=inp["pdb_sha256"],pdb_distance=d,
                      frozen_distance=prior[qid]["distance_"+s+"_angstrom"],expected="contact" if d<8 else "no_contact",decisions={})
            for form in ("native","text_only"):
                records = grouped[qid,form,s]
                st["decisions"][form] = {}
                for mode in ("next","after_bos"):
                    pos = records["contact_first"][mode]["log_odds_A_over_B"]
                    neg = -records["contact_second"][mode]["log_odds_A_over_B"]
                    odds = (pos+neg)/2
                    y = None if odds==0 else "contact" if odds>0 else "no_contact"
                    st["decisions"][form][mode] = dict(corrected_contact_log_odds=odds,label=y,correct=y==st["expected"],
                                                      order_contact_log_odds=[pos,neg],same_sign_in_both_orders=pos*neg>0)
            record["states"][s] = st
        for form in ("native","text_only"):
            record["paired"][form] = {mode:all(st["decisions"][form][mode]["correct"] for st in record["states"].values())
                                      for mode in ("next","after_bos")}
        for mode in ("next","after_bos"):
            require(all(record["states"]["A"]["decisions"]["text_only"][mode][k] == record["states"]["B"]["decisions"]["text_only"][mode][k]
                           for k in ("corrected_contact_log_odds","label","order_contact_log_odds","same_sign_in_both_orders")),
                    "Identical no-structure inputs differ")
        items.append(record)
    report = dict(questions=items, option_mass_range={form:{mode:[min(mass[form,mode]),max(mass[form,mode])]
                  for mode in ("next","after_bos")} for form in ("native","text_only")},
                  correct_pairs={form:{mode:sum(r["paired"][form][mode] for r in items) for mode in ("next","after_bos")}
                                 for form in ("native","text_only")},
                  correct_states={form:{mode:sum(st["decisions"][form][mode]["correct"] for r in items for st in r["states"].values())
                                       for mode in ("next","after_bos")} for form in ("native","text_only")},
                  frozen_protocol_sha256=sha256(NEW/"choice_protocol.json"),logits_sha256=sha256(OUT/"choice_logits.jsonl"),
                  archived_tokens_reproduced=sum(r["matches"] for r in val["controls"]))
    dump(OUT/"choice_summary.json",report)
    print(report["correct_pairs"],report["correct_states"],report["option_mass_range"])


if __name__ == "__main__":
    assess()
