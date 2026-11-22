"""Freeze development-only E6 training inputs and a small genuine-gradient profile packet."""
import hashlib
import json
from collections import Counter,defaultdict
from zipfile import ZipFile,ZIP_DEFLATED

from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from conformation_grounding.prompts import parse_payload

EXP=ROOT/"experiments/e6_adapter_20261110"


def digest(x):return hashlib.sha256(x.encode()).hexdigest()


def main():
    samples=read_jsonl(ROOT/"experiments/offline_representation_20261105/samples_private.jsonl")
    blocks=sorted({r["block_id"] for r in samples},key=digest)
    validation=set(blocks[:3]);assert len(blocks)==15
    requests={r["request_id"]:r for r in read_jsonl(ROOT/"experiments/paper_core_v2_20261026/contact_requests.jsonl")
              if r["pool"]=="main_development" and r["condition"]=="coordinates"}
    targets={(r["question_id"],r["state"]):r for r in read_jsonl(ROOT/"experiments/paper_core_v2_20261026/contact_targets_evaluator_only.jsonl")
             if r["pool"]=="main_development" and r["condition"]=="coordinates"}
    grouped=defaultdict(dict)
    for r in samples:grouped[r["question_id"]][r["state"]]=r
    rows=[]
    for qid,states in sorted(grouped.items()):
        assert set(states)=={"A","B"};s=states["A"]
        visible={};truth={}
        for side,r in states.items():
            t=targets[qid,side];payload=parse_payload(requests[t["request_id"]]["prompt"])
            visible[side]=dict(query_atoms=payload["query_atoms"],
                coordinates={a:payload["coordinates"][a] for a in payload["query_atoms"]},
                frozen_ESM3_query_tokens=r["cached_esm3_tokens"])
            truth[side]=dict(answer=t["answer"],distance=round(t["distance_angstrom"],4))
        rows.append(dict(question_id=qid,pair_id=s["pair_id"],block=s["block_id"],
                         split="validation" if s["block_id"] in validation else "train",input=visible,
                         targets=truth,change=s["change"]))
    protocol=dict(status="data_frozen_training_not_started",date="2026-11-10",
      model="Qwen3.5-9B",base_revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",structure_encoder="Frozen ESM3 query-residue tokens plus explicit local CA coordinates",
      arms=["single_state","paired","paired_plus_invariance","paired_plus_evidence"],seeds=[7,17,27],
      adaptation="Train rank-8 alpha-16 LoRA on q_proj/v_proj/in_proj_qkv/in_proj_z in the final four language layers; all original model and structure-encoder weights fixed. This is new task training, not the published Fold2Reason adapter.",
      training_groups=[b for b in blocks if b not in validation],validation_groups=sorted(validation),
      selection="Original development pool only; split conservative blocks using SHA-256 order, first three for validation. No heldout samples enter this packet.",
      proposed_training_budget="64 optimizer updates per seed and arm; match independent paired facts and optimizer updates. Final batch/accumulation, token matching and regularizer weights must be frozen after hardware profiling and before training.",
      evaluation="Evaluate the common frozen 64-question/32-group heldout diagnostic, all three seeds and unchanged base. Add common single-state and paired-format evaluation; original full 2006-question main results remain separate.",
      profile="Two development-only evidence-supervised optimizer steps to measure actual gradient path, memory and runtime. Profile weights discarded; all final arms restart from the same original checkpoint and corresponding seed. Not counted as E6 arm completion.")
    if (EXP/"protocol.json").exists():assert load(EXP/"protocol.json")==protocol
    else:dump(EXP/"protocol.json",protocol)
    write_jsonl(EXP/"development_pairs_private.jsonl",rows)
    prof=[]
    for r in sorted((r for r in rows if r["split"]=="train"),key=lambda r:digest(r["question_id"]))[:2]:
        prompt=('Given two states of one sequence, a contact means query CA distance <8 angstrom. '
                'Return JSON with answer_A, answer_B (contact/no_contact), change (gained/lost/retained/absent), '
                'distance_A and distance_B. ESM3 query tokens are frozen structure-encoder codes, not state labels. Data: '+json.dumps(r["input"],separators=(",",":")))
        target=dict(answer_A=r["targets"]["A"]["answer"],answer_B=r["targets"]["B"]["answer"],change=r["change"],
                    distance_A=r["targets"]["A"]["distance"],distance_B=r["targets"]["B"]["distance"])
        prof.append(dict(question_id=r["question_id"],block=r["block"],prompt=prompt,target=json.dumps(target,separators=(",",":"))))
    dump(EXP/"profile_samples.json",prof)
    lock=dict(samples_sha256=sha256(EXP/"profile_samples.json"),runner_sha256=sha256(ROOT/"cluster/e6_profile_20261110.py"),
              base_revision=protocol["base_revision"],development_sha256=sha256(EXP/"development_pairs_private.jsonl"))
    dump(EXP/"profile.lock.json",lock)
    with ZipFile(ROOT/"deliverables/e6_profile_20261110.zip","w",ZIP_DEFLATED) as z:
        for p,n in ((EXP/"profile_samples.json","samples.json"),(EXP/"profile.lock.json","packet.lock.json"),
                    (ROOT/"cluster/e6_profile_20261110.py","runner.py"),
                    (ROOT/"deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json","base.lock.json")):
            z.write(p,n)
    dump(EXP/"data_summary.json",dict(pairs=len({r["pair_id"] for r in rows}),questions=len(rows),
        question_split=dict(Counter(r["split"] for r in rows)),groups=15,training_groups=12,validation_groups=3,
        heldout_training_examples=0,actual_training_arms_completed=0))
    print(load(EXP/"data_summary.json"))


if __name__=="__main__":main()
