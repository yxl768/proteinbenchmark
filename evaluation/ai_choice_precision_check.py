"""Repeat conditional inference with four CPU threads and check stability of the small order-corrected log odds."""
from itertools import product
from unittest.mock import patch

import torch

from conformation_grounding.io import dump, load, sha256
from evaluation import ai_prot2chat_choice as inference
from evaluation import ai_score_choice as scoring
from evaluation.offline_representation import require


def main():
    root = inference.OUT
    secondary = root/"choice_threads4"
    secondary.mkdir(exist_ok=True)
    actual_set_threads = torch.set_num_threads
    def set_four(requested):
        require(requested == 6, "Primary implementation changed its CPU thread setting")
        actual_set_threads(4)
    with patch.object(inference, "OUT", secondary), patch.object(torch, "set_num_threads", set_four), torch.inference_mode():
        inference.main()
    with patch.object(scoring, "OUT", secondary):
        scoring.assess()
    primary = load(root/"choice_summary.json")
    repeat = load(secondary/"choice_summary.json")
    deltas = []
    for first,second in zip(primary["questions"],repeat["questions"],strict=True):
        require(first["question_id"]==second["question_id"], "Unmatched repeated choice")
        for s,form,mode in product(("A","B"),("native","text_only"),("next","after_bos")):
            old = first["states"][s]["decisions"][form][mode]
            new = second["states"][s]["decisions"][form][mode]
            deltas.append(dict(question_id=first["question_id"],state=s,form=form,position=mode,
                     primary=old["corrected_contact_log_odds"],repeat=new["corrected_contact_log_odds"],
                     label_changed=old["label"]!=new["label"]))
    require(load(secondary/"choice_validation.json")["cpu_threads"]==4, "Wrong repeated CPU thread count")
    changes=sum(r["label_changed"] for r in deltas)
    dump(root/"choice_precision.json",dict(threads=[6,4],matched_decisions=len(deltas),changed=changes,
         max_absolute_log_odds_difference=max(abs(r["repeat"]-r["primary"]) for r in deltas),
         repeat_greedy_control_matches=repeat["archived_tokens_reproduced"],repeat_summary_sha256=sha256(secondary/"choice_summary.json"),
         code_sha256=sha256(__file__),recomparisons=deltas))
    print("CPU-thread comparison",changes,"changed decisions of",len(deltas),flush=True)


if __name__ == "__main__":
    main()
