"""Replay the published anonymous prompts, independent of both CIF parsers and the model."""
import json
from collections import defaultdict

import numpy as np

from conformation_grounding.io import dump, load, read_jsonl, sha256
from evaluation.original_task_packet_20261110 import DIR, RESULT


def measure(task, positions, atoms, rotation, translation, exchange_chains=False):
    def point(v):
        return np.asarray(v, dtype=float) @ rotation + translation
    if task == "gate":
        left, right = [np.mean([point(atoms[str(i)]) for i in group], axis=0) for group in positions]
        return float(np.linalg.norm(left - right))
    x, y = ("Y", "X") if exchange_chains else ("X", "Y")
    i, j = map(str, positions)
    return min(float(np.linalg.norm(point(atoms[x][a])-point(atoms[y][b])))
               for a, b in [(i, j), (j, i)])


def main():
    lock = load(DIR/"packet.lock.json")
    requests = DIR/"requests.jsonl"
    assert sha256(requests) == lock["requests_sha256"]
    rng = np.random.default_rng(20261110)
    by_q = defaultdict(dict)
    for r in read_jsonl(requests):
        if r["task"] in ("gate", "interface"):
            by_q[r["question_id"]][r["role"]] = r["prompt"]
    out = {"requests_sha256": lock["requests_sha256"], "se3_seed": 20261110, "tasks": {}}
    for task in ("gate", "interface"):
        path = RESULT/task/"questions_private.jsonl"
        assert sha256(path) == lock["sources"][task+"_private"]
        questions = read_jsonl(path)
        errs, transformed = [], []
        for q in questions:
            prompts = by_q[q["question_id"]]
            assert set(prompts) == {"A", "B", "dual", "swapped", "sequence"}
            assert "C-alpha coordinates:" not in prompts["sequence"]
            atoms = {s:json.loads(prompts[s].split("C-alpha coordinates: ",1)[1])
                     for s in ("A","B","dual","swapped")}
            assert atoms["dual"] == {"A": atoms["A"], "B": atoms["B"]}
            assert atoms["swapped"] == {"A": atoms["B"], "B": atoms["A"]}
            for s in ("A","B"):
                baseline = measure(task,q["positions"],atoms[s],np.eye(3),np.zeros(3))
                errs.append(abs(baseline - q["distances"][s]))
                R, _ = np.linalg.qr(rng.normal(size=(3,3)))
                if np.linalg.det(R) < 0:
                    R[:,0] *= -1
                offset = rng.normal(0,50,3)
                alternate = measure(task,q["positions"],atoms[s],R,offset,exchange_chains=True)
                transformed.append(abs(alternate-baseline))
        assert max(errs) < 0.0003 and max(transformed) < 1e-10
        out["tasks"][task] = dict(question_pairs=len(questions),single_states=len(errs),
            verified_request_rows=5*len(questions),max_distance_rounding_A=max(errs),
            max_se3_or_symmetric_chain_exchange_error_A=max(transformed),
            every_swapped_prompt_exactly_reverses_the_two_states=True)
    dump(RESULT/"coordinate_replay.json",out)
    print(json.dumps(out,ensure_ascii=False))


if __name__ == "__main__":
    main()
