"""Score four-task responses using the archived task-specific graders."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frozen import bsa, composition, contact, distance
from frozen.parse import extract_json


def jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def grade(record, raw, failed):
    failure = ("technical_failure", False, False)
    if failed or not isinstance(raw, str):
        return failure
    task = record["task"]
    request = record["answer_record"]["request"]
    if task == "T1" or "expected" in request:
        try:
            answer = extract_json(raw)
        except (TypeError, ValueError):
            return failure
        if task == "T1":
            grades = contact.score(answer, request, .5)
            valid, abstain = not grades["technical_failure"], grades["abstain"]
            correct, complete = grades["correct"], grades["evidence_correct"]
        else:
            grades = composition.assess(answer, request["expected"], request["task"])
            valid, abstain = grades["schema_valid"], valid_abstention(answer)
            correct, complete = grades["labels_correct"], grades["complete_correct"]
    elif task == "T2":
        grades = distance.score(request["target"], {"raw_response": raw})
        valid, abstain = grades["schema_valid"], grades["parsed"].get("change") == "insufficient_evidence"
        correct, complete = grades["change_correct"], grades["complete_correct"]
    elif task == "T4":
        grades = bsa.grade(raw, request["target"])
        valid, abstain = grades["schema_valid"], grades["parsed"].get("answer") == "insufficient"
        correct, complete = grades["answer_correct"], grades["complete_correct"]
    else:
        raise ValueError(f"Unrecognized evaluation target: {record['request_id']}")
    if not valid:
        return failure
    if abstain:
        return "abstention", False, False
    return "valid_answer", bool(correct), bool(complete)


def valid_abstention(answer):
    return isinstance(answer, dict) and answer.get("abstain") is True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--responses", required=True, type=Path)
    args = parser.parse_args()
    labels = {row["request_id"]: row for row in jsonl(args.labels)}
    seen = set()
    results = defaultdict(list)
    for response in jsonl(args.responses):
        request_id = response.get("request_id") or response["id"]
        model = response.get("model", "submitted_model")
        target = labels[request_id]
        key = (model, request_id)
        if key in seen or response.get("prompt_sha256", target["prompt_sha256"]) != target["prompt_sha256"]:
            raise ValueError(f"Duplicate response or prompt hash mismatch: {key}")
        seen.add(key)
        grade_result = grade(target, response.get("raw_response"),
                             response.get("error") or response.get("finish_reason") == "length")
        results[model, target["task"], target["track"], target["question_id"]].append(grade_result)
    if not results:
        parser.error("No responses")

    totals = defaultdict(Counter)
    for (model, task, track, _), outcomes in results.items():
        report = totals[model, task, track]
        report["questions_submitted"] += 1
        if len(outcomes) != (2 if task == "T1" else 1):
            report["missing_response"] += 1
            continue
        statuses, labels_correct, complete = zip(*outcomes)
        status = next(s for s in ("technical_failure", "abstention", "valid_answer") if s in statuses)
        report[status] += 1
        report["label_correct"] += all(labels_correct)
        report["complete_correct"] += all(complete)
    print(json.dumps([
        dict(model=model, task=task, track=track, **counts)
        for (model, task, track), counts in sorted(totals.items())
    ], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
