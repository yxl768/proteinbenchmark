"""Run the fixed two-state centroid-distance workflow on a frozen T2 prompt."""

import argparse
import json
import math
from pathlib import Path


def measure(data, side):
    state = data[side]
    witness = state["query_patches"]
    points = [
        tuple(math.fsum(state["coordinates"][atom][i] for atom in patch) / len(patch) for i in range(3))
        for patch in witness
    ]
    return {"state": side, "distance": math.dist(*points), "witness": witness}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", help="C-track request ID for a T2 question")
    args = parser.parse_args()
    questions = Path(__file__).resolve().parents[2] / "questions/20261230/C.jsonl"
    with questions.open(encoding="utf-8") as stream:
        request = next((row for row in map(json.loads, stream) if row["id"] == args.id), None)
    if request is None or " Data: " not in request["prompt"]:
        parser.error("Expected a T2 coordinate request ID")
    data = json.loads(request["prompt"].split(" Data: ", 1)[1])
    a, b = (measure(data, side) for side in "AB")
    delta = b["distance"] - a["distance"]
    change = "stable"
    if delta > 0.5:
        change = "increased"
    elif delta < -0.5:
        change = "decreased"
    print(json.dumps({
        "request_id": args.id,
        "raw_response": json.dumps({
            "distance_A": a["distance"],
            "distance_B": b["distance"],
            "delta": delta,
            "change": change,
            "witness_A": a["witness"],
            "witness_B": b["witness"],
        }),
    }))


if __name__ == "__main__":
    main()
