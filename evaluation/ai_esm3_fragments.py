"""Select heldout segments without reconstruction results, then run the official ESM3 structure round trip."""
import argparse
from collections import defaultdict
import hashlib
from itertools import groupby
from pathlib import Path
import time

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl
from evaluation.current_esm3_reconstruction import models
from evaluation.heldout_representations_20261106 import backbones, pair_key
from evaluation.offline_representation import RELEASE, require, verify_files


DESIGN = ROOT / "experiments/ai_followup_20261109/protocol.json"
OUT = DESIGN.parent / "fragments"
BOUNDARY = ROOT / "experiments/local_completion_20261108/boundary"
ORIGINAL = ROOT / "experiments/heldout_representations_20261106"
FULL = ROOT / "experiments/local_followup_20261107/esm3_reconstruction"


def visible_queries():
    queries = defaultdict(list)
    for name, path in (("boundary", BOUNDARY/"questions_private.jsonl"), ("original", ORIGINAL/"heldout_inputs.jsonl")):
        for row in read_jsonl(path):
            if row.get("pool", "main_heldout") == "main_heldout" and row.get("state", "A") == "A":
                queries[row["pair_id"]].append((name, row["question_id"], row["positions"]))
    return queries


def center(start, end, length):
    left = start + (end - start + 1 - length) // 2
    return left, left + length - 1


def choose_span(arrays, cohort):
    common = np.isfinite(arrays["A"]).all((1, 2)) & np.isfinite(arrays["B"]).all((1, 2))
    if cohort == "anchor":
        require(common.all(), "Previously complete chain is no longer complete")
        length = len(common)
        return center(1, length, min(length, 256, max(64, length // 2)))
    spans = []
    for good, positions in groupby(enumerate(common, 1), key=lambda p: p[1]):
        if good:
            first = last = next(positions)[0]
            for last, _ in positions:
                pass
            spans.append((first, last))
    if spans:
        first, last = max(spans, key=lambda span: span[1] - span[0])
        length = last - first + 1
        if length >= 64:
            return center(first, last, min(256, length))
    return None


def source_fingerprints():
    return {str(p.relative_to(ROOT).as_posix()): sha256(p) for p in (
        DESIGN, Path(__file__), BOUNDARY/"selection.lock.json", ORIGINAL/"inputs.lock.json",
        FULL/"encoding.lock.json", RELEASE/"contact/manifest.jsonl", ROOT/"evaluation/current_esm3_reconstruction.py",
        ROOT/"evaluation/heldout_representations_20261106.py", ROOT/"conformation_grounding/esm_encoder_probe.py")}


def select(out):
    sources = source_fingerprints()
    lock = out/"selection.lock.json"
    if lock.exists():
        verify_files(out, lock.name)
        require(load(lock)["source_sha256"] == sources, "Selection sources changed")
        return
    verify_files(BOUNDARY, "selection.lock.json")
    verify_files(ORIGINAL, "inputs.lock.json")
    require(sha256(FULL/"eligibility.jsonl") == load(FULL/"encoding.lock.json")["files"]["eligibility.jsonl"],
            "Original ESM3 cohort changed")
    manifest = {r["pair_id"]: r for r in read_jsonl(RELEASE/"contact/manifest.jsonl")}
    blocks = {r["pair_id"]: r["block_id"] for r in read_jsonl(BOUNDARY/"pair_sources.jsonl") if r["pool"] == "main_heldout"}
    anchors = sorted(r["pair_id"] for r in read_jsonl(FULL/"eligibility.jsonl")
                     if r["reason"] == "eligible" and r["pool"] == "main_heldout")
    used = {blocks[pid] for pid in anchors}
    require(len(anchors) == 16 and len(used) == 12, "Unexpected full-chain cohort")
    candidates = sorted((pid for pid in blocks if blocks[pid] not in used),
                        key=lambda pid: hashlib.sha256(("esm3-fragment-20261109/"+pid).encode()).digest())
    queries = visible_queries()
    screened, admitted = [], []
    for cohort, ids in (("anchor", anchors), ("expansion", candidates)):
        count = 0
        for pid in ids:
            if cohort == "expansion" and blocks[pid] in used:
                continue
            pair = manifest[pid]
            span = choose_span(backbones(pair), cohort)
            item = dict(cohort=cohort, pair_id=pid, block_id=blocks[pid], length=len(pair["sequence"]), span=span,
                        raw_sha256={s: pair["raw_states"][s]["sha256"] for s in ("A", "B")})
            included = {kind: sorted(qid for typ, qid, pos in queries[pid]
                                     if typ == kind and span and span[0] <= min(pos) <= max(pos) <= span[1])
                        for kind in ("boundary", "original")}
            accept = cohort == "anchor" or bool(included["boundary"])
            screened.append(dict(item, accepted=accept, question_counts={k: len(v) for k,v in included.items()}))
            if accept:
                admitted.append(dict(item, question_ids=included))
                used.add(blocks[pid])
                count += 1
                if count == 16:
                    break
        require(count == 16, "Fewer than 16 selected pairs in "+cohort)
    write_jsonl(out/"selection.jsonl", admitted)
    write_jsonl(out/"screening.jsonl", screened)
    dump(lock, {"locked_at_utc": stamp(), "source_sha256": sources,
                "files": {n:sha256(out/n) for n in ("selection.jsonl","screening.jsonl")}})
    print("Locked 16 anchor and 16 expansion pairs before loading ESM3", flush=True)


def run(out):
    import torch
    from esm.utils.constants.esm3 import VQVAE_SPECIAL_TOKENS

    start = time.perf_counter()
    select(out)
    enc = load(ROOT/"resources/esm3_encoder/staging.json")
    dec = load(ROOT/"resources/esm3_decoder/staging.json")["files"][0]
    for assets in (enc, dec):
        with (ROOT/assets["path"]).open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == assets["sha256"], "ESM3 weight mismatch")
    inputs = dict(selection=sha256(out/"selection.lock.json"), encoder=enc["sha256"], decoder=dec["sha256"],
                  torch=str(torch.__version__), numpy=str(np.__version__))
    if (out/"run.lock.json").exists():
        verify_files(out, "run.lock.json")
        require(load(out/"run.lock.json")["inputs"] == inputs, "Fragment inference provenance changed")
        return
    torch.set_num_threads(4)
    torch.manual_seed(20261008)
    encoder, decoder = models(ROOT/enc["path"], ROOT/dec["path"])
    manifest = {r["pair_id"]: r for r in read_jsonl(RELEASE/"contact/manifest.jsonl")}
    shards = out/"pairs"
    shards.mkdir(exist_ok=True)
    receipts = []
    for idx, row in enumerate(read_jsonl(out/"selection.jsonl"), 1):
        pid = row["pair_id"]
        data = shards/(pair_key(pid)+".npz")
        record = data.with_suffix(".json")
        if record.exists():
            r = load(record)
            require(r["pair_id"] == pid and r["inputs"] == inputs and r["sha256"] == sha256(data), "Fragment shard changed")
        else:
            arrays = backbones(manifest[pid])
            lo, hi = row["span"]
            saved = {}
            shard_start = time.perf_counter()
            with torch.inference_mode():
                for state, whole in arrays.items():
                    xyz = np.ascontiguousarray(whole[lo-1:hi])
                    require(np.isfinite(xyz).all() and len(xyz) == hi-lo+1, "Invalid fragment")
                    _, ids = encoder.encode(torch.from_numpy(xyz[None]))
                    special = VQVAE_SPECIAL_TOKENS
                    wrapped = torch.cat((ids.new_tensor([[special["BOS"]]]), ids, ids.new_tensor([[special["EOS"]]])), dim=1)
                    bb = decoder.decode(wrapped)["bb_pred"][0,1:-1].numpy().copy()
                    require(bb.shape == xyz.shape and np.isfinite(bb).all(), "Invalid reconstruction")
                    saved["tokens_"+state] = ids[0].numpy().copy()
                    saved["decoded_"+state] = bb
            tmp = data.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **saved)
            tmp.replace(data)
            r = dict(pair_id=pid, span=row["span"], inputs=inputs, sha256=sha256(data), seconds=time.perf_counter()-shard_start,
                     encoder_forwards=2, decoder_forwards=2)
            dump(record, r)
        receipts.append(r)
        print(f'{idx}/32 {row["cohort"]} {pid} ({row["span"]})', flush=True)
    files = {p.relative_to(out).as_posix():sha256(p) for p in sorted(shards.iterdir()) if p.suffix in (".npz",".json")}
    dump(out/"run.lock.json", {"inputs":inputs, "files":files, "pairs":len(receipts),
         "encoder_forwards":sum(r["encoder_forwards"] for r in receipts), "decoder_forwards":sum(r["decoder_forwards"] for r in receipts),
         "elapsed_seconds_this_invocation":time.perf_counter()-start, "cpu_threads":4, "device":"cpu", "upload_bytes":0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    run(parser.parse_args().output)
