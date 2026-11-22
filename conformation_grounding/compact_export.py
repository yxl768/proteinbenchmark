"""Lossless prediction export for UIs that cannot download large raw JSONL.

Raw model text remains in the original remote JSONL. This explicitly labelled
derivative is NOT claimed to be a byte-identical raw response file.
"""
import argparse
import hashlib
import json
from pathlib import Path
from .io import dump, load, read_jsonl, sha256, stamp

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()

def export(directory):
    config=load(directory/"run_config.json"); rows=read_jsonl(directory/"responses.jsonl")
    if len(rows)!=len(config["selected_request_ids"]): raise ValueError("Export only a complete selected run")
    if [r["request_id"] for r in rows]!=config["selected_request_ids"]: raise ValueError("Unexpected response ordering")
    references=[]; predictions=[]; records=[]
    for row in rows:
        p=row.get("prediction")
        if isinstance(p,dict) and set(p)=={"answer","evidence","confidence","abstain"} and isinstance(p["evidence"],dict) and set(p["evidence"])=={"atom_pair","distance_angstrom"}:
            atoms=p["evidence"]["atom_pair"]
            if atoms not in references: references.append(atoms)
            pred=[references.index(atoms),p["answer"],p["evidence"]["distance_angstrom"],p["confidence"],p["abstain"]]
        else: pred=p
        if pred not in predictions: predictions.append(pred)
        usage=row.get("usage",{})
        records.append([predictions.index(pred),round(row.get("elapsed_seconds",0)*1000),usage.get("input_tokens"),usage.get("output_tokens"),row.get("error")])
    package={"schema":"prediction_export_v1_not_raw_jsonl","created_at_utc":stamp(),
        "raw_response_sha256":sha256(directory/"responses.jsonl"),"raw_bytes":(directory/"responses.jsonl").stat().st_size,
        "request_ids_order_sha256":digest([r["request_id"] for r in rows]),
        "prompt_hashes_order_sha256":digest([r["prompt_sha256"] for r in rows]),
        "predictions_order_sha256":digest([r.get("prediction") for r in rows]),
        "raw_elapsed_seconds":sum(r.get("elapsed_seconds",0) for r in rows),
        "config_without_ids":{k:v for k,v in config.items() if k!="selected_request_ids"},
        "references":references,"predictions":predictions,"records":records,
        "record_fields":["prediction_table_index","elapsed_milliseconds_rounded","input_tokens","output_tokens","error"],
        "omitted":"raw_response text, individual completed timestamps and individual GPU peaks retained in remote original; latency rounded to milliseconds",
        "source_runtime":load(directory/"runtime.json"),"source_completion":load(directory/"completion.json")}
    # Keep this file compact enough to transfer via file-preview clipboard.
    target=directory/"prediction_export.json"
    target.write_text(json.dumps(package,separators=(",",":"),ensure_ascii=False)+"\n",encoding="utf-8")
    print(target, target.stat().st_size, "bytes",sha256(target))

def main():
    parser=argparse.ArgumentParser();parser.add_argument("directory",type=Path);args=parser.parse_args();export(args.directory)
if __name__=="__main__":main()
