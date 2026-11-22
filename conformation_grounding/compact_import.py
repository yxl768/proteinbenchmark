"""Verify and import prediction-only exports; original raw text stays remote."""
import argparse
from pathlib import Path
from .compact_export import digest
from .io import ROOT,dump,load,read_jsonl,sha256,write_jsonl

def import_package(package_path, request_path=None):
    package=load(package_path)
    if package["schema"]!="prediction_export_v1_not_raw_jsonl": raise ValueError("Unknown export schema")
    config=dict(package["config_without_ids"])
    if request_path is None:
        if config.get("request_set"):
            lock=load(ROOT/config["request_set"]); request_path=ROOT/lock["requests_path"]
        else: request_path=ROOT/"questions/pilot_requests.jsonl"
    if sha256(request_path)!=config["requests_sha256"]: raise ValueError("Request file hash mismatch")
    requests=read_jsonl(request_path)
    if config["variants"]!="all": requests=[r for r in requests if r["variant"] in config["variants"].split(",")]
    if config.get("max_questions"):
        import random
        ids=sorted({r["question_id"] for r in requests});random.Random(config["seed"]).shuffle(ids)
        requests=[r for r in requests if r["question_id"] in set(ids[:config["max_questions"]])]
    ids=[r["request_id"] for r in requests]
    if digest(ids)!=package["request_ids_order_sha256"]: raise ValueError("Response routing mismatch")
    if digest([r["prompt_sha256"] for r in requests])!=package["prompt_hashes_order_sha256"]: raise ValueError("Prompt hash order mismatch")
    if len(requests)!=len(package["records"]): raise ValueError("Incomplete export")
    predictions=[]
    for item in package["predictions"]:
        if isinstance(item,list):
            ref,answer,distance,confidence,abstain=item
            predictions.append({"answer":answer,"evidence":{"atom_pair":package["references"][ref],"distance_angstrom":distance},"confidence":confidence,"abstain":abstain})
        else: predictions.append(item)
    ordered=[predictions[r[0]] for r in package["records"]]
    if digest(ordered)!=package["predictions_order_sha256"]: raise ValueError("Prediction semantic checksum mismatch")
    directory=ROOT/"runs/pilot_v1"/config["name"]
    destination=directory/"responses.jsonl"
    if destination.exists(): raise ValueError("Refuse to overwrite existing response records")
    config["selected_request_ids"]=ids
    rows=[]
    for request,item,prediction in zip(requests,package["records"],ordered):
        _,milliseconds,input_tokens,output_tokens,error=item
        rows.append({"request_id":request["request_id"],"prompt_sha256":request["prompt_sha256"],"prediction":prediction,
            "usage":{"input_tokens":input_tokens or 0,"output_tokens":output_tokens or 0},
            "elapsed_seconds":milliseconds/1000,"error":error,"record_provenance":"lossless prediction export; raw text and per-call timestamps retained in remote original"})
    write_jsonl(destination,rows)
    dump(directory/"run_config.json",config)
    dump(directory/"runtime.json",package["source_runtime"])
    dump(directory/"completion.remote_original.json",package["source_completion"])
    dump(directory/"response_export.source.json",{"schema":package["schema"],"export_sha256":sha256(package_path),
        "local_prediction_records_sha256":sha256(destination),"remote_raw_responses_sha256":package["raw_response_sha256"],
        "remote_raw_bytes":package["raw_bytes"],"predictions_order_sha256":package["predictions_order_sha256"],
        "raw_elapsed_seconds":package["raw_elapsed_seconds"],"omitted":package["omitted"],"request_routing_and_prompt_hashes_verified":True})
    print("Imported",len(rows),"lossless predictions; raw model text NOT imported.")
    return directory

def main():
    p=argparse.ArgumentParser();p.add_argument("package",type=Path);a=p.parse_args();import_package(a.package)
if __name__=="__main__":main()
