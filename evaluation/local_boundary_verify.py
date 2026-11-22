"""Independently check the added C-alpha labels and export answer-free model inputs."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from conformation_grounding.geometry import column
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.prompts import format_prompt, parse_payload
from evaluation.offline_representation import RELEASE, require, verify_files

DATA = ROOT/"experiments/local_completion_20261108/boundary"
REVIEW = ROOT/"review/local_completion_20261108"
PACK = ROOT/"deliverables/boundary_inputs_20261108.zip"


def job(arg):
    raw, sequence, needed = arg
    path = RELEASE/raw["path"]
    require(sha256(path)==raw["sha256"], "Independent source hash mismatch")
    doc = MMCIF2Dict(str(path))
    attrs = ("label_chain", "position", "name", "residue", "alt", "model", "occ", "x", "y", "z")
    cols = ("label_asym_id","label_seq_id","label_atom_id","label_comp_id","label_alt_id","pdbx_PDB_model_num",
            "occupancy","Cartn_x","Cartn_y","Cartn_z")
    data = {k: column(doc,"_atom_site."+v) for k,v in zip(attrs,cols)}
    good, bad = {}, set()
    for i, chain in enumerate(data["label_chain"]):
        if chain!=raw["label_chain"] or data["model"][i]!="1" or data["name"][i]!="CA":
            continue
        pos = data["position"][i]
        if not pos.isdigit() or int(pos) not in needed:
            continue
        p = int(pos)
        value = [float(data[k][i]) for k in ("x","y","z")]
        if (p in good or data["alt"][i] not in (".","?") or float(data["occ"][i])!=1
                or not all(map(math.isfinite,value)) or protein_letters_3to1.get(data["residue"][i])!=sequence[p-1]):
            bad.add(p)
        good[p] = value
    dates = [date.fromisoformat(d) for kind,d in zip(column(doc,"_pdbx_audit_revision_history.data_content_type"),
             column(doc,"_pdbx_audit_revision_history.revision_date")) if kind.lower()=="structure model"]
    public = min(dates).isoformat() if dates else None
    require(public==raw["first_public_structure_date"], "Independent public release date differs")
    return {p:v for p,v in good.items() if p not in bad}


def main():
    verify_files(DATA,"selection.lock.json")
    sources = read_jsonl(DATA/"pair_sources.jsonl")
    cases = read_jsonl(DATA/"questions_private.jsonl")
    manifest = {r["pair_id"]:r for r in read_jsonl(RELEASE/"contact/manifest.jsonl")}
    current = {r["pair_id"]:set() for r in sources}
    for name in ("labels.jsonl","quarantined_labels.jsonl"):
        for r in read_jsonl(RELEASE/"contact"/name):
            if r["pair_id"] in current:
                current[r["pair_id"]].add(tuple(sorted(r["positions"])))
    by_pair = defaultdict(list)
    for r in cases:
        require(tuple(r["positions"]) not in current[r["pair_id"]], "Existing query reused")
        by_pair[r["pair_id"]].append(r)
    jobs, order = [], []
    for pair in sources:
        pid = pair["pair_id"]
        seq = manifest[pid]["sequence"]
        visible = {n for r in by_pair[pid] for p in r["positions"] for n in range(max(1,p-2),min(len(seq),p+2)+1)}
        for state in ("A","B"):
            jobs.append((pair["raw_states"][state],seq,visible))
            order.append((pid,state))
    with ProcessPoolExecutor(max_workers=4) as workers:
        atoms = dict(zip(order,workers.map(job,jobs,chunksize=2)))
    model_rows = defaultdict(list)
    routing = []
    max_abs = 0.
    for case in cases:
        pid = case["pair_id"]
        seq = manifest[pid]["sequence"]
        coords = {s:atoms[pid,s] for s in ("A","B")}
        p,q = case["positions"]
        near = sorted(n for n in coords["A"].keys() & coords["B"].keys() if min(abs(p-n),abs(q-n))<=2)
        alias = lambda n:f"chain_1:{n}:CA"
        for index,s in enumerate(("A","B")):
            independent = [coords[s][p],coords[s][q]]
            require(independent==case["coordinates"][index], "Alternate CIF parser returned different query coordinates")
            reference = math.dist(*case["coordinates"][index])
            payload = {"task":"ca_contact","sequence":seq,"query_atoms":[alias(p),alias(q)],"contact_cutoff_angstrom":8.0,
                       "coordinates":{alias(n):coords[s][n] for n in near}}
            prompt = format_prompt(payload,"single")
            passed = parse_payload(prompt)
            actual = math.dist(*(passed["coordinates"][a] for a in passed["query_atoms"]))
            max_abs = max(max_abs,abs(reference-actual))
            digest = hashlib.sha256(prompt.encode()).hexdigest()
            rid = hashlib.sha256(("boundary-v1-input/"+case["question_id"]+"/"+s).encode()).hexdigest()[:32]
            model_rows[case["pool"]].append({"request_id":rid,"prompt":prompt})
            routing.append({"request_id":rid,"question_id":case["question_id"],"state":s,"pool":case["pool"],"prompt_sha256":digest})
    require(max_abs<1e-10 and len({r["request_id"] for r in routing})==2*len(cases), "Failed prompt round trip")
    tmp = PACK.with_suffix(".tmp.zip")
    with ZipFile(tmp,"w") as bundle:
        for pool,items in sorted(model_rows.items()):
            raw = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in sorted(items,key=lambda a:a["request_id"])).encode()
            info = ZipInfo(pool+".jsonl",date_time=(2026,11,8,0,0,0))
            info.compress_type=ZIP_DEFLATED
            bundle.writestr(info,raw)
    with ZipFile(tmp) as bundle:
        require(bundle.testzip() is None and len(bundle.namelist())==2, "Invalid model-input ZIP")
    tmp.replace(PACK)
    write_jsonl(DATA/"routing_evaluator_only.jsonl",routing)
    dump(REVIEW/"boundary_coordinate_audit.json",{"parser":"Biopython MMCIF2Dict, separate from Gemmi candidate generation",
         "pair_states_checked":len(order),"distinct_raw_files":len({raw["sha256"] for raw,_,_ in jobs}),
         "dates_checked":len(order),"questions":len(cases),"verified_CA_endpoint_observations":len(cases)*4,
         "max_prompt_distance_difference_angstrom":max_abs,"old_released_or_quarantined_query_overlap":0,
         "visible_requests":{p:len(rs) for p,rs in model_rows.items()},"model_input_archive_sha256":sha256(PACK),
         "archive_bytes":PACK.stat().st_size,"routing_sha256":sha256(DATA/"routing_evaluator_only.jsonl")})
    print("Verified frozen raw coordinates, written input-only archive",PACK.stat().st_size,flush=True)


if __name__=="__main__":
    main()
