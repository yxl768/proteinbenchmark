"""Operational homology/Pfam components; prior pilot families always development.

An immutable split manifest is not human approval or proof of absent evolutionary
relatedness. Formal test release is explicitly gated on human and domain review.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from .io import ROOT, dump, fetch, load, read_jsonl, sha256, stamp, write_jsonl

class UnionFind:
    def __init__(self, keys): self.parents={k:k for k in keys}
    def find(self,key):
        if self.parents[key]!=key: self.parents[key]=self.find(self.parents[key])
        return self.parents[key]
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b: self.parents[max(a,b)]=min(a,b)

def annotation(entry):
    results=[]
    for state in ("A","B"):
        pdb=Path(entry[f"raw_{state}"]).stem.upper(); entity=entry[f"metadata_{state}"]["entity_id"]
        path=ROOT / "resources/rcsb_annotations" / f"{pdb}_{entity}.json"
        try:
            fetch(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb}/{entity}",path)
            body=load(path)
            results.append({"pdb":pdb,"entity":entity,"sha256":sha256(path),
                "pfam":sorted({x["annotation_id"] for x in body.get("rcsb_polymer_entity_annotation",[]) if x.get("type")=="Pfam"}),
                "reference_ids":body.get("rcsb_polymer_entity_container_identifiers",{}).get("reference_sequence_identifiers",[]),
                "status":"retrieved"})
        except Exception as error:
            results.append({"pdb":pdb,"entity":entity,"status":"failed","error":str(error)})
    return results

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--candidate-root",type=Path)
    parser.add_argument("--output",type=Path,default=ROOT/"splits/pilot_family_v1")
    parser.add_argument("--mmseqs",type=Path,default=ROOT/"resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat")
    parser.add_argument("--annotations",action="store_true")
    args=parser.parse_args()
    output=args.output.resolve()
    if (output/"split.lock.json").exists(): raise SystemExit("Split manifest already frozen; use a new version")
    roots=[ROOT]
    if args.candidate_root:
        candidate=args.candidate_root.resolve()
        if not (candidate/"runs/pilot_v1/dataset.lock.json").exists(): raise SystemExit("Candidate building incomplete; do not freeze a live pool")
        roots.append(candidate)
    samples=[]
    nodes={}
    for root in roots:
        for entry in read_jsonl(root/"data_manifest/pilot_manifest.jsonl"):
            pair=load(root/"structures/normalized"/(entry["pair_id"]+".json"))
            key=entry["sequence_group_id"]
            if hashlib.sha256(pair["sequence"].encode()).hexdigest()!=key: raise ValueError("Sequence fingerprint mismatch")
            nodes[key]=pair["sequence"]
            samples.append({"sequence_group_id":key,"pair_id":entry["pair_id"],"dataset_root":root.relative_to(ROOT).as_posix(),
                "is_pilot":root==ROOT,"source":entry["source"],"source_group":entry["source_group"],
                "pdb_ids":sorted({Path(entry[f"raw_{s}"]).stem for s in ("A","B")}),"entry":entry})
    output.mkdir(parents=True,exist_ok=True)
    fasta=output/"sequences.fasta"
    fasta.write_text("".join(f">{key}\n{seq}\n" for key,seq in sorted(nodes.items())),encoding="ascii")
    mmseqs=args.mmseqs.resolve()
    version=subprocess.check_output([str(mmseqs),"version"],text=True).strip()
    alignment_path=output/"all_vs_all.tsv"
    command=[str(mmseqs),"easy-search",str(fasta),str(fasta),str(alignment_path),str(output/"mmseqs_tmp"),
        "--min-seq-id","0.3","-s","7.5","-e","0.001","-c","0","--max-seqs","100000","--threads","4",
        "--format-output","query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue"]
    with (output/"mmseqs.log").open("w",encoding="utf-8") as stream:
        subprocess.run(command,check=True,stdout=stream,stderr=subprocess.STDOUT)
    union=UnionFind(nodes); edges=[]
    for line in alignment_path.read_text().splitlines():
        a,b,pid,length,qcov,tcov,qlen,tlen,evalue=line.split("\t")
        if a==b: continue
        pid=float(pid)/100; length=int(length); qcov=float(qcov); tcov=float(tcov)
        global_match=pid>=.30 and min(qcov,tcov)>=.80
        # Conservative domain overlap: merge rather than permit a cross-split local homolog.
        local_domain=pid>=.40 and length>=80
        if global_match or local_domain:
            union.union(a,b)
            edges.append({"a":a,"b":b,"reason":"bidirectional_coverage_80_identity_30" if global_match else "local_domain_identity_40_length_80",
                          "identity":pid,"alignment_length":length,"qcov":qcov,"tcov":tcov,"evalue":float(evalue)})
    for field in ("source_group","pdb_ids"):
        owners={}
        for sample in samples:
            values=[sample["source"]+":"+str(sample[field])] if field=="source_group" else sample[field]
            for value in values:
                key=sample["sequence_group_id"]
                if value in owners:
                    union.union(key,owners[value]); edges.append({"a":key,"b":owners[value],"reason":field,"value":value})
                else: owners[value]=key
    annotations={}
    if args.annotations:
        # Deduplicate requests by exact sequence before modest parallel public-data reads.
        representatives={sample["sequence_group_id"]:sample["entry"] for sample in samples}
        with ThreadPoolExecutor(max_workers=3) as executor:
            for key, result in zip(representatives,executor.map(annotation,representatives.values())): annotations[key]=result
        owners={}
        for key, records in annotations.items():
            for pfam in sorted({p for record in records for p in record.get("pfam",[])}):
                if pfam in owners:
                    union.union(key,owners[pfam]); edges.append({"a":key,"b":owners[pfam],"reason":"shared_Pfam","annotation_id":pfam})
                else: owners[pfam]=key
    components=defaultdict(list)
    for key in nodes: components[union.find(key)].append(key)
    pilot_groups={union.find(s["sequence_group_id"]) for s in samples if s["is_pilot"]}
    eligible=sorted(set(components)-pilot_groups)
    random.Random(20261008).shuffle(eligible)
    # Reserve a large unseen holdout; counts are measured, not promised.
    assignment={family:"development" for family in pilot_groups}
    n_test=int(len(eligible)*.8); n_train=int(len(eligible)*.1)
    for index,family in enumerate(eligible): assignment[family]="test_candidate" if index<n_test else ("train" if index<n_test+n_train else "development")
    records=[]
    for sample in samples:
        family=union.find(sample["sequence_group_id"])
        records.append({k:v for k,v in sample.items() if k!="entry"} | {"family_component_id":family,"split":assignment[family]})
    # A component, PDB accession, or qualifying alignment must never cross split boundaries.
    seq_split={key:assignment[union.find(key)] for key in nodes}
    assert all(seq_split[edge["a"]]==seq_split[edge["b"]] for edge in edges)
    write_jsonl(output/"split_manifest.jsonl",records)
    write_jsonl(output/"homology_edges.jsonl",edges)
    dump(output/"annotations.json",annotations)
    summary={"created_at_utc":stamp(),"mmseqs_version":version,"command":command,"sequences":len(nodes),"family_components":len(components),
        "pilot_components_forced_development":len(pilot_groups),"pairs_by_split":dict(Counter(r["split"] for r in records)),
        "components_by_split":dict(Counter(assignment.values())),"alignment_edges":len(edges),"all_cross_split_edge_checks_pass":True,
        "annotation_failures":sum(x["status"]=="failed" for rows in annotations.values() for x in rows),
        "domain_annotation_status":"Pfam supplemented, further structural-domain review pending" if args.annotations else "not fetched; domain review pending",
        "human_review_status":"pending","formal_test_release_status":"NOT_APPROVED; candidate partition only",
        "limitations":"Operational homology/Pfam groups are conservative; not proof of zero remote evolutionary relatedness; no model scores used for partitioning"}
    dump(output/"summary.json",summary)
    dump(output/"split.lock.json",{"created_at_utc":stamp(),"status":"immutable_candidate_partition_not_formal_test_approval",
        "files":{p.name:sha256(p) for p in (fasta,alignment_path,output/"split_manifest.jsonl",output/"homology_edges.jsonl",output/"annotations.json",output/"summary.json")}})
    print(json.dumps(summary,indent=2))

if __name__ == "__main__": main()
