"""Strict native-interface pilot: full, unambiguous backbone and <=512 residues."""
import hashlib
from pathlib import Path
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from .geometry import column
from .io import ROOT,dump,load,read_jsonl,sha256,stamp,write_jsonl
from .prompts import SINGLE_INSTRUCTION,format_prompt

def main():
    directory=ROOT/"experiments/prot2chat_native_v1"
    if (directory/"request_set.lock.json").exists(): raise SystemExit("Native interface input already frozen")
    reviews={r["pair_id"]:r for r in read_jsonl(ROOT/"review/automated_review.jsonl")}
    manifests={r["pair_id"]:r for r in read_jsonl(ROOT/"data_manifest/pilot_manifest.jsonl")}
    accepted=[key for key,r in reviews.items() if r["prot2chat_full_sequence_complete_and_under_512"]]
    exports={}
    for key in accepted:
        entry=manifests[key]
        for state in ("A","B"):
            doc=MMCIF2Dict(str(ROOT/entry["raw_"+state])); size=len(column(doc,"_atom_site.id"))
            cols=[column(doc,k,size) for k in ("_atom_site.label_asym_id","_atom_site.label_seq_id","_atom_site.label_atom_id",
                "_atom_site.label_comp_id","_atom_site.label_alt_id","_atom_site.pdbx_PDB_model_num","_atom_site.occupancy",
                "_atom_site.Cartn_x","_atom_site.Cartn_y","_atom_site.Cartn_z","_atom_site.B_iso_or_equiv","_atom_site.type_symbol")]
            lines=[]; positions=set()
            for chain,pos,atom,residue,alt,model,occ,x,y,z,bfactor,element in zip(*cols):
                if chain!=entry["metadata_"+state]["label_chain"] or not pos.isdigit() or model!="1" or atom not in ("N","CA","C","O") or alt not in (".","?") or float(occ)<=0: continue
                positions.add(int(pos)); serial=len(lines)+1
                lines.append(f"ATOM  {serial:5d} {atom:>4s} {residue:3s} A{int(pos):4d}    {float(x):8.3f}{float(y):8.3f}{float(z):8.3f}{float(occ):6.2f}{float(bfactor):6.2f}          {element:>2s}\n")
            if len(lines)!=entry["sequence_length"]*4 or positions!=set(range(1,entry["sequence_length"]+1)):
                raise ValueError("Backbone export changed full sequence or atom count")
            path=ROOT/"model_inputs/prot2chat"/f"{key}_{state}.pdb"
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text("".join(lines)+"TER\nEND\n",encoding="ascii")
            exports[(key,state)]={"pdb_path":path.relative_to(ROOT).as_posix(),"pdb_sha256":sha256(path),
                                  "sequence_length":entry["sequence_length"],"native_chain":"A","query_chain_alias":"chain_1"}
    original_targets={r["request_id"]:r for r in read_jsonl(ROOT/"labels_private/request_targets.jsonl")}
    requests=[];targets=[]
    for old in read_jsonl(ROOT/"questions/pilot_requests.jsonl"):
        if old["pair_id"] not in accepted or old["variant"] not in ("coordinates","sequence_only"): continue
        from .prompts import parse_payload
        payload=parse_payload(old["prompt"])
        payload.pop("coordinates",None)
        native=old["variant"]=="coordinates"
        prompt=("The protein structure is supplied through the native learned structure encoder. Its PDB chain A corresponds to chain_1; full sequence positions and PDB residue numbers are identical. "
                if native else "No structure is supplied in this sequence-only ablation. ") + format_prompt(payload,"single")
        rid=hashlib.sha256(("prot2chat_native_v1/"+old["request_id"]).encode()).hexdigest()[:24]
        variant="native_structure" if native else "sequence_only"
        requests.append({**old,"request_id":rid,"prompt":prompt,"prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),"variant":variant,
            "transport":exports[(old["pair_id"],old["state"])] if native else None})
        targets.append({**original_targets[old["request_id"]],"request_id":rid,"variant":variant})
    rp,tp=directory/"requests.jsonl",directory/"targets_private.jsonl"
    write_jsonl(rp,requests);write_jsonl(tp,targets)
    dump(directory/"request_set.lock.json",{"created_at_utc":stamp(),"sha256":sha256(rp),"targets_sha256":sha256(tp),
         "requests_path":rp.relative_to(ROOT).as_posix(),"targets_path":tp.relative_to(ROOT).as_posix(),"eligible_pairs":accepted,
         "native_coverage_pairs":len(accepted),"pilot_pairs":len(manifests),"requests":len(requests),
         "purpose":"strict native interface/encoder sensitivity audit, not a full benchmark ranking",
         "cross_track_warning":"Native encoder sees full N/CA/C/O backbone; original C track sees query-local CA crops. Do not present as identical-visible-information ranking.",
         "structure_transport_not_text_input":True,"no_truncation":True,"no_missing_backbone_renumbering":True})
    print("Native eligible",accepted,"requests",len(requests))

if __name__=="__main__":main()
