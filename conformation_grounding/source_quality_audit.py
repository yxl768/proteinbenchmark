"""Inspect source backbone breaks without altering a frozen benchmark."""
import argparse
from pathlib import Path
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.vectors import Vector, calc_dihedral
import numpy as np
from .geometry import column
from .io import ROOT, dump, load, read_jsonl, sha256, stamp


def source_atoms(doc, chain, positions):
    size=len(column(doc,"_atom_site.id")); atoms={}
    keys=("label_asym_id","label_seq_id","label_atom_id","label_alt_id","pdbx_PDB_model_num",
          "occupancy","B_iso_or_equiv","Cartn_x","Cartn_y","Cartn_z","auth_seq_id","pdbx_PDB_ins_code")
    fields=[column(doc,"_atom_site."+key,size) for key in keys]
    for c,p,a,alt,model,occ,b,x,y,z,auth,ins in zip(*fields):
        if c!=chain or not p.isdigit() or int(p) not in positions or model!="1" or float(occ)<=0 or a not in ("N","CA","C","O"): continue
        atoms.setdefault((int(p),a),[]).append({"alt":alt,"occupancy":float(occ),"B":float(b),
            "xyz":[float(x),float(y),float(z)],"auth_seq_id":auth,"insertion":ins})
    return atoms


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=Path,default=ROOT);args=parser.parse_args()
    root=args.root.resolve(); entries=read_jsonl(root/"data_manifest/pilot_manifest.jsonl")
    truths=read_jsonl(root/"labels_private/pilot_labels.jsonl"); results=[]
    for entry in entries:
        review=load(root/"review/pairs"/(entry["pair_id"]+".json"))
        for warning in review["warnings"]:
            if warning["type"]!="unusual_adjacent_CA_distance": continue
            state=warning["state"]; path=root/entry["raw_"+state];doc=MMCIF2Dict(str(path))
            positions={p+offset for p in warning["positions"] for offset in (0,1)}
            atoms=source_atoms(doc,entry["metadata_"+state]["label_chain"],positions)
            for p in warning["positions"]:
                measurements={}; selected={}
                for name, ends in (("CA_CA",((p,"CA"),(p+1,"CA"))), ("C_N",((p,"C"),(p+1,"N")))):
                    rows=[atoms.get(key,[]) for key in ends]
                    if all(len(r)==1 and r[0]["alt"] in (".","?") for r in rows):
                        selected[name]=[r[0] for r in rows]
                        measurements[name+"_angstrom"]=float(np.linalg.norm(np.array(rows[0][0]["xyz"])-rows[1][0]["xyz"]))
                    else: measurements[name+"_angstrom"]=None
                touching=[q["question_id"] for q in truths if q["pair_id"]==entry["pair_id"]
                          and any(abs(r-v)<=2 for r in q["residues"] for v in (p,p+1))]
                omega=None
                if set(selected)=={"CA_CA","C_N"}:
                    points=[selected["CA_CA"][0]["xyz"],selected["C_N"][0]["xyz"],
                            selected["C_N"][1]["xyz"],selected["CA_CA"][1]["xyz"]]
                    omega=float(np.degrees(calc_dihedral(*(Vector(x) for x in points))))
                results.append({"pair_id":entry["pair_id"],"state":state,"residues":[p,p+1],
                    "raw_source":entry["raw_"+state],"raw_sha256":sha256(path),"measurements":measurements,
                    "source_atom_rows":selected,"peptide_omega_degrees":omega,
                    "omega_within_wwpdb_cis_range":abs(omega)<=30 if omega is not None else None,
                    "omega_definition_source":"https://mmcif.wwpdb.org/dictionaries/mmcif_pdbx_v50.dic/Categories/pdbx_validate_peptide_omega.html",
                    "questions_with_query_or_crop_within_two_residues":touching,
                    "decision":"cis-range peptide geometry with normal C-N distance, not evidence of a broken chain" if omega is not None and abs(omega)<=30 and 1.2<=measurements["C_N_angstrom"]<=1.5 else "unresolved source-coordinate warning",
                    "frozen_data_action":"none; no silent exclusion or bond repair; researcher approval still pending"})
    dump(root/"review/source_backbone_anomalies.json",{"created_at_utc":stamp(),"anomalies":results,
        "scope":"Source measurements only; no biological interpretation or human approval. Inspect crystallographic record before formal release."})
    print([(r["pair_id"],r["state"],r["residues"],r["measurements"],r["peptide_omega_degrees"],r["decision"]) for r in results])

if __name__=="__main__":main()
