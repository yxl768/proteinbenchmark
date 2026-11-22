"""Evaluate a frozen ligand-defined ROI, exterior reachability, aperture and completeness."""
import math
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from conformation_grounding.io import ROOT, dump, load, sha256, write_jsonl
from conformation_grounding.week2_pocket import read_atoms, fit, RADII
from evaluation.pocket_access_20261109 import connected, endpoint_access
from evaluation.pocket_assembly_20261109 import polymer_atoms
from evaluation.pocket_target_assemblies import select_assembly
from evaluation.interface_development_20261109 import RELEASE

PLAN=ROOT/"experiments/original_tasks_20261110/pocket_protocol.json"
OUT=ROOT/"review/original_tasks_20261110/pocket"
RAW=ROOT/"resources/original_tasks_20261110"


def require(ok,msg):
    if not ok:raise ValueError(msg)


def physical_state(pdb,auth):
    f=RAW/(pdb+".cif")
    if not f.exists():
        f,=list((RELEASE/"contact/raw").glob(pdb+"_*.cif"))
    st=gemmi.read_structure(str(f))
    require(len(st)==1,"multiple_models")
    residues=[r for r in st[0][auth] if r.entity_type==gemmi.EntityType.Polymer and r.label_seq is not None]
    label,={r.subchain for r in residues}
    seq,=[list(e.full_sequence) for e in st.entities if label in e.subchains]
    inv=read_atoms(f,label,len(seq))
    author={r.label_seq:r.seqid.num for r in residues if not r.seqid.icode.strip()}
    return dict(file=f,st=st,label=label,seq=seq,inv=inv,author=author)


def ligand(spec,state):
    rows=[(r,a) for c in state["st"][0] for r in c if r.subchain==spec["ligand_subchain"] and r.name in spec["ligands"]
          for a in r if a.element.name not in ("H","D")]
    require(len(rows)>2 and all(a.altloc=="\0" and abs(a.occ-1)<1e-5 for _,a in rows),"ambiguous_or_missing_ligand")
    require(len({(r.seqid.num,a.name) for r,a in rows})==len(rows),"duplicate_ligand_atom")
    return np.array([list(a.pos) for _,a in rows]),[f"{r.name}:{r.seqid.num}:{a.name}" for r,a in rows]


def in_ranges(i,ranges):
    return any(a<=i<=b for a,b in ranges)


def gate(spec,ref,other,targets):
    if "ring_auth" in spec:
        out={}
        names={"CG","CD1","CE1","CZ","CE2","CD2"}
        for key,state in (("R",ref),("T",other)):
            centers=[]
            for author in spec["ring_auth"]:
                p,=[p for p,n in state["author"].items() if n==author]
                atoms=[x for x,m in state["inv"]["by_pos"][p] if m["atom_name"] in names]
                require(len(atoms)==6 and p not in state["inv"]["ambiguous"],"phenyl_ring_ambiguous")
                centers.append(np.mean(atoms,axis=0))
            out[key]=math.dist(*centers)
        return spec["ring_auth"],out
    tree=cKDTree(targets)
    site={p for p,records in ref["inv"]["by_pos"].items() if min(tree.query([x for x,_ in records])[0])<=5}
    patches=[[p for p in sorted(site) if in_ranges(ref["author"][p],spec[k])] for k in ("fixed","mobile")]
    require(min(map(len,patches))>=2,"insufficient_lining_residues_per_domain")
    distances={}
    for name,s in (("R",ref),("T",other)):
        ca=s["inv"]["ca"]
        require(all(p in ca for group in patches for p in group),"missing_patch_CA")
        distances[name]=math.dist(*(np.mean([ca[p] for p in group],axis=0) for group in patches))
    return patches,distances


def obstructions(s):
    xyz=np.array([v for v,e in s["inv"]["atoms"]])
    radii=np.array([RADII[e] for v,e in s["inv"]["atoms"]])
    geometries={"chain":(xyz,radii)}
    with TemporaryDirectory() as td:
        for a in s["st"].assemblies:
            if not any(s["label"] in g.subchains for g in a.generators):continue
            f=s["file"]
            if a.name!="1":
                f=Path(td)/"view.cif"
                select_assembly(s["file"],a.name,f)
            x,r,_=polymer_atoms(f,s["inv"]["atoms"])
            geometries["assembly_"+a.name]=(x,r)
    require(len(geometries)>1,"no_target_containing_assembly")
    return geometries


def defects(s,center,rot,tr):
    # Bound each unresolved residue by its nearest observed flanking C-alpha on each side.
    issues={}
    inv=s["inv"]
    points={i:x@rot+tr for i,x in inv["ca"].items()}
    for p in set(inv["missing"])|set(inv["ambiguous"])|set(inv["unexpected"]):
        if p in points:
            near=np.linalg.norm(points[p]-center)<=16
        else:
            flank=[v for v in (max((i for i in points if i<p),default=0),min((i for i in points if i>p),default=0)) if v]
            near=all(np.linalg.norm(points[i]-center)<=16+3.85*abs(i-p) for i in flank)
        if near:issues[str(p)]=inv["missing"].get(p,[])+inv["ambiguous"].get(p,[])+inv["unexpected"].get(p,[])
    return issues


def grid(xyz,radii,targets,spacing,probe,mc):
    center=targets.mean(axis=0)
    allxyz=np.vstack([xyz,targets,center-6,center+6])
    margin=max(7.,float(max(radii))+probe+2*np.sqrt(3)*spacing)
    lo=np.floor((allxyz.min(axis=0)-center-margin)/spacing).astype(int)
    hi=np.ceil((allxyz.max(axis=0)-center+margin)/spacing).astype(int)
    origin=center+lo*spacing
    free=np.ones(tuple(hi-lo+1),bool)
    axes=[origin[k]+np.arange(free.shape[k])*spacing for k in range(3)]
    for atom,r in zip(xyz,radii+probe+spacing*np.sqrt(3)/2):
        lower=np.maximum(0,np.ceil((atom-r-origin)/spacing).astype(int))
        upper=np.minimum(free.shape,np.floor((atom+r-origin)/spacing).astype(int)+1)
        sl=tuple(slice(i,j) for i,j in zip(lower,upper))
        dx,dy,dz=[(axis[q]-a)**2 for axis,q,a in zip(axes,sl,atom)]
        free[sl]&=dx[:,None,None]+dy[None,:,None]+dz[None,None,:]>=r*r
    exterior=connected(free,spacing==.5 and probe==1.4)
    n=int(np.floor(6/spacing))
    d=np.arange(-n,n+1)
    offsets=np.stack(np.meshgrid(d,d,d,indexing="ij"),axis=-1).reshape(-1,3)
    offsets=offsets[(offsets**2).sum(axis=1)*spacing**2<=36+1e-8]
    roi=tuple((offsets-lo).T)
    target_idx=tuple(np.rint((targets-origin)/spacing).astype(int).T)
    reachable=np.flatnonzero(exterior[target_idx]).tolist()
    primary=spacing==.5 and probe==1.4
    if primary and max(radii)<3:
        independent=endpoint_access(xyz,radii,targets,spacing,probe,True)
        require(reachable==independent["reachable"],"independent_endpoint_disagreement")
    elif primary:
        # Check conservative envelopes with an independent nearest-atom mask, one slab at a time.
        from scipy import ndimage
        trees=[(radius,cKDTree(xyz[radii==radius])) for radius in np.unique(radii)]
        independent=np.empty_like(free)
        yy,zz=np.meshgrid(axes[1],axes[2],indexing="ij")
        for i,x in enumerate(axes[0]):
            queries=np.column_stack((np.full(yy.size,x),yy.ravel(),zz.ravel()))
            clear=np.ones(yy.size,bool)
            for radius,tree in trees:
                clear &= tree.query(queries,distance_upper_bound=radius+probe+spacing*np.sqrt(3)/2)[0]==np.inf
            independent[i]=clear.reshape(yy.shape)
        require(np.array_equal(independent,free),"independent_obstacle_mask_disagreement")
        seed=np.zeros_like(independent);seed[0,0,0]=True
        reached=ndimage.binary_propagation(seed,structure=ndimage.generate_binary_structure(3,1),mask=independent)
        require(np.flatnonzero(reached[target_idx]).tolist()==reachable,"independent_envelope_endpoint_disagreement")
    points=mc+center
    clearance=np.full(len(points),np.inf)
    for radius in np.unique(radii):
        clearance=np.minimum(clearance,cKDTree(xyz[radii==radius]).query(points)[0]-radius)
    return dict(connected_A3=float(exterior[roi].sum()*spacing**3),free_A3=float(free[roi].sum()*spacing**3),
                endpoints=reachable,mc_free_A3=float(np.mean(clearance>=probe)*4*np.pi*6**3/3))


def examine(spec,mc):
    row=dict(id=spec["id"],pdb=[spec["R"],spec["T"]],source=spec["source"],published_more_open=spec["more_open"],
             project_human_signatures=0,classification="evidence_insufficient")
    measures=[]
    try:
        states={k:physical_state(spec[k],spec[chain]) for k,chain in (("R","ref_chain"),("T","other_chain"))}
        row["provenance"]={k:dict(path=str(s["file"].relative_to(ROOT)),sha256=sha256(s["file"]),chain=s["label"],
                                    sequence_length=len(s["seq"])) for k,s in states.items()}
        r,t=states["R"],states["T"]
        require(r["seq"]==t["seq"],"deposited_chemical_sequences_differ")
        targets,names=ligand(spec,r)
        row.update(ligand_atoms=names,center=targets.mean(axis=0).tolist())
        patches,dist=gate(spec,r,t,targets)
        row.update(gate_groups=patches,gate_A=dist,gate_delta_T_minus_R=dist["T"]-dist["R"])
        common=set(r["inv"]["ca"])&set(t["inv"]["ca"])
        geometry={k:obstructions(s) for k,s in states.items()}
        row["assemblies"]={k:list(gs) for k,gs in geometry.items()}
        row["fits"]={}
        row["local_defects"]={}
        conditions={}
        for fitname in ("domain","global"):
            positions=sorted(p for p in common if fitname=="global" or in_ranges(r["author"][p],spec["fixed"]))
            require(len(positions)>=6,"insufficient_alignment_anchors")
            a,b=[np.array([s["inv"]["ca"][i] for i in positions]) for s in (r,t)]
            rot,tr,error=fit(a,b)
            row["fits"][fitname]=dict(anchor_count=len(positions),alignment_independent_max_error=error,
                                      positions=positions,rotation=rot.tolist(),translation=tr.tolist())
            row["local_defects"][fitname]={k:defects(s,targets.mean(axis=0),rot if k=="T" else np.eye(3),tr if k=="T" else np.zeros(3)) for k,s in states.items()}
            for key,gs in geometry.items():
                seen=[]
                for env,(xyz,rad) in gs.items():
                    for step,probe in product((.5,.75),(1.2,1.4,1.6)):
                        index=(key,fitname,env,step,probe)
                        if key=="R" and fitname=="global":
                            conditions[index]=conditions[key,"domain",env,step,probe];continue
                        equivalent=next((n for n,x,y in seen if x.shape==xyz.shape and np.array_equal(x,xyz) and np.array_equal(y,rad)),None)
                        if equivalent is not None:
                            conditions[index]=conditions[key,fitname,equivalent,step,probe];continue
                        v=xyz@rot+tr if key=="T" else xyz
                        conditions[index]=grid(v,rad,targets,step,probe,mc)
                    seen.append((env,xyz,rad))
            for re,te in product(geometry["R"],geometry["T"]):
                if (re=="chain")!=(te=="chain"):continue
                for step,probe in product((.5,.75),(1.2,1.4,1.6)):
                    x,y=[conditions[k,fitname,env,step,probe] for k,env in (("R",re),("T",te))]
                    dv=y["connected_A3"]-x["connected_A3"]
                    measures.append(dict(id=spec["id"],alignment=fitname,R_env=re,T_env=te,spacing=step,probe=probe,R=x,T=y,
                       delta_connected_A3=dv,relative=abs(dv)/max(x["connected_A3"],y["connected_A3"],1e-8),
                       delta_endpoints=len(y["endpoints"])-len(x["endpoints"]),delta_mc=y["mc_free_A3"]-x["mc_free_A3"]))
        sign=1 if spec["more_open"]=="T" else -1
        primary=[m for m in measures if m["spacing"]==.5 and m["probe"]==1.4]
        row["primary"]=[{k:m[k] for k in ("alignment","R_env","T_env","delta_connected_A3","relative","delta_endpoints","delta_mc")} for m in primary]
        row["thresholds"]={str((a,b)):all(sign*m["delta_connected_A3"]>=a and m["relative"]>=b for m in primary)
                           for a,b in ((40,.15),(50,.2),(60,.25))}
        row["checks"]={"local_atoms":not any(issues for ss in row["local_defects"].values() for issues in ss.values()),
                       "gate":sign*row["gate_delta_T_minus_R"]>.5,"primary_volume":row["thresholds"][str((50,.2))],
                       "directions_all":all(all(sign*m[k]>0 for k in ("delta_connected_A3","delta_mc","delta_endpoints")) for m in measures)}
        if all(row["checks"].values()):row["classification"]=spec["more_open"]+"_more_open"
    except (ValueError,KeyError) as exc:
        row["reason"]=str(exc)
    return row,measures


def main():
    spec=load(PLAN);rng=np.random.default_rng(20261110)
    v=rng.uniform(-6,6,(70000,3));mc=v[(v*v).sum(axis=1)<=36][:32768]
    assert len(mc)==32768
    results=[];measurements=[]
    for case in spec["cases"]:
        print("measuring",case["id"],flush=True)
        row,ms=examine(case,mc)
        results.append(row);measurements.extend(ms)
        print(case["id"],row["classification"],row.get("reason"),row.get("checks"),flush=True)
        write_jsonl(OUT/"cases.jsonl",results);write_jsonl(OUT/"sensitivity.jsonl",measurements)
    dump(OUT/"summary.json",dict(candidates=len(results),relative_labels=sum(x["classification"]!="evidence_insufficient" for x in results),
          source_panel="deliberately selected published exemplars, not population prevalence",project_human_signatures=0,
          conditions=len(measurements),protocol_sha256=sha256(PLAN),cases_sha256=sha256(OUT/"cases.jsonl"),
          measurements_sha256=sha256(OUT/"sensitivity.jsonl")))


if __name__=="__main__":
    main()
