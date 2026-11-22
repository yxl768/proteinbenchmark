"""A separate public trajectory track with protein- and replicate-level grouping."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256 as digest
from io import StringIO
from itertools import combinations
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import requests
from conformation_grounding.io import ROOT, dump, load, sha256, write_jsonl
from evaluation.pocket_family_blind_20261115 import freeze

NAME='atlas_stress_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))


def download(pdb):
    url='https://www.dsimb.inserm.fr/ATLAS/api/ATLAS/analysis/'+pdb
    dest=RES/(pdb+'.zip');rec=dest.with_suffix('.source.json')
    if not dest.exists():
        part=dest.with_suffix('.partial')
        with requests.get(url,stream=True,timeout=(18,110)) as response:
            response.raise_for_status()
            with part.open('wb') as f:
                for chunk in response.iter_content(1<<20):f.write(chunk)
            result=dict(url=url,resolved_url=response.url,size=part.stat().st_size,sha256=sha256(part))
        with ZipFile(part) as z:assert z.testzip() is None
        part.replace(dest);freeze(rec,result)
    info=load(rec);assert info['url']==url and sha256(dest)==info['sha256']
    return dest


def run():
    sys.path.insert(0,str(RES/'reader'))
    import mdtraj as md
    cat=RES/'catalog.download';receipt=load(RES/'catalog.source.json');assert sha256(cat)==receipt['sha256']
    with ZipFile(cat) as z:
        member,=[n for n in z.namelist() if n.endswith('ATLAS_info.tsv')]
        all_rows=list(csv.DictReader(StringIO(z.read(member).decode()),delimiter='\t'))
    previous=ROOT/'experiments/strict_rcsb_census_20261121/exclusion_registry.json'
    seen=set(load(previous)['PDB']);pilot=ROOT/'configs/pilot.json';cfg=load(pilot)
    rows=[r for r in all_rows if r['organism'] in {'H. sapiens','S. cerevisiae','A. thaliana'} and 45<=int(r['length'])<=120
          and r['no_contact']=='True' and r['PDB'].split('_')[0].upper() not in seen]
    ids=sorted(r['PDB'] for r in rows);assert ids and len(ids)==len(set(ids))
    freeze(EXP/'protocol.json',dict(catalog_sha256=sha256(cat),catalog_member=member,catalog_entries=len(all_rows),
        historical_PDB_sha256=sha256(previous),config_sha256=sha256(pilot),code_sha256=sha256(__file__),
        registration='All ATLAS catalog chains of 45-120 residues in three named eukaryotic model organisms with no deposited ligand, chain, ion or nucleotide contacts per source no_contact=True, excluding PDBs already exposed in the benchmark. Use all three reduced analysis trajectories at five fixed fractions of each trajectory. For each consecutive interval, use nonlocal C-alpha pairs and original 7/9 A margins, select at most one deterministic hash-first query per available truth category. Count replicates within protein, report simulation track separately. Fixed-coordinate baseline only.',
        ids=ids,replicates=[1,2,3],frame_fractions=[0,.25,.5,.75,1],mdtraj=md.__version__))
    with ThreadPoolExecutor(max_workers=3) as workers:files=dict(zip(ids,workers.map(download,ids)))
    questions=[];metrics=[];source_hash={};seen_seq={}
    margin_in=cfg['clear_contact_max_angstrom'];margin_out=cfg['clear_noncontact_min_angstrom'];sep=cfg['minimum_sequence_separation']
    for pdb in ids:
        dest=files[pdb];source_hash[pdb]=sha256(dest);folder=RES/pdb;folder.mkdir(exist_ok=True)
        with ZipFile(dest) as z:
            for rep in (1,2,3):
                end='_R'+str(rep)+'.xtc'
                xtc,=[n for n in z.namelist() if n.casefold().endswith(end.casefold()) and not Path(n).name.startswith('.')]
                pmodels=[n for n in z.namelist() if n.lower().endswith('.pdb') and not Path(n).name.startswith('.')]
                tops=[n for n in pmodels if Path(n).stem.lower() in {pdb.lower(),pdb.lower()+'_r'+str(rep),pdb.lower()+'_prod_r'+str(rep)}]
                if len(tops)!=1:
                    tops=[n for n in pmodels if 'prod' in Path(n).stem.lower() and ('r'+str(rep)) in Path(n).stem.lower()]
                if len(tops)!=1:tops=[n for n in pmodels if Path(n).name.lower()==(pdb+'.pdb').lower()]
                assert len(tops)==1,(pdb,pmodels)
                paths=[]
                for n in (xtc,tops[0]):
                    local=folder/Path(n).name
                    payload=z.read(n)
                    if not local.is_file():local.write_bytes(payload)
                    assert sha256(local)==digest(payload).hexdigest()
                    paths.append(local)
                traj=md.load_xtc(str(paths[0]),top=str(paths[1]))
                assert traj.n_frames>=100 and np.all(np.diff(traj.time)>0)
                ca=traj.topology.select('protein and name CA')
                residues=[traj.topology.atom(int(i)).residue for i in ca]
                seq=''.join(r.code for r in residues);assert len(seq)==int(next(r['length'] for r in rows if r['PDB']==pdb))
                assert len(ca)==len(set(r.index for r in residues)) and (pdb not in seen_seq or seen_seq[pdb]==seq)
                seen_seq[pdb]=seq
                frames=[round((traj.n_frames-1)*s) for s in (0,.25,.5,.75,1)]
                selected=traj[frames]
                coords=selected.xyz[:,ca,:].astype(float)*10
                assert np.all(np.isfinite(coords)) and np.max(np.linalg.norm(np.diff(coords,axis=1),axis=2))<4.6
                indices=np.array([(i,j) for i,j in combinations(range(len(ca)),2) if j-i>=sep],dtype=int)
                first,second=indices.T
                geo=np.linalg.norm(coords[:,first,:]-coords[:,second,:],axis=2)
                validation=md.compute_distances(selected,ca[indices],periodic=False).astype(float)*10
                err=float(np.max(abs(validation-geo)));assert err<.0001
                counts=Counter()
                for t in range(4):
                    slots={}
                    for k,(i,j) in enumerate(indices):
                        x,y=geo[t:t+2,k]
                        if min(abs(x-margin_in),abs(x-margin_out),abs(y-margin_in),abs(y-margin_out))<.0001:continue
                        def category(d):
                            return 1 if d<=margin_in else 0 if d>=margin_out else None
                        state=(category(x),category(y))
                        if None in state:continue
                        label={(1,1):'retained',(0,0):'absent',(1,0):'lost',(0,1):'gained'}[state]
                        counts[label]+=1
                        key=digest(f'{pdb}|{rep}|{t}|{int(i)}|{int(j)}'.encode()).hexdigest()
                        if label not in slots or key<slots[label][0]:slots[label]=(key,k)
                    for label,(key,k) in sorted(slots.items()):
                        i,j=map(int,indices[k]);d1,d2=validation[t:t+2,k]
                        tool={(1,1):'retained',(0,0):'absent',(1,0):'lost',(0,1):'gained'}[category(d1),category(d2)]
                        assert tool==label
                        questions.append(dict(question_id=key,protein=pdb,replicate=rep,frames=frames[t:t+2],time_ps=list(map(float,selected.time[t:t+2])),
                            sequence_sha256=digest(seq.encode()).hexdigest(),sequence_positions_1based=[i+1,j+1],
                            coordinates_A=coords[t,[i,j]].tolist(),coordinates_B=coords[t+1,[i,j]].tolist(),distances_Angstrom=geo[t:t+2,k].tolist(),
                            change=label,independent_distances_Angstrom=[d1,d2],fixed_coordinate_answer=tool))
                metrics.append(dict(protein=pdb,replicate=rep,atoms=traj.n_atoms,residues=len(ca),frames=traj.n_frames,selected_frames=frames,
                    time_ps=list(map(float,selected.time)),eligible_pair_intervals=dict(counts),max_two_method_discrepancy_A=err,
                    topology_sha256=sha256(paths[1]),trajectory_sha256=sha256(paths[0])))
        print('MEASURED',pdb,len(questions),flush=True)
    assert len(metrics)==3*len(ids) and len(questions)==len({q['question_id'] for q in questions})
    write_jsonl(OUT/'questions_and_fixed_answers.jsonl',questions);write_jsonl(OUT/'replicates.jsonl',metrics)
    result=dict(proteins=len(ids),replicates=len(metrics),questions=len(questions),by_label=dict(Counter(r['change'] for r in questions)),
        fixed_correct=sum(q['fixed_coordinate_answer']==q['change'] for q in questions),LLM_outputs=0,
        by_protein={p:dict(Counter(r['change'] for r in questions if r['protein']==p)) for p in ids},files=source_hash,
        verified_coordinates=True,frame_pairs_are_not_independent_proteins=True)
    dump(OUT/'summary.json',result);print(result,flush=True)


if __name__=='__main__':run()
