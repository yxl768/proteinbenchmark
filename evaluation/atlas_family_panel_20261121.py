"""Select an ATLAS trajectory panel independently of geometric answers and verify raw simulations."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256 as h
from io import StringIO
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from Bio import SeqIO
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import atlas_stress_20261121 as pilot
from evaluation import atlas_download_retry_20261121 as download
from evaluation import audit_e6_heldout_families_20261121 as audit
from evaluation.pocket_family_blind_20261115 import freeze


NAME='atlas_family_panel_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
ORGANISMS={'H. sapiens','S. cerevisiae','S. pombe','M. musculus','R. norvegicus','B. taurus','S. scrofa','G. gallus',
           'D. melanogaster','C. elegans','D. rerio','A. thaliana','Z. mays','P. sativum','G. max','S. oleracea',
           'T. thermophilus','T. maritima','P. horikoshii','P. furiosus','A. fulgidus','M. jannaschii','A. aeolicus','B. subtilis'}
REG=ROOT/'experiments/strict_near_complete_20261121'


def select():
    cat=pilot.RES/'catalog.download';p=load(pilot.EXP/'protocol.json');assert sha256(cat)==p['catalog_sha256']
    cfg=ROOT/'configs/pilot.json';criteria=load(cfg)
    refs=[REG/n for n in ('exclusion_registry.json','excluded_ECOD_H.json','excluded_sequences.fasta')]
    freeze(EXP/'protocol.json',dict(guide_sha256=sha256(ROOT/'docs/md_reaudit_20261114/source_guide_20261116.md'),
        catalog_sha256=sha256(cat),original_pilot_protocol_sha256=sha256(pilot.EXP/'protocol.json'),config_sha256=sha256(cfg),
        source_files={f.name:sha256(f) for f in refs},taxa=sorted(ORGANISMS),code_sha256=sha256(__file__),
        goal=50,selection='ATLAS primary catalog, named model organisms, 45-300 residues, nonredundant protein, known UniProt, archived canonical sequence. Exclude pilot chains, historical PDBs, exact sequences, CATH, Pfam or ECOD H overlaps, and previously used MMseqs2 global/local thresholds including E6. Require actual matching RCSB sequence and nonempty CATH and ECOD classifications. Select a hash-ordered maximum of 50 distinct UniProts, first prioritizing mutually disjoint reported family keys; allow multiple proteins per family with grouping if necessary. Record ineligible and unsampled cases. Use every selected protein with its three independent trajectories. For each replicate take the frames nearest 10% and 80% of its frame count, query at most one fixed-seeded random pair per 7/9A class, separation at least six. Equal credit for stable-only proteins. Report geometry and repeated trajectories separately from deposited structures and models.'))
    with ZipFile(cat) as z: records=list(csv.DictReader(StringIO(z.read(p['catalog_member']).decode()),delimiter='\t'))
    old=load(refs[0]);occupied=set(old['PDB']);pf=set(old['Pfam']);cath=set(old['CATH']);prior=set(map(tuple,load(refs[1])))
    seqs={str(s.seq) for s in SeqIO.parse(refs[2],'fasta')};earlier=set(p['ids']);catalog={}
    for r in records:
        ident=r['PDB']; pdb,chain=ident.split('_');seq=r['sequence'].upper()
        if (r['organism'] in ORGANISMS and 45<=len(seq)<=300 and len(seq)==int(r['length']) and r['non_redundant_protein']=='True'
                and r['UniProt'] and r['UniProt']!='-' and pdb.upper() not in occupied and seq not in seqs and ident not in earlier
                and not any(s in r['protein_name'].lower() for s in ('toxin','venom','virulence','viral','virus','antibiotic resistance'))):
            catalog[ident]=r
    mapping=official_chain_mapper({n.split('_')[0].upper() for n in catalog}); preliminary={}
    for n,r in catalog.items():
        pdb,ch=n.split('_');groups=set(map(tuple,mapping.get((pdb.upper(),ch),{}).get('domain_keys',[])))
        if groups and not groups&prior:preliminary[n]=groups
    ids=sorted({n[:4].upper() for n in preliminary}); entries={}
    with patch.object(audit,'RES',RES/'rcsb'),ThreadPoolExecutor(max_workers=4) as w:
        for data in w.map(audit.entries,[ids[i:i+12] for i in range(0,len(ids),12)]):entries.update((r['rcsb_id'],r) for r in data)
    candidates={}; decision=Counter()
    for n,ec in preliminary.items():
        pdb,ch=n.split('_');row=catalog[n];seq=row['sequence'].upper();ent=[]
        for e in entries[pdb.upper()]['polymer_entities'] or []:
            if e['entity_poly']['rcsb_entity_polymer_type']!='Protein':continue
            for ins in e['polymer_entity_instances'] or []:
                if ins['rcsb_polymer_entity_instance_container_identifiers']['auth_asym_id']==ch:ent.append((e,ins))
        if len(ent)!=1:decision['chain_unresolved']+=1;continue
        e,ins=ent[0];ps={v['rcsb_pfam_accession'] for v in e['pfams'] or []}
        cs={s['id'] for a in ins['rcsb_polymer_instance_annotation'] or [] if a['type']=='CATH' for s in a['annotation_lineage'] or [] if s['depth']==4}
        if seq!=''.join(e['entity_poly']['pdbx_seq_one_letter_code_can'].split()):decision['catalog_deposit_sequence_mismatch']+=1;continue
        if not cs or cs&cath or ps&pf:decision['unclassified_or_historical_family']+=1;continue
        candidates[n]=dict(id=n,uniprot=row['UniProt'],sequence=seq,organism=row['organism'],CATH=sorted(cs),Pfam=sorted(ps),
            ECOD_H=sorted(t[-1] for t in ec),archive_contacts=row['no_contact']!='True',length=len(seq))
    OUT.mkdir(parents=True,exist_ok=True)
    fa=OUT/'candidates.fasta';body=''.join(f'>{n}\n{r["sequence"]}\n' for n,r in sorted(candidates.items()))
    if fa.exists():assert fa.read_text()==body
    else:fa.write_text(body,encoding='ascii')
    aln=OUT/'versus_historical.tsv'
    if not aln.is_file() and candidates:
        tmp=aln.with_suffix('.partial.tsv'); args=[str(ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'),'easy-search',str(fa),str(refs[2]),str(tmp),str(OUT/'work'),
            '--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
        with (OUT/'mmseqs.log').open('w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
        tmp.replace(aln)
    homologs=set()
    for line in aln.read_text().splitlines() if candidates else []:
        n,_,identity,length,qcov,tcov,*_=line.split('\t')
        if (float(identity)>=30 and min(float(qcov),float(tcov))>=.8) or (float(identity)>=40 and int(length)>=80):homologs.add(n)
    eligible=[r for n,r in candidates.items() if n not in homologs];eligible.sort(key=lambda r:h(('ATLAS-families-20261121|'+r['id']).encode()).hexdigest())
    chosen=[];used=set();seen=set()
    for newfamily in (True,False):
        for r in eligible:
            keys={(f,k) for f in ('CATH','Pfam','ECOD_H') for k in r[f]}
            if len(chosen)>=50 or r['uniprot'] in used or (newfamily and seen&keys):continue
            chosen.append(r);used.add(r['uniprot']);seen.update(keys)
    freeze(EXP/'selected.json',chosen);freeze(EXP/'eligible.json',eligible)
    val=dict(catalog_rows=len(records),source_chains=len(catalog),passed_ECOD=len(preliminary),full_domain_and_sequence=len(candidates),
        mmseqs_hits=len(homologs),eligible=len(eligible),selected=len(chosen),decisions=dict(decision),selected_sha256=sha256(EXP/'selected.json'))
    dump(OUT/'selection.json',val); print('ATLAS_SELECTION',val,flush=True)


def measure(r,md):
    n=r['id']; record=OUT/'individual'/(n+'.json');path=pilot.RES/(n+'.zip')
    download.recover(n);archive_hash=sha256(path)
    if record.is_file():
        out=load(record);assert out['archive_sha256']==archive_hash and out['protocol_sha256']==sha256(EXP/'protocol.json');return out
    source=load(path.with_suffix('.source.json'));assert source['sha256']==archive_hash
    dest=RES/'trajectory'/n;dest.mkdir(parents=True,exist_ok=True);reps=[];questions=[];cfg=load(ROOT/'configs/pilot.json')
    gates=(cfg['clear_contact_max_angstrom'],cfg['clear_noncontact_min_angstrom']); assert gates==(7,9)
    with ZipFile(path) as z:
        assert z.testzip() is None
        members=[v for v in z.namelist() if not Path(v).name.startswith('.')];pdbs=[v for v in members if v.casefold().endswith('.pdb')]
        for rep in (1,2,3):
            xtc,=[v for v in members if v.casefold().endswith(f'_r{rep}.xtc')]
            tops=[v for v in pdbs if Path(v).stem.lower() in {n.lower(),n.lower()+f'_r{rep}',n.lower()+f'_prod_r{rep}'}]
            if len(tops)!=1:tops=[v for v in pdbs if f'r{rep}' in Path(v).stem.lower() and 'prod' in Path(v).stem.lower()]
            if len(tops)!=1:tops=[v for v in pdbs if Path(v).name.lower()==n.lower()+'.pdb']
            assert len(tops)==1,(n,pdbs)
            paths=[]
            for member in (xtc,tops[0]):
                target=dest/Path(member).name;payload=z.read(member)
                if not target.exists():target.write_bytes(payload)
                assert sha256(target)==h(payload).hexdigest();paths.append(target)
            with md.formats.XTCTrajectoryFile(str(paths[0])) as reader:num=len(reader)
            assert num>=100
            frames=[round(f*(num-1)) for f in (.1,.8)]
            first,second=[md.load_frame(str(paths[0]),i,top=str(paths[1])) for i in frames]
            traj=first.join(second);ca=traj.topology.select('protein and name CA');sequence=''.join(traj.topology.atom(int(i)).residue.code for i in ca)
            assert sequence==r['sequence'] and len(set(traj.topology.atom(int(i)).residue.index for i in ca))==len(ca)
            xyz=traj.xyz[:,ca].astype(float)*10;assert np.all(np.isfinite(xyz)) and np.max(np.linalg.norm(np.diff(xyz,axis=1),axis=2))<4.6
            assert traj.time[1]>traj.time[0] and np.any(xyz[0]!=xyz[1])
            i,j=np.triu_indices(len(ca),cfg['minimum_sequence_separation']);ij=np.column_stack((i,j))
            d=np.linalg.norm(xyz[:,i]-xyz[:,j],axis=2);other=md.compute_distances(traj,ca[ij],periodic=False).astype(float)*10
            error=float(np.max(np.abs(d-other)));assert error<.0001
            clear=np.min(np.stack([np.abs(d-v) for v in gates]),axis=(0,1))>.0001
            flags=np.where(d<gates[0],1,np.where(d>gates[1],0,-1)); verified=np.where(other<gates[0],1,np.where(other>gates[1],0,-1))
            rng=np.random.default_rng(int(h(f'{n}|{rep}|20261121'.encode()).hexdigest()[:16],16)); counts={}
            for a,b,label in ((1,0,'lost'),(0,1,'gained'),(1,1,'retained'),(0,0,'absent')):
                candidates=np.flatnonzero(clear&(flags[0]==a)&(flags[1]==b));counts[label]=len(candidates)
                if len(candidates)==0:continue
                ix=int(rng.choice(candidates));assert tuple(verified[:,ix])==(a,b);positions=(ij[ix]+1).tolist()
                qid=h(f'{n}|{rep}|{frames}|{positions}'.encode()).hexdigest()
                questions.append(dict(question_id=qid,protein=n,replicate=rep,frames=frames,positions_1based=positions,
                    coordinates_A=xyz[0,ij[ix]].tolist(),coordinates_B=xyz[1,ij[ix]].tolist(),distance_Angstrom=d[:,ix].tolist(),
                    independent_distance_Angstrom=other[:,ix].tolist(),change=label,fixed_correct=True))
            reps.append(dict(replicate=rep,source_frames=num,frames=frames,time_ps=traj.time.tolist(),eligible=counts,
                max_discrepancy_A=error,trajectory_sha256=sha256(paths[0]),topology_sha256=sha256(paths[1])))
    out=dict(id=n,replicates=reps,questions=questions,archive_sha256=archive_hash,protocol_sha256=sha256(EXP/'protocol.json'))
    freeze(record,out);print('ATLAS_MEASURED',n,len(questions),flush=True);return out


def run():
    select(); rows=load(EXP/'selected.json'); sys.path.insert(0,str(pilot.RES/'reader'));import mdtraj as md
    with ThreadPoolExecutor(max_workers=4) as work:results=list(work.map(lambda r:measure(r,md),rows))
    qs=[q for r in results for q in r['questions']];assert len(qs)==len({q['question_id'] for q in qs})
    write_jsonl(OUT/'questions_and_fixed_answers.jsonl',qs)
    dump(OUT/'summary.json',dict(registered_proteins=len(rows),completed_proteins=len(results),replicates=sum(len(r['replicates']) for r in results),
        distinct_UniProt=len({r['uniprot'] for r in rows}),simulated_frame_pairs=3*len(results),questions=len(qs),fixed_correct=sum(q['fixed_correct'] for q in qs),
        by_truth=dict(Counter(q['change'] for q in qs)),model_outputs=0,trajectory_reader=md.__version__,
        member_receipts={r['id']:sha256(OUT/'individual'/(r['id']+'.json')) for r in results},selected_sha256=sha256(EXP/'selected.json')))
    print('ATLAS_FINISHED',len(results),len(qs),flush=True)


if __name__=='__main__':run()
