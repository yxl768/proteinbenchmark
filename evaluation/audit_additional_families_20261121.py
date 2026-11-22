"""Audit simulation chains and the six old FVIIa geometry hits against actual E6 exposure."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256 as digest
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import audit_e6_heldout_families_20261121 as old
from evaluation import atlas_stress_20261121 as atlas
from evaluation.pocket_family_blind_20261115 import freeze


NAME='guide_additional_families_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))


def run():
    bind=ROOT/'datasets/development100_20261119/raw_bindings.jsonl';dev=ROOT/'experiments'/old.REF/'development.jsonl'
    hitfile=ROOT/'review/pocket_blind_remainder_20261116/cases.jsonl'; regfile=ROOT/'experiments/strict_near_complete_20261121/exclusion_registry.json'
    sources=[bind,dev,hitfile,regfile,old.EXP/'protocol.json',atlas.EXP/'protocol.json',atlas.OUT/'summary.json',atlas.OUT/'replicates.jsonl']
    freeze(EXP/'protocol.json',dict(inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in sources},code_sha256=sha256(EXP/'source_initial.py'),
        scope='Check all seven fixed ATLAS simulation chains plus all six previous geometric FVIIa positives and their deposited protein partners against query-bearing E6 training and validation chains. Describe any full-history Pfam matches separately. Use exact sequences, PDB IDs, MMseqs2, classified CATH superfamilies, ECOD H and Pfam. Inspect complete raw polymer chemical sequences and report separately whether the biological comparison partners match.'))
    freeze(EXP/'implementation_receipt.json',dict(registered_protocol_sha256=sha256(EXP/'protocol.json'),
        current_script_sha256=sha256(__file__),correction='Use the entity-instance identifier field actually returned by the registered RCSB query. All candidates, definitions and cutoffs remain fixed.'))
    splits={r['pair_id']:r['split'] for r in read_jsonl(dev)};train=defaultdict(set)
    for r in read_jsonl(bind):
        for s in r['raw'].values():train[splits[r['pair_id']]].add((Path(s['path']).stem.upper(),s['auth_chain']))
    hits=[r['candidate'] for r in read_jsonl(hitfile) if r['classification']!='evidence_insufficient']; assert len(hits)==6
    hitids={r[k] for r in hits for k in ('apo','holo')}
    catalog=load(atlas.EXP/'protocol.json')['ids']; targets={i:tuple(i.upper().split('_')) for i in catalog}
    ids={p for group in train.values() for p,c in group}|hitids|{p for p,c in targets.values()}
    entries={};source_hash={}
    for p in old.RES.glob('*.source.json'):
        data=p.with_name(p.name.replace('.source.json','.json')); assert sha256(data)==load(p)['sha256']
        for r in load(data)['data']['entries']:
            if r and r['rcsb_id'] in ids:entries[r['rcsb_id']]=r
        source_hash[data.relative_to(ROOT).as_posix()]=sha256(data)
    missing=sorted(ids-entries.keys()); parts=[missing[i:i+12] for i in range(0,len(missing),12)]
    with patch.object(old,'RES',RES/'rcsb'), ThreadPoolExecutor(max_workers=3) as workers:
        for group in workers.map(old.entries,parts):entries.update((r['rcsb_id'],r) for r in group)
    assert set(entries)==ids
    for p in (RES/'rcsb').glob('*.source.json'):
        data=p.with_name(p.name.replace('.source.json','.json'));source_hash[data.relative_to(ROOT).as_posix()]=sha256(data)
    ecod=official_chain_mapper(ids); chains={}; seqs={}
    for p,e in entries.items():
        for ent in e['polymer_entities'] or []:
            if ent['entity_poly']['rcsb_entity_polymer_type']!='Protein':continue
            seq=''.join(ent['entity_poly']['pdbx_seq_one_letter_code_can'].split()); sid=old.seq_id(seq);seqs[sid]=seq
            pf={r['rcsb_pfam_accession'] for r in ent['pfams'] or []}
            for inst in ent['polymer_entity_instances'] or []:
                c=inst['rcsb_polymer_entity_instance_container_identifiers']['auth_asym_id'];k=(p,c)
                cath={s['id'] for ab in inst['rcsb_polymer_instance_annotation'] or [] if ab['type']=='CATH'
                      for s in ab['annotation_lineage'] or [] if s['depth']==4}
                chains[k]=dict(PDB={p},sequence={sid},CATH=cath,Pfam=pf,ECOD_H={t[-1] for t in ecod.get(k,{}).get('domain_keys',[])})
    fieldnames=('PDB','sequence','CATH','Pfam','ECOD_H')
    def combined(keys):return {f:set().union(*(chains[k][f] for k in keys)) for f in fieldnames}
    groups={name:combined(keys) for name,keys in train.items()};hist=load(regfile)
    panels={'FVIIa/'+p:combined([k for k in chains if k[0]==p]) for p in sorted(hitids)}
    sys.path.insert(0,str(atlas.RES/'reader'));import mdtraj as md
    replicate={r['protein']:r for r in read_jsonl(atlas.OUT/'replicates.jsonl')};simulated={}
    for n,k in targets.items():
        top=next((atlas.RES/n).glob('*.pdb'));assert sha256(top)==replicate[n]['topology_sha256']
        tr=md.load_pdb(str(top)); ca=tr.topology.select('protein and name CA')
        seq=''.join(tr.topology.atom(int(i)).residue.code for i in ca);sid=old.seq_id(seq);seqs[sid]=seq
        simulated[n]=dict(simulated_sequence_sha256=sid,exact_deposited_sequence=sid in chains[k]['sequence'],length=len(seq))
        vals=combined([k]);vals['sequence'].add(sid);panels['ATLAS/'+n]=vals
    OUT.mkdir(exist_ok=True,parents=True)
    qf=OUT/'panel_sequences.fasta';tf=old.OUT/'e6_targets.fasta';assert sha256(tf)==load(old.OUT/'summary.json')['input_fasta_sha256'][1]
    qids=sorted(set().union(*(v['sequence'] for v in panels.values())))
    text=''.join(f'>{s}\n{seqs[s]}\n' for s in qids)
    if qf.exists():assert qf.read_text()==text
    else:qf.write_text(text,encoding='ascii')
    af=OUT/'mmseqs.tsv'; aligned=defaultdict(set)
    if not af.exists():
        tmp=OUT/'mmseqs.partial.tsv';args=[str(ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'),'easy-search',str(qf),str(tf),str(tmp),str(OUT/'work'),
            '--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
        with (OUT/'mmseqs.log').open('w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
        tmp.replace(af)
    for row in af.read_text().splitlines():
        q,t,pid,aln,qcov,tcov,*_=row.split('\t')
        if (float(pid)>=30 and min(float(qcov),float(tcov))>=.8) or (float(pid)>=40 and int(aln)>=80):aligned[q].add(t)
    summary={}
    for n,query in panels.items():
        by_split={}
        for s,g in groups.items():
            together={f:sorted(query[f]&g[f]) for f in fieldnames}
            together['MMseqs2']=sorted([q,t] for q in query['sequence'] for t in aligned[q]&g['sequence'])
            by_split[s]=dict(overlap=any(together.values()),hits=together)
        summary[n]=dict(against_E6=by_split,historical_Pfam=sorted(query['Pfam']&set(hist['Pfam'])),
            historical_CATH=sorted(query['CATH']&set(hist['CATH'])),observed={f:sorted(v) for f,v in query.items()})
    chemical={}; paths={}
    for pdb in sorted(hitids):
        path=ROOT/'resources/remaining_tasks_20261110/pockets'/(pdb+'.cif');d=MMCIF2Dict(str(path)); paths[pdb]=sha256(path)
        by_ent=defaultdict(list)
        for entity,num,mon in zip(d['_entity_poly_seq.entity_id'],d['_entity_poly_seq.num'],d['_entity_poly_seq.mon_id']):by_ent[entity].append((int(num),mon))
        ch={}
        for eid,kind,authors in zip(d['_entity_poly.entity_id'],d['_entity_poly.type'],d['_entity_poly.pdbx_strand_id']):
            if not kind.lower().startswith('polypeptide'):continue
            residues=sorted(by_ent[eid]);assert len(residues)==len({i for i,_ in residues})
            h=digest('|'.join(mon for _,mon in residues).encode()).hexdigest()
            for c in authors.split(','):ch[c.strip()]=dict(polymer_chemical_sequence_sha256=h,length=len(residues))
        chemical[pdb]=ch
    pairrows=[]
    for r in hits:
        a,h=r['apo'],r['holo']; aseq=chemical[a]['B'];hseq=chemical[h]['H']
        def partners(p,c):return sorted(v['polymer_chemical_sequence_sha256'] for k,v in chemical[p].items() if k!=c)
        pairrows.append(dict(apo=a,holo=h,chemical_target_identical=aseq==hseq,deposited_partner_composition_identical=partners(a,'B')==partners(h,'H'),
            comparison_chains=chemical[a],reference_chains=chemical[h],newly_registered_historical_Pfam_matches=summary['FVIIa/'+a]['historical_Pfam']))
    write_jsonl(OUT/'fviia_constructs.jsonl',pairrows); selected=[n for n in summary if n.startswith('ATLAS/')]
    clean=[n for n in selected if not any(v['overlap'] for v in summary[n]['against_E6'].values())]
    annotated=[n for n in clean if all(summary[n]['observed'][f] for f in ('CATH','ECOD_H'))]
    result=dict(atlas_proteins=len(selected),atlas_no_detected_E6_overlap=clean,atlas_no_overlap_with_CATH_and_ECOD=annotated,simulated_chains=simulated,
        FVIIa_geometry_positive_pairs=len(pairrows),FVIIa_target_chemistry_match=sum(x['chemical_target_identical'] for x in pairrows),
        FVIIa_matching_deposited_partners=sum(x['deposited_partner_composition_identical'] for x in pairrows),FVIIa_current_registry_matches=summary['FVIIa/8QQ6']['historical_Pfam'],
        actual_E6_and_historical_by_panel=summary,raw_RCSB_sha256=source_hash,raw_mmcif_sha256=paths,mmseqs_sha256=sha256(af),reference_sha256=sha256(tf))
    dump(OUT/'summary.json',result)
    print('Family checks',len(clean),len(annotated),'of',len(selected),'ATLAS. FVIIa',result['FVIIa_current_registry_matches'],flush=True)


if __name__=='__main__':run()
