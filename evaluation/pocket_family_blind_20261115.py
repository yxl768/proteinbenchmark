"""Prospective family-isolation screen; geometry and QA stay locked until isolation."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess

import requests
from Bio import SeqIO

from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation import md_reaudit_pockets_20261114 as parent

EXP=ROOT/'experiments/pocket_family_blind_20261115'
OUT=ROOT/'review/pocket_family_blind_20261115'
RES=ROOT/'resources/pocket_family_blind_20261115'
JOINT=ROOT/'review/release_completion_20261025/joint_split_v3'


def freeze(path,value):
    if path.exists():assert load(path)==value,str(path)
    else:dump(path,value)


def prepare():
    members=read_jsonl(JOINT/'members.jsonl')
    known_ids={m['dataset_root']+'::'+m['pair_id'] for m in members}
    e6=read_jsonl(ROOT/'experiments/e6_adapter_20261111/development.jsonl')
    assert {r['pair_id'] for r in e6}<=known_ids
    pdbs={p.upper() for m in members for p in m['pdb_ids']}
    cath={k[-1] for m in members for k in m['domain_keys'] if k[0]=='CATH'}
    pfams={'PF00068','PF00439','PF00042','PF00061','PF07654'}
    annotation_sources={}
    for p in (ROOT/'resources/rcsb_annotations').glob('*.json'):
        if p.name.endswith('.source.json') or p.stem.split('_')[0].upper() not in pdbs:continue
        d=load(p);pfams.update(x['rcsb_pfam_accession'] for x in (d.get('pfams') or []))
        pfams.update(x['annotation_id'] for x in d.get('rcsb_polymer_entity_annotation',[]) if x.get('type')=='Pfam')
        annotation_sources[p.relative_to(ROOT).as_posix()]=sha256(p)
    # Every known historical benchmark family is excluded, stronger than train/dev-only.
    cath.update(['2.60.40.10','2.40.128.20','1.10.490.10'])
    old_sequences={str(r.seq) for r in SeqIO.parse(str(JOINT/'all_sequences.fasta'),'fasta')}
    for path in [ROOT/'review/remaining_tasks_20261110/heteromers/selected_cases.jsonl',ROOT/'review/remaining_tasks_20261110/bovine_insulin_AB/selected_cases.jsonl',ROOT/'review/remaining_tasks_20261113/atcase/selected_cases.jsonl',ROOT/'review/native_family_expansion_20261115/eligible_cases.jsonl']:
        for c in read_jsonl(path):
            for s in c['states'].values():old_sequences.update(ch['sequence'] for ch in s['chains'])
    registry=dict(scope='Exclude all754 historical benchmark members, including train/development/test candidates, all E6 training/validation pairs, plus already exposed pocket/native families. Prior negative geometry-only candidates are not automatically benchmark development examples.',
        historical_members=len(members),e6_pairs_verified=len({r['pair_id'] for r in e6}),CATH=sorted(cath),Pfam=sorted(pfams),PDB=sorted(pdbs),
        joint_members_sha256=sha256(JOINT/'members.jsonl'),e6_development_sha256=sha256(ROOT/'experiments/e6_adapter_20261111/development.jsonl'),annotation_sha256=annotation_sources)
    freeze(EXP/'exclusion_registry.json',registry)
    fasta=EXP/'excluded_sequences.fasta';text=''.join('>'+hashlib.sha256(s.encode()).hexdigest()+'\n'+s+'\n' for s in sorted(old_sequences))
    if fasta.exists():assert fasta.read_text()==text
    else:fasta.write_text(text)
    pairs=load(ROOT/'experiments/md_reaudit_20261114/apobind_expansion/source_pair_sample.json')
    entries={};metadata_files={}
    for path in sorted((parent.RES/'metadata').glob('*.json')):
        if path.name.endswith('.source.json'):continue
        body=load(path);entries.update({e['rcsb_id']:e for e in body['data']['entries'] if e})
        metadata_files[path.relative_to(ROOT).as_posix()]=sha256(path)
    used=set()
    for path in [parent.EXP/'candidates.json',ROOT/'experiments/md_reaudit_20261114/apobind_expansion/candidates.json']:
        used.update(r['physical_sampling_sha256'] for r in load(path))
    specs={};filtered=Counter()
    for pair in pairs:
        a,h=entries.get(pair['apo']),entries.get(pair['holo'])
        if not a or not h:continue
        for re,te in product(h.get('polymer_entities') or [],a.get('polymer_entities') or []):
            rx,tx=re.get('entity_poly') or {},te.get('entity_poly') or {}
            taxes={s['ncbi_taxonomy_id'] for e in (re,te) for s in e.get('rcsb_entity_source_organism') or []}
            seq=''.join(rx.get('pdbx_seq_one_letter_code_can','').split())
            if rx.get('rcsb_entity_polymer_type')!='Protein' or tx.get('rcsb_entity_polymer_type')!='Protein' or not taxes or not taxes<=parent.TAXA:continue
            if seq!=''.join(tx.get('pdbx_seq_one_letter_code_can','').split()) or not 30<=len(seq)<=800:continue
            rc,tc=re['rcsb_polymer_entity_container_identifiers'],te['rcsb_polymer_entity_container_identifiers']
            rchain,tchain=sorted(rc['auth_asym_ids'])[0],sorted(tc['auth_asym_ids'])[0]
            uid='|'.join(sorted(rc.get('uniprot_ids') or ['entry_'+pair['holo']+'_'+rc['entity_id']]))
            pf={p['rcsb_pfam_accession'] for e in (re,te) for p in e.get('pfams') or []}
            for lig in h.get('nonpolymer_entities') or []:
                code=lig['pdbx_entity_nonpoly']['comp_id']
                if code in parent.BUFFERS:continue
                key=parent.digest('|'.join((pair['apo'],pair['holo'],tchain,rchain,code)))
                if key in used:continue
                reason='eligible_metadata'
                if pair['apo'] in pdbs or pair['holo'] in pdbs:reason='prior_benchmark_PDB'
                elif pf&pfams:reason='prior_benchmark_or_exposed_Pfam'
                elif seq in old_sequences:reason='prior_exact_sequence'
                filtered[reason]+=1
                specs[key]=dict(**pair,apo_chain=tchain,holo_chain=rchain,ligand=code,uniprot_id=uid,
                    title=re['rcsb_polymer_entity']['pdbx_description'],physical_sampling_sha256=key,source_taxonomy_ids=sorted(taxes),
                    source_pfams=sorted(pf),source_sequence_length=len(seq),sequence=seq,reference_entity=rc['entity_id'],target_entity=tc['entity_id'],family_prescreen=reason)
    selected=sorted(specs.values(),key=lambda r:r['physical_sampling_sha256'])
    protocol=dict(date='2026-11-15',stage='Prospective family isolation before new geometry and model outputs',
        selection='All unmeasured physical specifications from the frozen APObind remaining pool, unchanged natural-source whitelist, exact canonical sequence metadata and nonbuffer ligand rules. No positive/outcome-driven stopping.',
        exclusion='Any known PDB, exact sequence, shared Pfam or CATH with frozen exclusion registry, or MMseqs global30percent identity/80percent both coverage or local40percent identity/80 residues. Unknown CATH in either state stays unresolved. All known historical benchmark families excluded conservatively.',
        geometry='Use unchanged CCD-aware preflight and crossfamily_pockets examine including all assemblies, two fits, six probe/grid settings, aperture>.5A, primary volume>=50A3 and20percent, endpoint and MC direction agreement. No threshold relaxation.',
        blind='Only family-isolated strictly positive samples may receive new blinded model requests. Old positives and prior model-scored families cannot be relabeled as blind. Geometry-only failures remain screening exclusions.',
        old_positive_model_results_used_for_selection=False,output_repair=False,thresholds_frozen=True,
        exclusion_registry_sha256=sha256(EXP/'exclusion_registry.json'),excluded_sequences_sha256=sha256(fasta),
        source_pair_sample_sha256=sha256(ROOT/'experiments/md_reaudit_20261114/apobind_expansion/source_pair_sample.json'),
        source_metadata_sha256=metadata_files,strict_screen_sha256=sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py'),
        resource_limits=load(ROOT/'experiments/md_reaudit_20261114/apobind_expansion/protocol.json')['resource_limits'],
        total_unmeasured_specs=len(selected),metadata_reasons=dict(filtered),script_sha256=sha256(__file__))
    freeze(EXP/'protocol.json',protocol);freeze(EXP/'candidates.json',selected)
    print('FROZEN',len(selected),'REASONS',dict(filtered),flush=True)


def mappings(pdb):
    path=RES/'mappings'/(pdb+'.json')
    if not path.exists():
        url='https://www.ebi.ac.uk/pdbe/api/mappings/'+pdb.lower()
        r=requests.get(url,timeout=40);r.raise_for_status();value=r.json();path.parent.mkdir(parents=True,exist_ok=True);dump(path,value)
        dump(path.with_suffix('.source.json'),dict(url=url,sha256=sha256(path)))
    return load(path)[pdb.lower()]


def family_audit():
    specs=load(EXP/'candidates.json');registry=load(EXP/'exclusion_registry.json')
    remaining=[r for r in specs if r['family_prescreen']=='eligible_metadata']
    seqs={parent.digest(r['sequence']):r['sequence'] for r in remaining}
    OUT.mkdir(parents=True,exist_ok=True)
    fasta=OUT/'candidate_sequences.fasta';fasta.write_text(''.join('>'+k+'\n'+s+'\n' for k,s in sorted(seqs.items())))
    align=OUT/'candidate_vs_excluded.tsv';hits=set()
    if seqs:
        args=[str(ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'),'easy-search',str(fasta),str(EXP/'excluded_sequences.fasta'),str(align),str(OUT/'mmseqs_work'),'--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
        if not align.exists():
            with (OUT/'mmseqs.log').open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
        for line in align.read_text().splitlines():
            a,b,pid,length,qcov,tcov,*_=line.split('\t');pid=float(pid)/100
            if (pid>=.3 and min(float(qcov),float(tcov))>=.8) or (pid>=.4 and int(length)>=80):hits.add(a)
    needing=[r for r in remaining if parent.digest(r['sequence']) not in hits]
    ids=sorted({r[k] for r in needing for k in ('apo','holo')});metadata={};errors={}
    def get(pdb):
        try:return pdb,mappings(pdb),None
        except (requests.RequestException,ValueError,KeyError) as exc:return pdb,None,repr(exc)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(pdb,value,error) in enumerate(pool.map(get,ids),1):
            if error:errors[pdb]=error
            else:metadata[pdb]=value
            if i%20==0:print('DOMAIN_METADATA',i,'/',len(ids),flush=True)
    audit=[];eligible=[]
    for spec in specs:
        row=dict(candidate_id=spec['physical_sampling_sha256'],apo=spec['apo'],holo=spec['holo'],uniprot_id=spec['uniprot_id'],status=spec['family_prescreen'])
        if row['status']=='eligible_metadata':
            if parent.digest(spec['sequence']) in hits:row['status']='sequence_homology_to_prior_benchmark'
            elif any(p not in metadata for p in (spec['apo'],spec['holo'])):row['status']='domain_metadata_unresolved'
            else:
                sets=[];pfs=[]
                for pdb,chain in [(spec['apo'],spec['apo_chain']),(spec['holo'],spec['holo_chain'])]:
                    d=metadata[pdb]
                    sets.append({key for key,value in d.get('CATH',{}).items() if any(m.get('chain_id')==chain for m in value['mappings'])})
                    pfs.append({key for key,value in d.get('Pfam',{}).items() if any(m.get('chain_id')==chain for m in value['mappings'])})
                row.update(CATH_by_state=[sorted(s) for s in sets],Pfam_by_state=[sorted(s) for s in pfs])
                if not all(sets) or sets[0]!=sets[1]:row['status']='CATH_missing_or_discordant'
                elif set.union(*sets)&set(registry['CATH']):row['status']='prior_benchmark_CATH'
                elif set.union(*pfs)&set(registry['Pfam']):row['status']='prior_benchmark_Pfam_from_PDBe'
                else:
                    row['status']='family_isolated_candidate';eligible.append(dict(spec,conservative_family='CATH:'+','.join(sorted(sets[0]))))
        audit.append(row)
    write_jsonl(OUT/'family_audit.jsonl',audit)
    freeze(EXP/'family_isolated_candidates.json',eligible)
    summary=dict(candidates=len(specs),status_counts=dict(Counter(r['status'] for r in audit)),sequence_homolog_keys=len(hits),domain_entries=len(metadata),metadata_errors=errors,
        family_isolated_candidates=len(eligible),conservative_family_count=len({r['conservative_family'] for r in eligible}),
        model_outputs=0,strict_positive_labels_not_yet_measured=True,prior_families_reused_as_blind=False)
    dump(OUT/'family_summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','family']);a=p.parse_args()
    prepare() if a.mode=='prepare' else family_audit()
