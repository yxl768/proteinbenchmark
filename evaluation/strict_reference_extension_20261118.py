"""Search exact alternative deposits for newly screened, atomically complete reference sites."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from collections import defaultdict
import argparse,json
from urllib.parse import urlencode
from Bio import SeqIO
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from evaluation import cryptobank_pocket_screen_20261117 as source
from evaluation import md_reaudit_pockets_20261114 as original
from evaluation import pocket_family_blind_20261115 as family
from evaluation import pocket_blind_geometry_20261115 as geometry
from evaluation.cryptobank_aperture_20261118 import CASES

EXP=ROOT/'experiments/strict_reference_extension_20261118'
OUT=ROOT/'review/strict_reference_extension_20261118'
RES=ROOT/'resources/strict_reference_extension_20261118'

def prepare():
    prior=[r['candidate'] for p in CASES for r in read_jsonl(p)]
    older=[r['candidate'] for name in ['pocket_family_blind_20261115','pocket_blind_metadata_retry_20261116'] for r in read_jsonl(ROOT/'review'/name/'geometry_cases.jsonl')]
    qs=[q for name in ['aperture_distance_20261116','cryptobank_aperture_20261118'] for q in load(ROOT/'experiments'/name/'questions_private.json')]
    exposed={q['source_candidate_id'] for q in qs}
    reg=load(source.EXP/'exclusion_registry.json');domains=set(reg['CATH']);pfams=set(reg['Pfam']);pdbs=set(reg['PDB'])
    seqs={str(r.seq) for r in SeqIO.parse(str(source.EXP/'excluded_sequences.fasta'),'fasta')}
    for r in prior+older:
        if r['physical_sampling_sha256'] in exposed:
            domains.update(r['conservative_family'][5:].split(','));pfams.update(r['source_pfams']);seqs.add(r['sequence']);pdbs.update([r['apo'],r['holo']])
    audit=load(ROOT/'review/native_cdk2_exact_partners_20261117/family_independence_audit.json')
    for r in audit['checks']:domains.update(r['CATH']);pfams.update(r['Pfam'])
    case,=read_jsonl(ROOT/'review/native_cdk2_exact_partners_20261117/eligible_cases.jsonl')
    for st in case['states'].values():
        from pathlib import Path
        pdbs.add(Path(st['source_path']).stem.upper());seqs.update(c['sequence'] for c in st['chains'])
    reg.update(CATH=sorted(domains),Pfam=sorted(pfams),PDB=sorted(pdbs));family.freeze(EXP/'exclusion_registry.json',reg)
    fasta=EXP/'excluded_sequences.fasta';body=''.join('>'+original.digest(s)+'\n'+s+'\n' for s in sorted(seqs))
    if fasta.exists():assert fasta.read_text()==body
    else:fasta.write_text(body,encoding='ascii')
    limits=load(source.EXP/'protocol.json')['resource_limits']
    family.freeze(EXP/'protocol.json',dict(source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in CASES},exclusion_sha256=sha256(EXP/'exclusion_registry.json'),
        selection='Among the 1066 qualified earlier records, evaluate every unique reference/author chain/ligand after removing all CATH/Pfam/sequence/PDB known to the frozen benchmark and both gate panels, plus both CDK2 partners. Self-pairs are only a reference completeness check. Retain at most three SHA-ranked sites per UniProt. RCSB identity1.0 search; examine all exact new deposited target constructs up to first 128 entries per selected site; include all matching author chains and retain every exclusion. Screen family overlap before reading pair geometry. Do not use model answers.',
        interpretation='Reference-directed discovery. A new family-isolated model blind test requires subsequently frozen eligible pairs and actual held-out responses; self quality checks never provide labels.',resource_limits=limits,
        strict_screen_sha256=sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py')))
    unique={(r['holo'],r['holo_chain'],r['ligand']):r for r in prior}
    refs=defaultdict(list);checks=[]
    for (pdb,chain,lig),r in sorted(unique.items()):
        row=dict(reference=pdb,chain=chain,ligand=lig);checks.append(row)
        if pdb in pdbs or r['sequence'] in seqs or set(r['source_pfams'])&pfams or set(r['conservative_family'][5:].split(','))&domains:
            row.update(reason='current_exposure_registry');continue
        try:
            qc=original.preflight(dict(r,apo=pdb,apo_chain=chain),limits);row['reason']=qc.get('reason')
            if row['reason']=='aperture_below_frozen_margin':refs[r['uniprot_id']].append(r)
        except (ValueError,KeyError,IndexError,AssertionError) as exc:row['reason']=str(exc)
    write_jsonl(OUT/'reference_audit.jsonl',checks)
    sites=[r for rr in refs.values() for r in sorted(rr,key=lambda r:original.digest('|'.join((r['holo'],r['holo_chain'],r['ligand']))))[:3]]
    family.freeze(EXP/'references.json',sites)
    used={(r['apo'],r['apo_chain'],r['holo'],r['holo_chain'],r['ligand']) for r in prior+older}
    previous=ROOT/'experiments';past_sites=set()
    for name in ['pocket_blind_siblings_20261115','pocket_blind_remaining_references_20261115','pocket_blind_remainder_20261116']:
        for p in (previous/name).glob('*.json'):
            if p.name not in ['candidate_deposits.json','candidates.json']:continue
            for r in load(p):past_sites.add((r['apo'],r['holo'],r['holo_chain'],r['ligand']))
    selected={};all_ids=set()
    for r in sites:
        seq=r['sequence'];p=RES/'search'/(original.digest(seq)+'.json')
        payload=dict(query=dict(type='terminal',service='sequence',parameters=dict(evalue_cutoff=.1,identity_cutoff=1.,sequence_type='protein',value=seq)),return_type='polymer_entity',request_options=dict(return_all_hits=True))
        original.fetch('https://search.rcsb.org/rcsbsearch/v2/query?'+urlencode({'json':json.dumps(payload)}),p)
        ids={x['identifier'].split('_')[0] for x in load(p)['result_set']}-pdbs-{r['holo']}
        chosen=sorted((v for v in ids if (v,r['holo'],r['holo_chain'],r['ligand']) not in past_sites),key=original.digest)[:128]
        selected[(r['holo'],r['holo_chain'],r['ligand'])]=chosen;all_ids.update(chosen);all_ids.add(r['holo'])
    entries,_=source.metadata();absent=sorted(all_ids-set(entries));original.RES=RES
    batches=[absent[i:i+25] for i in range(0,len(absent),25)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in pool.map(original.metadata_batch,batches):entries.update({e['rcsb_id']:e for e in batch if e})
    ee={k:entries[k] for k in sorted(all_ids) if k in entries}
    family.freeze(EXP/'source_entries.json',ee);specs=[];reasons=Counter()
    for r in sites:
        for pdb in selected[(r['holo'],r['holo_chain'],r['ligand'])]:
            if pdb not in ee:reasons['metadata_unavailable']+=1;continue
            matches=[]
            for e in ee[pdb]['polymer_entities'] or []:
                tax={t['ncbi_taxonomy_id'] for t in e.get('rcsb_entity_source_organism') or []}
                if e['entity_poly']['rcsb_entity_polymer_type']=='Protein' and source.sequence(e)==r['sequence'] and tax and tax<=original.TAXA and r['uniprot_id'] in (e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []):matches.append(e)
            if not matches:reasons['full_sequence_accession_taxon_mismatch']+=1
            for e in matches:
                for chain in e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']:
                    key=(pdb,chain,r['holo'],r['holo_chain'],r['ligand'])
                    if key in used:reasons['previous_exact_spec']+=1;continue
                    used.add(key);specs.append(dict(r,apo=pdb,apo_chain=chain,target_entity=e['rcsb_polymer_entity_container_identifiers']['entity_id'],physical_sampling_sha256=original.digest('|'.join(key)),family_prescreen='eligible_metadata',source='RCSB exact-sequence reference-directed expansion'))
    family.freeze(EXP/'candidates.json',specs)
    report=dict(unique_earlier_sites=len(unique),reference_reasons=dict(Counter(r['reason'] for r in checks)),passed_sites=sum(map(len,refs.values())),selected_sites=len(sites),search_target_and_reference_ids=len(all_ids),records_found=len(ee),eligible_specs=len(specs),metadata_exclusions=dict(reasons))
    dump(OUT/'selection.json',report);print(json.dumps(report),flush=True)

def compute(spec):
    geometry.EXP=EXP;geometry.OUT=OUT
    return geometry.compute(spec)

def screen():
    family.EXP=geometry.EXP=EXP;family.OUT=geometry.OUT=OUT
    family.family_audit();entries=load(EXP/'source_entries.json')
    original.RES=RES/'coverage';family.freeze(original.RES/'metadata/all.json',{'data':{'entries':list(entries.values())}})
    geometry.qualify();source.EXP=EXP;source.OUT=OUT
    specs=source.partner_check(load(EXP/'qualified_candidates.json'),entries)
    def fetch(pdb):original.fetch('https://files.rcsb.org/download/'+pdb+'.cif',original.RAW/(pdb+'.cif'))
    ids={r[k] for r in specs for k in ('holo','apo')}
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,sorted(ids)))
    rows=[];measure=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,res in enumerate(pool.map(compute,specs),1):
            row=res['row'];rows.append(row);measure.extend(dict(m,candidate_id=row['candidate']['physical_sampling_sha256']) for m in res['measurements'])
            if i%50==0:print('GEOMETRY',i,'/',len(specs),flush=True)
    write_jsonl(OUT/'geometry_cases.jsonl',rows);write_jsonl(OUT/'measurements.jsonl',measure)
    positives=[r for r in rows if r['classification']!='evidence_insufficient']
    technical=[r for r in rows if r.get('reason','').startswith(('HTTPError:','OSError:','PermissionError:','Timeout:','ConnectionError:'))]
    assert not technical
    report=dict(complete=len(rows)==len(specs),evaluated_specs=len(rows),unique_pairs=len({tuple(sorted([r['candidate']['apo'],r['candidate']['holo']])) for r in rows}),domain_sets=sorted({r['candidate']['conservative_family'] for r in rows}),positive_specs=len(positives),sensitivity_measurements=len(measure),reasons=dict(Counter(r.get('reason','measured') for r in rows)),unresolved_technical=0,model_calls=0)
    dump(OUT/'summary.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['prepare','screen']);a=p.parse_args();(prepare if a.step=='prepare' else screen)()
