"""Prospective discovery cohort for the frozen fixed-site opening benchmark."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

from Bio import SeqIO
import numpy as np
import requests

from conformation_grounding import release_domain_reaudit as ecod
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import cryptobank_pocket_screen_20261117 as bank
from evaluation import fixed_roi_blind_20261119 as continuous
from evaluation import md_reaudit_pockets_20261114 as original
from evaluation import pocket_blind_geometry_20261115 as coverage
from evaluation import pocket_family_blind_20261115 as family
from evaluation import strict_fixed_site_20261119 as site
from evaluation import strict_unselected_states_20261119 as measure

NAME = 'strict_family_search_20261120'
EXP, OUT, RES = (ROOT / d / NAME for d in ('experiments', 'review', 'resources'))
BASE = ROOT / 'experiments/strict_unselected_final_20261119'
EXPOSURE = ROOT / 'experiments/fixed_roi_blind_qa_20261119/family_exposure.json'
REPLACEMENTS = ROOT / 'review/followup_20261120/obsolete_sources.json'
ACCESSIONS = ['P00915','Q9UKK9','Q9LS02','Q9BVM4','P38636','O95931','P38894',
              'Q99418','Q9VAK8','P04807','P35557','P00560','P00924','P02787',
              'P19080','Q9FBN7','P0AEX9']
PER_ACCESSION = 32
FROZEN = family.freeze


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def prior_lists():
    plan = ROOT / 'experiments/strict_unselected_states_20261119/selection_protocol.json'
    paths = {ROOT / p for p in load(plan)['prior_sources_sha256']}
    for name in ('strict_unselected_states_20261119','strict_unselected_remaining_20261119',BASE.name):
        paths.add(ROOT / 'experiments' / name / 'source_sample.json')
    paths.update((ROOT/'experiments/md_reaudit_20261114').glob('apobind*/source_pair_sample.json'))
    paths.update((ROOT/'experiments/remaining_tasks_20261113').glob('*pocket*candidates.json'))
    paths.update((ROOT/'experiments/remaining_tasks_20261113').glob('cryptobench*candidates.json'))
    paths.update((ROOT/'experiments/remaining_tasks_20261114').glob('pocket*/candidates.json'))
    return sorted(paths)


def register_exposure():
    registry = load(BASE / 'exclusion_registry.json')
    pdbs, pfams, cath = (set(registry[k]) for k in ('PDB','Pfam','CATH'))
    sequences = {str(r.seq) for r in SeqIO.parse(BASE/'excluded_sequences.fasta','fasta')}
    six = load(EXPOSURE)['families']
    assert len(six) == 6 and sha256(EXPOSURE) == '91222544be3828e7461bf115c5b8ed486a2f9622666b83c396e697fa24be8dd1'
    explicit_ecod = set()
    for case in six:
        pdbs.update(case['pdbs'])
        cath.update(case['conservative_family'].removeprefix('CATH:').split(','))
        pfams.update(case['target_Pfam'])
        for protein in case['proteins']:
            sequences.add(protein['sequence'])
            pfams.update(protein['source_Pfam'])
            explicit_ecod.update(map(tuple,protein['ECOD_official_H']))
            annotated = family.mappings(protein['pdb'])
            for key in ('CATH','Pfam'):
                for k, value in annotated.get(key,{}).items():
                    if any(m['chain_id'] in protein['chains'] for m in value['mappings']):
                        (cath if key=='CATH' else pfams).add(k)
    native = ROOT/'review/native_cdk2_exact_partners_20261117'
    for record in read_jsonl(native/'eligible_cases.jsonl'):
        for s in record['states'].values():
            pdbs.add(Path(s['source_path']).stem.upper())
            sequences.update(c['sequence'] for c in s['chains'])
    for c in load(native/'family_independence_audit.json')['checks']:
        cath.update(c['CATH']); pfams.update(c['Pfam'])
    gates = ROOT/'experiments/cryptobank_aperture_20261118/questions_private.json'
    for g in load(gates):
        sequences.add(g['sequence'])
        for s in g['source_states'].values():
            pdbs.add(s['pdb_id'])
            ann = family.mappings(s['pdb_id'])
            cath.update(ann.get('CATH',{})); pfams.update(ann.get('Pfam',{}))
    registry.update(PDB=sorted(pdbs),Pfam=sorted(pfams),CATH=sorted(cath),
                    explicit_ECOD_H=sorted(map(list,explicit_ecod)),
                    additional_exposure_files={relative(p):sha256(p) for p in
                    [EXPOSURE,native/'eligible_cases.jsonl',native/'family_independence_audit.json',gates]})
    FROZEN(EXP/'exclusion_registry.json',registry)
    text=''.join(f'>{original.digest(s)}\n{s}\n' for s in sorted(sequences))
    fasta=EXP/'excluded_sequences.fasta'
    if fasta.exists(): assert fasta.read_text('ascii')==text
    else: fasta.write_text(text, encoding='ascii')
    return registry


def source_rows(path):
    data=load(path)
    return data.get('candidates',[]) if isinstance(data,dict) else data


def select():
    paths=prior_lists(); registry=register_exposure()
    replacements={d['old_PDB']:d['superseded_by'] for d in load(REPLACEMENTS)['entries']}
    FROZEN(EXP/'selection_protocol.json',dict(
        original_plan_sha256=sha256(next(ROOT.glob('*Benchmark研究方案_20261006.md'))),
        prior_sources={relative(p):sha256(p) for p in paths}, supersessions_sha256=sha256(REPLACEMENTS),
        family_registry_sha256=sha256(EXP/'exclusion_registry.json'), sequence_registry_sha256=sha256(EXP/'excluded_sequences.fasta'),
        source_receipt=load(bank.source.RES/'data_receipt.json'), search_accessions=ACCESSIONS, maximum_per_accession=PER_ACCESSION,
        acquisition='All old source rows involving the four official supersessions, retaining the original partner, author chains and nominated CCD. Revalidate current deposited metadata and source resolution. Independently search the source archive for new unordered pairs of the listed cellular proteins, including additional constructs of research model organisms. Both source resolutions in (0,1.8] A, experimental pairs, exact matched UniProt, single nonbuffer and non-solvent CCD. For each accession/pair prioritize author crypticity then minimum physical SHA, and at most 32 pairs per accession by that same order. Selection uses source metadata only. Source enrichment is for discovery; label and model-blind qualification depend on independent frozen tests.',
        isolation='Exclude prior sampled unordered pairs on the extension, and all registered PDB/sequence/Pfam/CATH/MMseqs/ECOD overlaps for both cohorts. All target and folded partner family checks precede geometry. Unassigned domains remain unresolved.',
        geometry='Use the previously audited explicit ligand-instance preflight, original full-grid classifier and chemical review. Freeze each site before coordinate tests. Separate source duplicates, missing annotation, exclusions, technical errors and strict labels.',
        implementation_sha256=sha256(measure.__file__), explicit_site_kernel_sha256=sha256(site.__file__),
        classifier_sha256=sha256(site.original.__file__), selection_code_sha256=sha256(__file__)))
    previous=set(); revised={}
    for p in paths:
        for row in source_rows(p):
            if not isinstance(row,dict) or not {'apo','holo'}<=row.keys(): continue
            a,h=row['apo'],row['holo']; previous.add(tuple(sorted((a,h))))
            if not {a,h}&replacements.keys() or 'physical_sampling_sha256' not in row: continue
            new=dict(row,apo=replacements.get(a,a),holo=replacements.get(h,h),cohort='supersessions',
                     original_pair=[a,h],original_physical_sha256=row['physical_sampling_sha256'])
            k=original.digest('|'.join(new[n] for n in ('apo','holo','apo_chain','holo_chain','ligand')))
            revised[k]=dict(new,physical_sampling_sha256=k)
    assert len(revised)==8
    previous.update(tuple(sorted((r['apo'],r['holo']))) for r in revised.values())
    columns={'rcsb_id','rcsb_id_apo','auth_asym_id','auth_asym_id_apo','ligandId','alphafold','crypticity',
             'uniprot_id','uniprot_id_apo','resolution','resolution_apo'}
    n, col = bank.external_columns(columns)
    def field(name,i):
        levels,codes=col[name]; k=int(codes[i]); return levels[k] if k>=0 else ''
    mask=~np.ma.filled(col['alphafold'][1],True).astype(bool)
    for name in ('resolution','resolution_apo'):
        val=np.ma.filled(col[name][1],np.nan); mask &= (val>0)&(val<=1.8)
    for name in ('uniprot_id','uniprot_id_apo'):
        levels,codes=col[name]; mask &= np.array([v in ACCESSIONS for v in levels]+[False])[codes]
    pool=defaultdict(dict); seen_pdb=set(registry['PDB']); buffers=original.BUFFERS|continuous.SOLVENT_CODES
    for i in np.flatnonzero(mask):
        uid=field('uniprot_id',i); a,h=[field(k,i).upper() for k in ('rcsb_id_apo','rcsb_id')]
        ac,hc,lig=[field(k,i) for k in ('auth_asym_id_apo','auth_asym_id','ligandId')]; pair=tuple(sorted((a,h)))
        if uid!=field('uniprot_id_apo',i) or a==h or {a,h}&seen_pdb or pair in previous: continue
        if not ac or not hc or lig in buffers or not re.fullmatch('[A-Za-z0-9]{1,3}',lig):continue
        if not all(re.fullmatch('[0-9][A-Z0-9]{3}',p) for p in pair): continue
        key=original.digest('|'.join((a,h,ac,hc,lig))); label=bool(np.ma.filled(col['crypticity'][1][i],False))
        order=(not label,key,int(i)); old=pool[uid].get(pair)
        if old and order>=old[0]: continue
        row=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=uid,source_row=int(i),
                 physical_sampling_sha256=key,source_crypticity=label,cohort='model_organism_extension',
                 source_resolutions=[float(col[k][1][i]) for k in ('resolution','resolution_apo')])
        pool[uid][pair]=(order,row)
    selected=list(revised.values())
    for uid in ACCESSIONS:
        selected.extend(row for _,row in sorted(pool[uid].values(),key=lambda x:x[0])[:PER_ACCESSION])
    selected.sort(key=lambda r:r['physical_sampling_sha256'])
    assert len(selected)==len({r['physical_sampling_sha256'] for r in selected})
    FROZEN(EXP/'source_sample.json',selected)
    dump(OUT/'selection.json',dict(archive_rows=n,prior_unordered_pairs=len(previous)-len(revised),
        specifications_by_cohort=dict(Counter(r['cohort'] for r in selected)),eligible_unseen_pool={u:len(pool[u]) for u in ACCESSIONS},
        selected_by_accession=dict(Counter(r['uniprot_id'] for r in selected))))
    print('SOURCE_FROZEN',len(selected),dict(Counter(r['cohort'] for r in selected)),flush=True)


ENTRY_FIELDS='''rcsb_id struct{title} exptl{method} rcsb_entry_info{resolution_combined}
polymer_entities{rcsb_polymer_entity{pdbx_description} rcsb_polymer_entity_container_identifiers{entity_id asym_ids auth_asym_ids uniprot_ids}
entity_poly{pdbx_seq_one_letter_code_can pdbx_seq_one_letter_code rcsb_entity_polymer_type}
rcsb_entity_source_organism{ncbi_taxonomy_id ncbi_scientific_name} pfams{rcsb_pfam_accession rcsb_pfam_description}}
nonpolymer_entities{pdbx_entity_nonpoly{comp_id name}}'''


def fetch_entries(batch):
    query='{entries(entry_ids:'+json.dumps(batch)+'){'+ENTRY_FIELDS+'}}'
    local=RES/'metadata'/(original.digest(query)+'.json')
    if not local.is_file():
        url='https://data.rcsb.org/graphql'
        response=requests.post(url,json={'query':query},timeout=(10,45)); response.raise_for_status()
        result=response.json()
        if result.get('errors'): raise ValueError(result['errors'])
        FROZEN(local,result); FROZEN(local.with_suffix('.source.json'),dict(url=url,query=query,sha256=sha256(local)))
    else: assert load(local.with_suffix('.source.json'))['sha256']==sha256(local)
    return [e for e in load(local)['data']['entries'] if e]


def ecod_keys(mapping,pdb,chain):
    return set(map(tuple,mapping.get((pdb,chain),{}).get('domain_keys',[])))


def metadata():
    selected=load(EXP/'source_sample.json'); registry=load(EXP/'exclusion_registry.json')
    seqs={str(r.seq) for r in SeqIO.parse(EXP/'excluded_sequences.fasta','fasta')}
    ids=sorted({r[k] for r in selected for k in ('apo','holo')})
    entries={}
    with ThreadPoolExecutor(max_workers=3) as executor:
        for batch in executor.map(fetch_entries,[ids[i:i+20] for i in range(0,len(ids),20)]):
            entries.update((e['rcsb_id'],e) for e in batch)
    FROZEN(EXP/'original_entries.json',entries)
    mapping=ecod.official_chain_mapper(set(ids)|set(registry['PDB']))
    excluded=set(map(tuple,registry['explicit_ECOD_H']))
    for m in read_jsonl(ROOT/'splits/release_joint_v3/members.jsonl'):
        excluded.update(tuple(k) for k in m['domain_keys'] if k[0]=='ECOD_OFFICIAL_H')
    for (p,_), value in mapping.items():
        if p in registry['PDB']: excluded.update(map(tuple,value['domain_keys']))
    FROZEN(EXP/'excluded_ECOD_H.json',sorted(map(list,excluded)))
    FROZEN(EXP/'protocol.json',dict(selection_sha256=sha256(EXP/'selection_protocol.json'),
        selected_sha256=sha256(EXP/'source_sample.json'),metadata_sha256=sha256(EXP/'original_entries.json'),
        resource_limits=load(BASE/'protocol.json')['resource_limits'],strict_screen_sha256=load(BASE/'protocol.json')['strict_screen_sha256']))
    audits=[]; retained=[]
    for s in selected:
        pair=(s['holo'],s['apo']); chains=(s['holo_chain'],s['apo_chain']); reasons=[]
        item=dict(cohort=s['cohort'],uniprot_id=s['uniprot_id'],pair=list(pair),candidate_id=s['physical_sampling_sha256'],reasons=reasons)
        audits.append(item)
        if not all(p in entries for p in pair): reasons.append('current_entry_unavailable'); continue
        if set(pair)&set(registry['PDB']): reasons.append('prior_benchmark_PDB')
        resolutions=[entries[p]['rcsb_entry_info']['resolution_combined'] or [] for p in pair]; item['current_resolutions']=resolutions
        if not all(values and 0<min(values)<=1.8 for values in resolutions): reasons.append('resolution_outside_source_stratum')
        target=[]; tax=set(); partner_keys=[]
        for p,ch in zip(pair,chains):
            entities=[e for e in entries[p]['polymer_entities'] if e['entity_poly']['rcsb_entity_polymer_type']=='Protein']
            hits=[e for e in entities if ch in e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
            if len(hits)==1:
                e=hits[0]; target.append(e)
                species={v['ncbi_taxonomy_id'] for v in e['rcsb_entity_source_organism'] or [] if isinstance(v.get('ncbi_taxonomy_id'),int)}
                if not species or s['uniprot_id'] not in (e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []):reasons.append('accession_or_taxonomy_mismatch')
                tax.update(species)
            else: reasons.append('author_chain_unresolved')
            for e in entities:
                authors=e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']
                if ch not in authors and len(bank.sequence(e))>=80:
                    partner_keys.append(ecod_keys(mapping,p,sorted(authors)[0]))
        ks=[ecod_keys(mapping,p,ch) for p,ch in zip(pair,chains)]
        item['ECOD_H_by_state']=[sorted(keys) for keys in ks]
        item['ECOD_H_partners']=[sorted(keys) for keys in partner_keys]
        if not all(ks) or ks[0]!=ks[1]: reasons.append('official_ECOD_missing_or_discordant')
        if any(k&excluded for k in ks+partner_keys):reasons.append('official_ECOD_prior_overlap')
        if any(not k for k in partner_keys):reasons.append('official_ECOD_partner_unresolved')
        if s['ligand'] not in {e['pdbx_entity_nonpoly']['comp_id'] for e in entries[pair[0]]['nonpolymer_entities'] or []}: reasons.append('nominated_CCD_absent_in_reference')
        if len(target)!=2: continue
        a,b=target; seq=bank.sequence(a)
        chemical=[''.join(e['entity_poly']['pdbx_seq_one_letter_code'].split()) for e in target]
        if seq!=bank.sequence(b) or chemical[0]!=chemical[1] or not 30<=len(seq)<=800: reasons.append('deposited_sequence_or_length')
        pf={d['rcsb_pfam_accession'] for e in target for d in e['pfams'] or []}
        if seq in seqs or pf&set(registry['Pfam']):reasons.append('prior_exact_sequence_or_Pfam')
        if reasons: continue
        retained.append(dict(s,source='Prospective strict family search 20261120, '+s['cohort'],sequence=seq,
            source_sequence_length=len(seq),source_pfams=sorted(pf),source_taxonomy_ids=sorted(tax),
            title=a['rcsb_polymer_entity']['pdbx_description'],family_prescreen='eligible_metadata',
            reference_entity=a['rcsb_polymer_entity_container_identifiers']['entity_id'],
            target_entity=b['rcsb_polymer_entity_container_identifiers']['entity_id']))
    write_jsonl(OUT/'metadata_audit.jsonl',audits); FROZEN(EXP/'candidates.json',retained)
    print('METADATA_COMPLETE',len(entries),len(retained),'of',len(selected),flush=True)


def qualify_and_measure():
    protocol=load(EXP/'selection_protocol.json'); assert sha256(site.__file__)==protocol['explicit_site_kernel_sha256']
    family.EXP=coverage.EXP=bank.EXP=measure.EXP=EXP
    family.OUT=coverage.OUT=bank.OUT=measure.OUT=OUT
    family.family_audit()
    entries=load(EXP/'original_entries.json'); original.RES=RES/'coverage'
    FROZEN(original.RES/'metadata/snapshot.json',{'data':{'entries':list(entries.values())}})
    coverage.qualify()
    retained=bank.partner_check(load(EXP/'qualified_candidates.json'),entries)
    audit={a['candidate_id']:a for a in read_jsonl(OUT/'metadata_audit.jsonl')}
    assert all(not audit[s['physical_sampling_sha256']]['reasons'] for s in retained)
    FROZEN(EXP/'ecod_qualified_candidates.json',retained)
    measure.measure()


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['select','metadata','measure'])
    {'select':select,'metadata':metadata,'measure':qualify_and_measure}[parser.parse_args().stage]()
