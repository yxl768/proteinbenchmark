"""Bounded next high-resolution stratum; unchanged strict-pocket definitions."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import json
import re

from Bio import SeqIO
import numpy as np

from conformation_grounding.io import ROOT, load, dump, read_jsonl, sha256, write_jsonl
from evaluation import cryptobank_pocket_screen_20261117 as source
from evaluation import cryptobank_resolution_extension_20261117 as previous
from evaluation import pocket_family_blind_20261115 as family
from evaluation import pocket_blind_geometry_20261115 as geometry
from evaluation import md_reaudit_pockets_20261114 as original

NAME = 'strict_resolution_remaining_20261118'
EXP, OUT, RES = [ROOT / d / NAME for d in ['experiments','review','resources']]
OLD = ROOT / 'experiments/cryptobank_high_resolution_20261117'


def select():
    admission = ROOT / 'review/development_remaining_admission_20261118/admission.lock.json'
    assert admission.exists(), 'Finish the concurrent development admission before freezing exclusions'
    registry = load(ROOT / 'experiments/strict_reference_extension_20261118/exclusion_registry.json')
    seqs = {str(r.seq) for r in SeqIO.parse(str(ROOT / 'experiments/strict_reference_extension_20261118/excluded_sequences.fasta'),'fasta')}
    for name in ['development_extension_20261118','development_remaining_20261118','development_remaining_recovery_20261118']:
        path = ROOT / 'datasets' / name / 'data_manifest/pilot_manifest.jsonl'
        if not path.exists():
            continue
        for m in read_jsonl(path):
            c = m['source_candidate']
            for k in ['CATH','Pfam']:
                registry[k] = sorted(set(registry[k]) | set(c[k]))
            registry['PDB'] = sorted(set(registry['PDB']) | {c['pdb_A'],c['pdb_B']})
            seqs.add(m['sequence'])
    family.freeze(EXP / 'exclusion_registry.json', registry)
    body = ''.join('>'+original.digest(s)+'\n'+s+'\n' for s in sorted(seqs))
    p = EXP / 'excluded_sequences.fasta'
    if p.exists():
        assert p.read_text('ascii') == body
    else:
        p.write_text(body,encoding='ascii')
    old_sample = load(OLD / 'source_sample.json')
    accessions = {r['uniprot_id'] for r in old_sample}
    old_pairs = {(r['uniprot_id'],tuple(sorted([r['apo'],r['holo']]))) for r in old_sample}
    # Keep the exact original archive intersection, even if fresh metadata is cached later.
    known = set()
    for path, expected in load(OLD / 'selection_protocol.json')['original_metadata_sha256'].items():
        p = ROOT / path
        assert sha256(p) == expected
        known.update(e['rcsb_id'] for e in load(p)['data']['entries'] if e)
    family.freeze(EXP / 'selection_protocol.json', dict(
        source=load(source.source.RES / 'data_receipt.json'),
        original_selection_sha256=sha256(OLD/'selection_protocol.json'),
        previous_sample_sha256=sha256(OLD/'source_sample.json'),
        completed_development_admission_sha256=sha256(admission),
        exclusion_registry_sha256=sha256(EXP/'exclusion_registry.json'),
        selection='Same 71 accession source stratum and original metadata-intersection definition as the first high-resolution cohort. Both experimental, source crypticity true, positive resolutions <=1.8 A. Exclude prior unordered accession/PDB pairs and all current benchmark/development PDBs. One minimum-hash physical specification per unordered pair; at most 24 next SHA-ranked pairs per accession, SHA-accession round-robin, maximum 768 new specifications.',
        geometry='Original whole chemical sequence, CCD/full-heavy-atom, fixed aperture, volume, endpoint/MC, all assembly/two fit/probe/grid rules unchanged. No source crypticity labels treated as ground truth.',
        isolation='Exclude all known benchmark, native and geometric gate families plus all completed additional development families; CATH/Pfam/MMseqs and official ECOD audit before geometry.',
        scope='Prospective additional discovery stratum. Geometry outcomes and model answers are not selection inputs. No independent family or blind-QA claim until separately qualified.'))
    columns={'rcsb_id','rcsb_id_apo','auth_asym_id','auth_asym_id_apo','ligandId','alphafold','crypticity','uniprot_id','uniprot_id_apo','resolution','resolution_apo'}
    total,col=source.external_columns(columns)
    def cell(name,i):
        levels,codes=col[name];k=int(codes[i]);return levels[k] if k>=0 else ''
    mask=np.ma.filled(col['crypticity'][1],False).astype(bool)&~np.ma.filled(col['alphafold'][1],True).astype(bool)
    for name in ['resolution','resolution_apo']:
        values=np.ma.filled(col[name][1],np.nan);mask &= (values>0)&(values<=1.8)
    for name in ['uniprot_id','uniprot_id_apo']:
        levels,codes=col[name];mask &= np.array([v in accessions for v in levels]+[False])[codes]
    def flags(name,ids):
        levels,codes=col[name];return np.array([v.upper() in ids for v in levels]+[False])[codes]
    mask &= ~(flags('rcsb_id',known)&flags('rcsb_id_apo',known))
    mask &= ~(flags('rcsb_id',set(registry['PDB']))|flags('rcsb_id_apo',set(registry['PDB'])))
    pool=defaultdict(dict)
    for i in np.flatnonzero(mask):
        uid=cell('uniprot_id',i)
        if uid!=cell('uniprot_id_apo',i):continue
        a,h=[cell(n,i).upper() for n in ['rcsb_id_apo','rcsb_id']]
        ac,hc,lig=[cell(n,i) for n in ['auth_asym_id_apo','auth_asym_id','ligandId']]
        pair=tuple(sorted([a,h]))
        if a==h or (uid,pair) in old_pairs or not all(re.fullmatch('[0-9][A-Z0-9]{3}',v) for v in [a,h]):continue
        if not ac or not hc or not lig or lig in original.BUFFERS:continue
        key=original.digest('|'.join([a,h,ac,hc,lig]))
        old=pool[uid].get(pair)
        if old is None or key<old['physical_sampling_sha256']:
            pool[uid][pair]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=uid,
                physical_sampling_sha256=key,source_row=int(i),
                source_resolutions=[float(col[n][1][i]) for n in ['resolution','resolution_apo']])
    ranked={uid:sorted(v.values(),key=lambda r:r['physical_sampling_sha256']) for uid,v in pool.items()}
    selected=[]
    for depth in range(24):
        for uid in sorted(ranked,key=original.digest):
            if depth<len(ranked[uid]) and len(selected)<768:selected.append(ranked[uid][depth])
    family.freeze(EXP/'source_sample.json',selected)
    result=dict(source_rows=total,remaining_pairs=sum(map(len,ranked.values())),
        accessions_with_remaining_pairs=len(ranked),selected=len(selected),selected_accessions=len({r['uniprot_id'] for r in selected}))
    dump(OUT/'selection.json',result);print(json.dumps(result),flush=True)


def prepare():
    # Reuse actual original metadata and full-construct checks without changing the prior batch.
    previous.EXP,previous.OUT,previous.RES=EXP,OUT,RES
    source.EXP=EXP
    parent_protocol=load(ROOT/'experiments/cryptobank_pocket_20261117/protocol.json')
    # prepare reads these two immutable settings from its parent, then replaces the same file.
    previous.prepare_parent_limits = parent_protocol
    # Its generic preparer expects the source protocol at source.EXP. A separate immutable parent
    # directory supplies the updated registry without introducing a self-referential lock.
    parent=RES/'preparation_parent'
    parent.mkdir(parents=True,exist_ok=True)
    for n in ['exclusion_registry.json','excluded_sequences.fasta']:
        dest=parent/n;body=(EXP/n).read_bytes()
        if dest.exists():assert dest.read_bytes()==body
        else:dest.write_bytes(body)
    family.freeze(parent/'protocol.json',parent_protocol)
    source.EXP=parent
    previous.prepare()


def compute(spec):
    geometry.EXP,geometry.OUT=EXP,OUT
    return geometry.compute(spec)


def compute_cohort(args):
    exp,out,spec=args
    from pathlib import Path
    geometry.EXP,geometry.OUT=Path(exp),Path(out)
    return geometry.compute(spec)


def screen():
    from conformation_grounding import release_domain_reaudit as ecod
    family.EXP=geometry.EXP=EXP;family.OUT=geometry.OUT=OUT
    family.family_audit()
    entries=load(EXP/'original_entries.json')
    original.RES=RES/'coverage'
    family.freeze(original.RES/'metadata/snapshot.json',{'data':{'entries':list(entries.values())}})
    geometry.qualify();source.EXP,source.OUT=EXP,OUT
    specs=source.partner_check(load(EXP/'qualified_candidates.json'),entries)
    registry=load(EXP/'exclusion_registry.json')
    mappings=ecod.official_chain_mapper(set(entries)|set(registry['PDB']))
    excluded={tuple(k) for m in read_jsonl(ROOT/'splits/release_joint_v3/members.jsonl') for k in m['domain_keys'] if k[0]=='ECOD_OFFICIAL_H'}
    for (pdb,ch),value in mappings.items():
        if pdb in registry['PDB']:excluded.update(tuple(k) for k in value['domain_keys'])
    # An explicitly declared task-transfer cohort may permit domains confined to
    # the historical held-out partition. Other cohorts omit this option.
    permitted={tuple(k) for k in registry.get('ECOD_permitted_historical_keys',[])}
    excluded-=permitted
    audit=[];kept=[]
    for r in specs:
        sets=[{tuple(k) for k in mappings.get((r[p],r[c]),{}).get('domain_keys',[])} for p,c in [('apo','apo_chain'),('holo','holo_chain')]]
        reason='pass'
        if not all(sets) or sets[0]!=sets[1]:reason='official_ECOD_missing_or_discordant'
        elif set.union(*sets)&excluded:reason='official_ECOD_prior_overlap'
        audit.append(dict(candidate_id=r['physical_sampling_sha256'],reason=reason,ECOD_by_state=[sorted(s) for s in sets]))
        if reason=='pass':kept.append(r)
    write_jsonl(OUT/'official_ECOD_audit.jsonl',audit);family.freeze(EXP/'ecod_qualified_candidates.json',kept)
    measure()


def measure():
    assert sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py')==load(EXP/'protocol.json')['strict_screen_sha256']
    kept=load(EXP/'ecod_qualified_candidates.json')
    audit=read_jsonl(OUT/'official_ECOD_audit.jsonl')
    specs=load(EXP/'partner_qualified_candidates.json')
    ids=sorted({r[k] for r in kept for k in ['apo','holo']})
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda pdb:original.fetch('https://files.rcsb.org/download/'+pdb+'.cif',original.RAW/(pdb+'.cif')),ids))
    from evaluation.cryptobench_alternates_20261113 import CCD,fetch as fetch_ccd
    for code in sorted({c for r in kept for c in r['ligand'].split(',') if re.fullmatch('[A-Za-z0-9]{1,3}',c)}):
        fetch_ccd('https://files.rcsb.org/ligands/download/'+code+'.cif',CCD/(code+'.cif'))
    rows=[];measure=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs=[(str(EXP),str(OUT),r) for r in kept]
        for i,result in enumerate(pool.map(compute_cohort,jobs),1):
            row=result['row'];rows.append(row)
            measure.extend(dict(m,candidate_id=row['candidate']['physical_sampling_sha256']) for m in result['measurements'])
            if i%20==0:print('STRICT_REMAINING',i,'/',len(kept),flush=True)
    write_jsonl(OUT/'geometry_cases.jsonl',rows);write_jsonl(OUT/'measurements.jsonl',measure)
    positive=[r for r in rows if r['classification']!='evidence_insufficient']
    result=dict(complete=len(rows)==len(kept),selected=len(load(EXP/'source_sample.json')),
        metadata_eligible=len(load(EXP/'candidates.json')),partner_qualified=len(specs),ecod_qualified=len(kept),
        official_ECOD_reasons=dict(Counter(r['reason'] for r in audit)),
        positive_specs=len(positive),positive_domain_sets=sorted({r['candidate']['conservative_family'] for r in positive}),
        sensitivity_measurements=len(measure),reasons=dict(Counter(r.get('reason','measured') for r in rows)),
        metadata_unresolved=load(OUT/'family_summary.json')['status_counts'].get('domain_metadata_unresolved',0),
        model_generations=0,thresholds_unchanged=True)
    dump(OUT/'summary.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['select','prepare','screen','resume']);args=p.parse_args()
    {'select':select,'prepare':prepare,'screen':screen,'resume':measure}[args.step]()
