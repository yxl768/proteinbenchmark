"""Additional deposited specifications in the newly isolated discovery families."""
import argparse
from collections import defaultdict
import json
import re
import numpy as np
from conformation_grounding.io import ROOT,load,dump,sha256
from evaluation import strict_broad_taxa_20261119 as run
from evaluation import cryptobank_pocket_screen_20261117 as source
from evaluation import md_reaudit_pockets_20261114 as original
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_independent_siblings_20261119'
EXP,OUT,RES=[ROOT/d/NAME for d in ['experiments','review','resources']]


def select():
    prior=['strict_broad_taxa_20261119','strict_broad_remaining_20261119']
    included=[ROOT/'experiments'/n/'ecod_qualified_candidates.json' for n in prior]
    qualified=[r for p in included for r in load(p)]
    uids={r['uniprot_id'] for r in qualified}
    files=[ROOT/'experiments'/n/'source_sample.json' for n in prior]
    files += [ROOT/'experiments'/n/'source_sample.json' for n in ['cryptobank_high_resolution_20261117','strict_resolution_remaining_20261118']]
    seen={r['physical_sampling_sha256'] for p in files for r in load(p)}
    for n in ['exclusion_registry.json','excluded_sequences.fasta']:
        p=EXP/n;p.parent.mkdir(parents=True,exist_ok=True)
        b=(ROOT/'experiments/strict_broad_taxa_20261119'/n).read_bytes()
        if p.exists():assert p.read_bytes()==b
        else:p.write_bytes(b)
    freeze(EXP/'selection_protocol.json',dict(
        source=load(source.source.RES/'data_receipt.json'),family_selection_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in included},
        prior_candidates_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in files},
        purpose='Adaptive discovery extension of all8accessions that passed official family isolation in the preceding broader source cohort, regardless of their geometric failure reason. No model outputs have been generated for these families. No prior geometric result or model score selects among their new specifications.',
        acquisition='All author cryptic=true experimental rows with matching full nonempty accessions in this fixed8accession set, both positive resolution<=2.5A. Expanding the earlier1.8A acquisition stratum is declared here; actual atoms, uncertainty and geometry criteria remain unchanged. Exclude old physical specifications and exposed benchmark PDBs. Each complete apo|holo|authorchains|CCD specification is separate, including alternative CCD sites for the same PDB pair.',
        selection='Up to48minimum-SHA physical specifications per accession, SHA-accession round-robin, at most384total. Raw canonical full construct, chemical identity, classified domain coverage, all long partners and official ECOD must requalify before the unchanged CCD-aware preflight and original all-assembly/two-fit/probe/grid/MC geometry.',
        source_accessions=sorted(uids),max_specs_per_accession=48,max_specs=384,
        exclusion_registry_sha256=sha256(EXP/'exclusion_registry.json'),
        geometry_thresholds_unchanged=True,model_generations=0,not_an_independent_new_family_claim=True))
    cols={'rcsb_id','rcsb_id_apo','auth_asym_id','auth_asym_id_apo','ligandId','alphafold','crypticity','uniprot_id','uniprot_id_apo','resolution','resolution_apo'}
    total,col=source.external_columns(cols)
    def cell(name,i):
        levels,codes=col[name];k=int(codes[i]);return levels[k] if k>=0 else ''
    mask=np.ma.filled(col['crypticity'][1],False).astype(bool)&~np.ma.filled(col['alphafold'][1],True).astype(bool)
    for n in ['resolution','resolution_apo']:
        val=np.ma.filled(col[n][1],np.nan);mask&=(val>0)&(val<=2.5)
    for n in ['uniprot_id','uniprot_id_apo']:
        levels,codes=col[n];mask&=np.array([v in uids for v in levels]+[False])[codes]
    excluded=set(load(EXP/'exclusion_registry.json')['PDB']);pool=defaultdict(dict)
    for i in np.flatnonzero(mask):
        uid=cell('uniprot_id',i)
        if uid!=cell('uniprot_id_apo',i):continue
        a,h=[cell(n,i).upper() for n in ['rcsb_id_apo','rcsb_id']]
        ac,hc,lig=[cell(n,i) for n in ['auth_asym_id_apo','auth_asym_id','ligandId']]
        if a==h or a in excluded or h in excluded or not ac or not hc or not lig or lig in original.BUFFERS:continue
        if not all(re.fullmatch('[0-9][A-Z0-9]{3}',p) for p in [a,h]):continue
        key=original.digest('|'.join([a,h,ac,hc,lig]))
        if key in seen:continue
        pool[uid][key]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=uid,physical_sampling_sha256=key,source_row=int(i),
            source_resolutions=[float(col[n][1][i]) for n in ['resolution','resolution_apo']])
    ordered=sorted(pool,key=original.digest);ranked={uid:sorted(pool[uid].values(),key=lambda r:r['physical_sampling_sha256'])[:48] for uid in ordered}
    selected=[ranked[u][d] for d in range(48) for u in ordered if len(ranked[u])>d][:384]
    freeze(EXP/'source_sample.json',selected)
    result=dict(source_rows=total,fixed_accessions=len(uids),eligible_additional_specs=sum(len(v) for v in pool.values()),selected=len(selected),
        selected_accessions=len({r['uniprot_id'] for r in selected}),selected_unordered_PDB_pairs=len({tuple(sorted([r['apo'],r['holo']])) for r in selected}))
    dump(OUT/'selection.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['select','prepare','screen']);a=p.parse_args()
    run.EXP,run.OUT,run.RES=EXP,OUT,RES
    {'select':select,'prepare':run.prepare,'screen':run.screen}[a.step]()
