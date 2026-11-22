"""Audit all unused author-chain pairings in a frozen family-screened pool."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from Bio import SeqIO
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from evaluation import pocket_family_blind_20261115 as family
from evaluation import pocket_blind_geometry_20261115 as geometry
from evaluation import md_reaudit_pockets_20261114 as parent

EXP=ROOT/'experiments/pocket_other_chains_20261117';OUT=ROOT/'review/pocket_other_chains_20261117'
def compute(spec):
    geometry.EXP=EXP;geometry.OUT=OUT
    return geometry.compute(spec)
def main():
    old=ROOT/'experiments/pocket_family_blind_20261115';source=old/'qualified_candidates.json';seeds=load(source)
    entries={};source_files={}
    for p in (parent.RES/'metadata').glob('*.json'):
        if p.name.endswith('.source.json'):continue
        entries.update({e['rcsb_id']:e for e in load(p)['data']['entries'] if e});source_files[p.relative_to(ROOT).as_posix()]=sha256(p)
    candidates={}
    for r in seeds:
        assert set(r['source_taxonomy_ids'])<=parent.TAXA
        a=next(e for e in entries[r['apo']]['polymer_entities'] if r['apo_chain'] in e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids'])
        h=next(e for e in entries[r['holo']]['polymer_entities'] if r['holo_chain'] in e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids'])
        for ac,hc in product(sorted(a['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']),sorted(h['rcsb_polymer_entity_container_identifiers']['auth_asym_ids'])):
            if (ac,hc)==(r['apo_chain'],r['holo_chain']):continue
            key=parent.digest('|'.join((r['apo'],r['holo'],ac,hc,r['ligand'])))
            candidates[key]=dict(r,apo_chain=ac,holo_chain=hc,physical_sampling_sha256=key,parent_specification=r['physical_sampling_sha256'],family_prescreen='eligible_metadata')
    rows=sorted(candidates.values(),key=lambda r:r['physical_sampling_sha256']);assert len(rows)==199
    family.freeze(EXP/'candidates.json',rows)
    # Previous aperture model exposure must not become a new family-blind pocket test.
    questions=load(ROOT/'experiments/aperture512_20261116/questions_private.json')
    registry=load(old/'exclusion_registry.json');added_CATH=set();added_Pfam=set();ann={}
    for pdb in sorted({s['pdb_id'] for q in questions for s in q['source_states'].values()}):
        d=family.mappings(pdb);added_CATH.update(d.get('CATH',{}));added_Pfam.update(d.get('Pfam',{}))
        ann[pdb]=sha256(family.RES/'mappings'/(pdb+'.json'))
    registry['CATH']=sorted(set(registry['CATH'])|added_CATH);registry['Pfam']=sorted(set(registry['Pfam'])|added_Pfam)
    registry['additional_exposure']='All eight aperture questions already model-scored; exclude all associated deposited domain keys, sequences and PDBs.'
    registry['PDB']=sorted(set(registry['PDB'])|set(ann));registry['aperture_metadata_sha256']=ann
    family.freeze(EXP/'exclusion_registry.json',registry)
    seqs={str(r.seq) for r in SeqIO.parse(str(old/'excluded_sequences.fasta'),'fasta')}|{q['sequence'] for q in questions}
    fasta=EXP/'excluded_sequences.fasta';text=''.join('>'+parent.digest(s)+'\n'+s+'\n' for s in sorted(seqs))
    if fasta.exists():assert fasta.read_text()==text
    else:fasta.write_text(text)
    protocol=dict(date='2026-11-17',selection='All199 additional author-chain combinations of135 previously qualified specifications. Full pool frozen before new geometry. These are chain specifications, not199 independent pairs or families.',
        scope='Adaptive curation to address first-chain missing/ambiguous atoms. No imputation, chain truncation, threshold relaxation, or outcome-based stopping.',
        parent_qualified_sha256=sha256(source),source_metadata_sha256=source_files,exclusion_registry_sha256=sha256(EXP/'exclusion_registry.json'),excluded_sequences_sha256=sha256(fasta),
        strict_screen_sha256=sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py'),resource_limits=load(old/'protocol.json')['resource_limits'],script_sha256=sha256(__file__),
        family_rules='Reapply all parent sequence homology, CATH/Pfam and>=80percent target/long-partner coverage rules to each actual chain; newly exposed aperture families added to exclusions.',
        model_outputs_used_for_selection=False,positive_QA_requires_blind_freeze=True)
    family.freeze(EXP/'protocol.json',protocol)
    family.EXP=geometry.EXP=EXP;family.OUT=geometry.OUT=OUT
    family.family_audit();geometry.qualify()
    selected=load(EXP/'qualified_candidates.json');result=[];measures=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,r in enumerate(pool.map(compute,selected),1):
            result.append(r['row']);measures.extend(dict(m,candidate_id=r['row']['candidate']['physical_sampling_sha256']) for m in r['measurements'])
            if i%10==0 or r['row']['classification']!='evidence_insufficient':print('OTHER_CHAIN_SCREEN',i,'/',len(selected),'positive',sum(x['classification']!='evidence_insufficient' for x in result),flush=True)
    write_jsonl(OUT/'geometry_cases.jsonl',result);write_jsonl(OUT/'geometry_sensitivity.jsonl',measures)
    positive=[r for r in result if r['classification']!='evidence_insufficient']
    summary=dict(complete=len(result)==len(selected),candidate_chain_specifications=len(rows),qualified_geometry_specs=len(result),strict_positive_specifications=len(positive),strict_positive_families=sorted({r['candidate']['conservative_family'] for r in positive}),sensitivity_measurements=len(measures),reasons=dict(Counter(r.get('reason','measured') for r in result)),model_generations=0,thresholds_unchanged=True,aperture_exposures_excluded=True)
    dump(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
