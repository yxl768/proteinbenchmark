"""Independent source inventory for interfaces; not automatic task-label approval."""
import csv
import hashlib
import random
from collections import Counter
import gemmi
from .geometry import read_chain,column
from .io import ROOT,load,fetch,dump,read_jsonl,write_jsonl,sha256,stamp
from .probe_controls import validate_split

def inventory(path,reference):
    structure=gemmi.read_structure(str(path)); chain_info={}
    for chain in structure[0]:
        try: chain_info[chain.name]=read_chain(path,{'kind':'auth','chain':chain.name})
        except ValueError: continue
    structure.transform_to_assembly(str(reference['assembly']),gemmi.HowToNameCopiedChain.AddNumber)
    polymers=[]; unsupported=[]
    for chain in structure[0]:
        origins=[name for name in chain_info if chain.name.startswith(name) and chain.name[len(name):].isdigit()]
        if len(origins)!=1:
            if any(r.entity_type==gemmi.EntityType.Polymer for r in chain): unsupported.append(chain.name)
            continue
        parsed=chain_info[origins[0]]; sequence=parsed['sequence']
        polymers.append({'assembly_chain':chain.name,'origin_auth_chain':origins[0],
                         'sequence':sequence,'sequence_sha256':hashlib.sha256(sequence.encode()).hexdigest(),
                         'full_length':len(sequence),'CA_coverage':len(parsed['coords'])/len(sequence)})
    target=next((r for r in polymers if r['assembly_chain']==reference['chain']),None)
    if target is None: raise ValueError('Target assembly chain not uniquely resolved')
    if unsupported: raise ValueError('Unsupported/chemically ambiguous polymer chains in assembly: '+','.join(unsupported))
    return {'target':target,'protein_chains':polymers,'composition':dict(Counter(r['sequence_sha256'] for r in polymers)),
            'assembly_id':str(reference['assembly'])}

def main():
    output=ROOT/'experiments/interface_source_inventory_v1'
    if output.exists(): raise SystemExit('Source inventory is immutable')
    split=validate_split(); protected_ids={p for r in split if r['split']=='test_candidate' for p in r['pdb_ids']}
    protected_sequences={r['sequence_group_id'] for r in split if r['split']=='test_candidate'}
    source=ROOT/'data_manifest/upstream/promise_protein-induced.csv'
    metadata=load(source.with_suffix('.csv.source.json'))
    if sha256(source)!=metadata['sha256']: raise ValueError('Pinned source manifest changed')
    with source.open(encoding='utf-8') as stream: rows=list(csv.DictReader(stream))
    eligible=[r for r in rows if not ({r['pdb_a'].upper(),r['pdb_b'].upper()}&protected_ids)]
    random.Random(20261008).shuffle(eligible); chosen=eligible[:16]
    output.mkdir(parents=True)
    dump(output/'selection.json',{'source_sha256':sha256(source),'seed':20261008,'requested_candidates':16,
        'source_rows':len(rows),'excluded_protected_PDB_rows':len(rows)-len(eligible),'chosen':chosen,
        'rule':'first16 fixed-seed shuffled protein-induced source rows excluding existing test-candidate PDB accessions; no model scores'})
    audit=[]
    for index,row in enumerate(chosen,1):
        record={'candidate_id':f'interface_inventory_{index:03d}','source_row':row,'states':{}}
        try:
            for state in ('A','B'):
                lower=state.lower(); pdb=row['pdb_'+lower].upper(); path=ROOT/'structures/raw'/f'{pdb}.cif'
                if path.exists() and not path.with_suffix('.cif.source.json').exists(): raise ValueError('Unproven existing raw cache; will not replace')
                fetch(f'https://files.rcsb.org/download/{pdb}.cif',path)
                reference={'kind':'assembly','assembly':row['asm_'+lower],'chain':row['chain_'+lower]}
                record['states'][state]=inventory(path,reference)
                record['states'][state]['raw_sha256']=sha256(path)
            a,b=record['states']['A'],record['states']['B']
            if a['target']['sequence']!=b['target']['sequence']: record['status']='excluded_full_target_sequence_mismatch'
            elif a['target']['sequence_sha256'] in protected_sequences: record['status']='excluded_target_sequence_in_frozen_test_candidate'
            elif a['composition']!=b['composition']: record['status']='excluded_partner_sequence_or_stoichiometry_mismatch'
            elif len(a['protein_chains'])<=1: record['status']='excluded_no_protein_partner'
            elif any(n>1 for n in a['composition'].values()): record['status']='candidate_equivalent_chain_mapping_requires_audit'
            else: record['status']='candidate_matched_unique_protein_composition_requires_atom_and_homology_audit'
        except Exception as error: record['status']='source_or_chemistry_audit_failed'; record['error']={'type':type(error).__name__,'message':str(error)}
        audit.append(record); write_jsonl(output/'candidate_audit.jsonl',audit)
        print(index,record['status'],flush=True)
    summary={'created_at_utc':stamp(),'source':'pinned ProMiSE protein-induced manifest','source_rows':len(rows),
        'screened_candidates':len(chosen),'status_counts':dict(Counter(r['status'] for r in audit)),
        'GPU_hours':0,'language_model_calls':0,'formal_test_scored':False,
        'limits':'Source category alone does not establish identical partners. This is candidate inventory, not interface benchmark or label approval. Any new candidate needs chemistry, local completeness, chain-mapping and full family-isolation audit before experimental use.'}
    dump(output/'summary.json',summary); dump(output/'results.lock.json',{'files':{p.name:sha256(p) for p in output.iterdir() if p.is_file()}})
    print(summary)

if __name__=='__main__': main()
