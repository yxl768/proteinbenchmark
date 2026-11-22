"""Independent mmCIF checks for the new supersessions and six ambiguous ligand sites."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256
from evaluation.md_reaudit_pockets_20261114 import RAW,fetch

NAME='strict_family_search_20261120'


@lru_cache(maxsize=18)
def document(pdb):return MMCIF2Dict(str(RAW/(pdb+'.cif')))


def full_chemical_construct(pdb,auth):
    d=document(pdb)
    entities={e for c,e,n in zip(d['_atom_site.auth_asym_id'],d['_atom_site.label_entity_id'],d['_atom_site.label_seq_id']) if c==auth and n.isdigit()}
    entity,=entities; seq=defaultdict(set)
    for e,n,residue in zip(d['_entity_poly_seq.entity_id'],d['_entity_poly_seq.num'],d['_entity_poly_seq.mon_id']):
        if e==entity:seq[int(n)].add(residue)
    assert sorted(seq)==list(range(1,max(seq)+1))
    ordered=[sorted(seq[i]) for i in sorted(seq)]
    return dict(residues=len(ordered),entity=entity,sequence_sha256=hashlib.sha256(json.dumps(ordered,separators=(',',':')).encode('ascii')).hexdigest())


def main():
    exp=ROOT/'experiments'/NAME; out=ROOT/'review'/NAME
    pairs=[s for s in load(exp/'source_sample.json') if s['cohort']=='supersessions']
    geometries=read_jsonl(out/'geometry_cases.jsonl')
    ids=sorted({r[k] for r in pairs for k in ('apo','holo')}|{r['candidate']['holo'] for r in geometries})
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda p:fetch('https://files.rcsb.org/download/'+p+'.cif',RAW/(p+'.cif')),ids))
    raw={p:sha256(RAW/(p+'.cif')) for p in ids}; construct=[]; atoms=[]
    for r in pairs:
        states={k:full_chemical_construct(r[k],r[k+'_chain']) for k in ('apo','holo')}
        construct.append(dict(id=r['physical_sampling_sha256'],pair=[r['holo'],r['apo']],states=states,
                              exact_match=states['apo']['sequence_sha256']==states['holo']['sequence_sha256']))
    for result in geometries:
        if result.get('reason')!='ValueError:ambiguous_ligand_atoms':continue
        s=result['candidate'];i=s['ligand_instance'];d=document(s['holo']);bad_alt=bad_occ=total=0;occup=[]
        fields=('auth_asym_id','label_asym_id','auth_seq_id','pdbx_PDB_ins_code','label_comp_id','type_symbol','label_alt_id','occupancy','pdbx_PDB_model_num')
        for auth,label,n,ins,code,element,alt,oc,model in zip(*(d['_atom_site.'+f] for f in fields)):
            if (auth,label,n,code,model)!=(i['auth_chain'],i['label_asym_id'],str(i['auth_seq_id']),i['CCD'],'1'): continue
            if ('' if ins in ('.','?') else ins.strip())!=i['insertion_code'].strip() or element.upper() in ('H','D'):continue
            total+=1;bad_alt+=alt not in ('.','?');bad_occ+=abs(float(oc)-1)>1e-6;occup.append(float(oc))
        assert total==len(i['atom_names']) and (bad_alt or bad_occ)
        atoms.append(dict(site=s['site_sampling_sha256'],reference=s['holo'],target=s['apo'],ligand=i['CCD'],
                          reference_instance=[i['auth_chain'],i['label_asym_id'],i['auth_seq_id'],i['insertion_code'].strip()],
                          atom_records=total,alternate_position_records=bad_alt,nonunit_occupancy_records=bad_occ,occupancy_range=[min(occup),max(occup)]))
    summary=dict(parser='Bio.PDB.MMCIF2Dict, original _entity_poly_seq and _atom_site records',sources_sha256=raw,
                 replacement_pairs_checked=len(construct),exact_construct_matches=sum(r['exact_match'] for r in construct),
                 ambiguous_site_requests_confirmed=len(atoms),unique_reference_ligand_instances=len({(r['reference'],tuple(r['reference_instance'])) for r in atoms}),
                 with_alternative_coordinates=sum(bool(r['alternate_position_records']) for r in atoms),with_nonunit_occupancy=sum(bool(r['nonunit_occupancy_records']) for r in atoms),
                 pairs=construct,sites=atoms)
    dump(out/'independent_exclusions.json',summary)
    print({k:v for k,v in summary.items() if k not in ('pairs','sites','sources_sha256')},flush=True)


if __name__=='__main__':main()
