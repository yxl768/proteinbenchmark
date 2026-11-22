"""Resolve retired CATH entry identifiers against official current wwPDB holdings."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import requests
from conformation_grounding.io import ROOT,load,sha256
from evaluation import strict_public_pairs_20261122 as public
from evaluation.native_family_packet_20261115 import freeze


def run():
    name='strict_metabolic_aperture_homologs_20261122'
    exp,out,res=(ROOT/d/name for d in ('experiments','review','resources'))
    rule=load(exp/'homolog_rule.json');target=set(rule['target_domain_to_pfam'])
    table=public.siblings.recovered.release.RES/'cath-domain-list.txt'
    assert sha256(table)==rule['released_CATH']
    chains=defaultdict(set)
    for line in table.open(encoding='ascii'):
        c=line.split()
        if len(c)>5 and c[1] in ('1','2','3','4','6'):chains[c[0][:4].upper(),c[0][4]].add('.'.join(c[1:5]))
    expected={p for (p,ch),s in chains.items() if ','.join(sorted(s)) in target}
    found={r['rcsb_id'] for f in (res/'cath_metadata').glob('*.json') if '.source.' not in f.name for r in load(f)['data']['entries'] if r}
    gaps=sorted(expected-found)
    def check(i):
        url='https://data.rcsb.org/rest/v1/holdings/status/'+i;resp=requests.get(url,timeout=35);resp.raise_for_status()
        s=resp.json();assert s['rcsb_id']==i and s['rcsb_repository_holdings_combined']['status']=='REMOVED'
        return dict(pdb=i,url=url,record=s)
    with ThreadPoolExecutor(max_workers=4) as ex:meta=list(ex.map(check,gaps))
    freeze(out/'historical_deposit_status.json',meta)
    replacements={r['record']['rcsb_repository_holdings_combined'].get('id_code_replaced_by_latest') for r in meta}-{None}
    additional=replacements-expected
    info=public.census.entry_metadata(res/'replacement_metadata',additional) if additional else {}
    assert info.keys()==additional
    audit={}
    for p,e in info.items():
        prot=[v for v in e['polymer_entities'] or [] if v['entity_poly']['rcsb_entity_polymer_type']=='Protein']
        audit[p]=dict(polymer_entities=len(prot),taxa=[v['ncbi_taxonomy_id'] for t in prot for v in t['rcsb_entity_source_organism'] or []],
            accessions=[v for t in prot for v in t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []],
            resolution=e['rcsb_entry_info']['resolution_combined'],methods=[m['method'] for m in e['exptl']])
    freeze(out/'replacement_summary.json',dict(released=len(expected),current=len(found),retired=gaps,replacements=sorted(replacements),
        already_enumerated=sorted(replacements&expected),additional_current=audit,statuses=sha256(out/'historical_deposit_status.json')))
    print('REPLACEMENTS',len(gaps),len(replacements),audit)


if __name__=='__main__':run()
