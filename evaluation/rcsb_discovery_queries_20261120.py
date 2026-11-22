"""Fetch public, checksum-verified RCSB snapshots for the two current discovery cohorts."""
import json
from concurrent.futures import ThreadPoolExecutor
import time
import requests

from conformation_grounding.io import ROOT,load,sha256
from evaluation import strict_family_search_20261120 as base
from evaluation.pocket_family_blind_20261115 import freeze


def fetch_json(url,params):
    last=None
    for attempt in range(4):
        try:
            with requests.Session() as session:
                session.trust_env=attempt%2==1
                res=session.get(url,params=params,timeout=(6,35))
                res.raise_for_status()
                if res.status_code==204:return {}
                obj=res.json()
                if obj.get('errors'):raise ValueError(str(obj['errors']))
                return obj
        except (requests.RequestException,ValueError) as exc:
            last=exc
            if attempt<3:time.sleep(1+attempt)
    raise RuntimeError('Could not fetch '+url) from last


def entries(folder,batch):
    q='{entries(entry_ids:'+json.dumps(batch)+'){'+base.ENTRY_FIELDS+'}}'
    local=folder/(base.original.digest(q)+'.json')
    receipt=local.with_suffix('.source.json')
    if local.is_file():
        assert load(receipt)['sha256']==sha256(local)
    else:
        url='https://data.rcsb.org/graphql'
        value=fetch_json(url,{'query':q})
        assert isinstance(value['data']['entries'],list)
        freeze(local,value)
        freeze(receipt,dict(url=url,method='GET',query=q,sha256=sha256(local)))
    return [e for e in load(local)['data']['entries'] if e]


def search_accession(folder,accession):
    path=folder/(accession+'.json')
    body=dict(query=dict(type='terminal',service='text',parameters=dict(
        attribute='rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession',
        operator='exact_match',value=accession)),return_type='polymer_entity',request_options=dict(return_all_hits=True))
    receipt=path.with_suffix('.source.json')
    if not path.exists():
        url='https://search.rcsb.org/rcsbsearch/v2/query'
        result=fetch_json(url,{'json':json.dumps(body,separators=(',',':'))})
        freeze(path,result)
        freeze(receipt,dict(url=url,method='GET',query=body,sha256=sha256(path)))
    else:assert load(receipt)['sha256']==sha256(path)
    return {r['identifier'].split('_')[0].upper() for r in load(path).get('result_set',[])}


if __name__=='__main__':
    from evaluation import strict_cryptobench_full_20261120 as study
    src=load(study.EXP/'source_sample.json')
    ids=sorted({r[k] for r in src for k in ('apo','holo')})
    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(lambda batch:entries(study.RES/'metadata',batch),[ids[i:i+18] for i in range(0,len(ids),18)]))
    print('PUBLIC_METADATA_RECOVERED',len(ids),flush=True)
