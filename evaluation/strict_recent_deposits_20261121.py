"""Look for independent strict pocket pairs in recent RCSB experimental deposits."""
import json
from unittest.mock import patch

from conformation_grounding.io import ROOT, load, sha256
from evaluation import strict_rcsb_census_20261121 as census
from evaluation import strict_new_reference_siblings_20261121 as siblings
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_recent_deposits_20261121'
EXP,OUT,RES=(ROOT/root/NAME for root in ('experiments','review','resources'))


def run():
    names=(*siblings.earlier.PARENTS,siblings.earlier.NAME,*siblings.PARENTS,siblings.NAME)
    sources=[ROOT/'experiments'/n/'source_sample.json' for n in names]
    taxa=sorted(census.idx.parent.motion.original.TAXA|set(siblings.earlier.CROPS)|{4896,559292,6239})
    origin='Paired experimental deposits first released from 2024 onward, in registered eukaryotic model and crop species'
    def clause(attr,op,value):
        return dict(type='terminal',service='text',parameters=dict(attribute=attr,operator=op,value=value))
    nodes=[clause('rcsb_entity_source_organism.taxonomy_lineage.id','in',list(map(str,taxa))),
           clause('exptl.method','exact_match','X-RAY DIFFRACTION'),clause('rcsb_entry_info.resolution_combined','less_or_equal',2.5),
           clause('rcsb_accession_info.initial_release_date','range',{'from':'2024-01-01','to':'2026-11-21','include_lower':True,'include_upper':True})]
    query=dict(query=dict(type='group',logical_operator='and',nodes=nodes),return_type='entry',request_options=dict(return_all_hits=True))
    freeze(EXP/'source_query.json',query)
    def identifiers():
        url='https://search.rcsb.org/rcsbsearch/v2/query';path=RES/'entry_search.json';receipt=path.with_suffix('.source.json')
        if not path.is_file():
            data=census.idx.api.fetch_json(url,dict(json=json.dumps(query,separators=(',',':'))))
            freeze(path,data);freeze(receipt,dict(url=url,query=query,sha256=sha256(path)))
        assert load(receipt)['query']==query and load(receipt)['sha256']==sha256(path)
        data=load(path);ids={r['identifier'].upper() for r in data['result_set']};assert len(ids)==data['total_count']
        return ids
    original_register=census.register;original_measure=census.family_and_geometry
    def register(exp,_origin,selection):
        seen=original_register(exp,origin,dict(underlying_census=selection,query_sha256=sha256(EXP/'source_query.json'),
            source_code_sha256=sha256(__file__),old_sources={p.relative_to(ROOT).as_posix():sha256(p) for p in sources},
            sampling='Both entries must be in the stated data-release interval. Use only the stated eukaryotic taxa for all protein entities. Apply identical full-chemistry, old-family exclusion, independent domain and ligand/atom geometry rules. Use original ranking, round robin across accessions and ligands within each ECOD set, cap first 64 per set and retain the complete pool. No model predictions used.'))
        for p in sources:seen.update(tuple(sorted((r['apo'],r['holo']))) for r in load(p))
        return seen
    def measure(exp,out,res,entries,_origin):return original_measure(exp,out,res,entries,origin)
    with patch.multiple(census,NAME=NAME,EXP=EXP,OUT=OUT,RES=RES,TAXA=tuple(taxa),EUK=set(taxa),CAP=64,
                        register=register,rcsb_search=identifiers,family_and_geometry=measure),\
         patch.object(census.idx.parent.motion,'TAXA',set(taxa)),patch.object(census.idx.parent.motion.original,'TAXA',set(taxa)):
        census.sample()


if __name__=='__main__':run()
