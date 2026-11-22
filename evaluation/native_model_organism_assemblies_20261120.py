"""Screen jointly modeled laboratory, plant and yeast assemblies for new interface pairs."""
import inspect
import json
import copy
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256
from evaluation import native_complete_deposits_20261120 as repo
from evaluation.pocket_family_blind_20261115 import freeze

NAME='native_model_organism_assemblies_20261120'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
TAXA={4932,559292,3702,4530,4577,3055,3562,83333,511145,224308}


def main():
    original=load(repo.EXP/'protocol.json')
    query=original['query']
    for node in query['query']['nodes']:
        p=node['parameters']
        if p['attribute']=='rcsb_entry_info.resolution_combined':p['value']=3.0
        if p['attribute']=='rcsb_entity_source_organism.ncbi_scientific_name':
            p.update(attribute='rcsb_entity_source_organism.ncbi_taxonomy_id',value=sorted(TAXA))
    old_pairs={tuple(sorted((r['A'],r['B']))) for cohort in ['native_new_complexes_20261120',repo.NAME]+
               [f'native_model_system_siblings_{i}_20261120' for i in range(3)]
               for r in load(ROOT/'experiments'/cohort/'candidate_pairs.json')}
    yeast=read_jsonl(ROOT/'review/native_stable_diffraction_20261120/family_audit.jsonl')[0]
    prior_pfam=set(original['previous_native_Pfam'])|{f for c in yeast['checks'] for f in c['Pfam']}
    source_code=inspect.getsource(repo.run)
    body=source_code[source_code.index('    entries={}'):source_code.index("    dump(OUT/'summary.json'")]
    needle='    pairs=[];poolcount=0'
    assert body.count(needle)==1
    body=body.replace(needle,'    known.update(old_pairs)\n'+needle)
    freeze(EXP/'protocol.json',dict(query=query,all_partner_taxa=sorted(TAXA),previous_native_Pfam=sorted(prior_pfam),
        previous_pairs=sorted([list(p) for p in old_pairs]),prior_source=sha256(repo.EXP/'protocol.json'),
        prior_geometry_implementation=sha256(repo.__file__),implementation_sha256=sha256(EXP/'registered_source.py'),
        selection='All currently searchable entries with two distinct protein entities, both partners from the named laboratory, yeast and plant taxa, no unmodeled deposited polymer residues, experimental resolution <=3.0 A. Exclude previous native Pfam including yeast cytochrome c/peroxidase, and all previously examined native physical pairs. Group by identical deposited chemical and canonical constructs for both partners; max twelve SHA-selected deposits per identical group. Frozen all-copy native input and 7/9 A contact-change rules remain unchanged. Require separate family audits before admitting additional families.'))
    execution_query=copy.deepcopy(query)
    for node in execution_query['query']['nodes']:
        p=node['parameters']
        if p['attribute']=='rcsb_entity_source_organism.ncbi_taxonomy_id':
            p.update(attribute='rcsb_entity_source_organism.taxonomy_lineage.id',value=list(map(str,p['value'])))
    freeze(EXP/'query_amendment.json',dict(query=execution_query,reason='RCSB rejected the original direct taxonomy attribute (HTTP 400). Use the searchable full-lineage ID field with string values to enumerate a superset. Verify the exact numeric source taxon for each deposited partner during the unchanged metadata filter.',
        source='https://search.rcsb.org/structure-search-attributes.html',frozen_protocol_sha256=sha256(EXP/'protocol.json'),corrected_implementation_sha256=sha256(__file__)))
    path=RES/'search.json'
    if not path.is_file():
        freeze(path,repo.api.fetch_json('https://search.rcsb.org/rcsbsearch/v2/query',{'json':json.dumps(execution_query,separators=(',',':'))}))
    source=load(path);ids=sorted({x['identifier'] for x in source.get('result_set',[])})
    assert len(ids)==source.get('total_count',0)
    freeze(EXP/'source.json',dict(ids=ids,source_sha256=sha256(path)))
    print('MODELED_ASSEMBLIES',len(ids),flush=True)
    ns=dict(repo.__dict__,OUT=OUT,EXP=EXP,RES=RES,ids=ids,TAXA=TAXA,old_pf=prior_pfam,old_pairs=old_pairs)
    exec(compile('def screen():\n'+body+'    return report\n','<registered full-assembly and geometric controls>','exec'),ns)
    result=ns['screen']()
    dump(OUT/'summary.json',result);print('NATIVE_SCREEN',json.dumps(result),flush=True)


if __name__=='__main__':main()
