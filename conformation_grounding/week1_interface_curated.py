"""Exploratory, fixed small HIV-protease source panel after the ProMiSE census."""
import argparse
import itertools
from collections import Counter
from pathlib import Path
from . import week1_interface_followup as interface
from .week1_interface_expansion import homodimer_aware_questions
from .io import ROOT,dump,load,read_jsonl,write_jsonl,sha256,stamp

BASE=interface.OUT
OUT=BASE/'curated_hiv_protease'
ACCESSIONS=['1HHP','1HSG','1HVR','1HXB','3HVP']
ORIGINAL_MATCH=interface.match_partners

def safe_match(a,b,target_a,target_b):
    for chains,target in ((a,target_a),(b,target_b)):
        copies=Counter(c['sequence'] for c in chains.values())
        if copies[chains[target]['sequence']]>1:
            interface.checked(len(chains)==2 and len(copies)==1,'ambiguous_repeated_target_in_mixed_or_higher_oligomer')
    return ORIGINAL_MATCH(a,b,target_a,target_b)

def prepare():
    interface.checked(not OUT.exists(),'Curated panel already frozen')
    protected,_=interface.guards(); OUT.mkdir(parents=True)
    selection={'frozen_at_utc':stamp(),'accessions':ACCESSIONS,'pair_rule':'All 10 unordered combinations of this fixed five-entry panel, source order; assembly1,targetA1. No label/model-based selection or reweighting.',
      'source_pages':{p:'https://www.rcsb.org/structure/'+p for p in ACCESSIONS},
      'reason':'Publicly characterized HIV-1 protease homodimer provides an exploratory alternative after 577 pinned ProMiSE source rows yielded no strict same-target/same-partner pair. This is a selected single-family feasibility panel, not representative sampling.',
      'primary_recheck':{'1HHP':'Unliganded HIV-1 BRU protease, author assembly1 C2 A2,99residues; DOI10.1016/0300-9084(91)90169-2.',
        '1HSG':'RCSB protein entity HIV-1 protease,99residues,A/B, inhibitor L-735524; use raw entity chemistry, not a title typo.',
        '1HVR':'RCSB cyclic-urea inhibitor HIV protease structure; potential modifications must be excluded by raw chemical metadata.',
        '1HXB':'RCSB HIV-1 proteinase complexed with RO31-8959; DOI10.1021/jm00115a028.',
        '3HVP':'RCSB/Science1989 DOI10.1126/science.2548279 explicitly describes Cys replaced by ABA; retain as negative chemical audit case, never canonicalize away.'},
      'geometry_protocol_sha256':sha256(BASE/'protocol.json'),'symmetry_amendment_sha256':sha256(BASE/'additional_sources/symmetry_amendment.json'),
      'identity_override':'Repeated target sequence allowed only for a pure 2-chain homodimer with symmetric minimum metric. Mixed A2B or higher equivalent oligomers are excluded, even if removing target makes partners unique.',
      'guard':'Protect PDBs before download and exact sequences before geometry; no formal model evaluation without family/domain audit.'}
    dump(OUT/'selection.json',selection)
    rows=[{'candidate_id':f'hiv_panel_{n:02d}','source':'RCSB fixed HIV-protease exploratory panel','pdb_a':a,'pdb_b':b,'asm_a':'1','asm_b':'1','chain_a':'A1','chain_b':'A1'} for n,(a,b) in enumerate(itertools.combinations(ACCESSIONS,2),1)]
    write_jsonl(OUT/'source_rows.jsonl',rows)
    queue=[{'pdb':p,'path':(OUT/'source_cache'/f'{p}.cif').relative_to(ROOT).as_posix(),'url':f'https://files.rcsb.org/download/{p}.cif','already_cached':False} for p in ACCESSIONS if p not in protected]
    dump(OUT/'download_queue.json',queue)
    dump(OUT/'protocol.lock.json',{'selection_sha256':sha256(OUT/'selection.json'),'rows_sha256':sha256(OUT/'source_rows.jsonl'),'queue_sha256':sha256(OUT/'download_queue.json')})
    print({'pairs':len(rows),'accessions':len(queue)})

def run():
    interface.checked(not(OUT/'results.lock.json').exists(),'Completed curated run immutable')
    lock=load(OUT/'protocol.lock.json')
    for name,key in [('selection.json','selection_sha256'),('source_rows.jsonl','rows_sha256'),('download_queue.json','queue_sha256')]: interface.checked(sha256(OUT/name)==lock[key],'curated panel changed')
    protocol=load(OUT/'selection.json'); interface.checked(sha256(BASE/'protocol.json')==protocol['geometry_protocol_sha256'],'parent protocol changed')
    interface.checked(sha256(BASE/'additional_sources/symmetry_amendment.json')==protocol['symmetry_amendment_sha256'],'symmetry protocol changed')
    protected,sequences=interface.guards(); paths={r['pdb']:ROOT/r['path'] for r in load(OUT/'download_queue.json')}
    interface.OUT=OUT; interface.contact_questions=homodimer_aware_questions; interface.match_partners=safe_match
    rows=[]
    for source in read_jsonl(OUT/'source_rows.jsonl'):
        result=interface.screen_record(source,paths,protected,sequences); rows.append(result); write_jsonl(OUT/'candidate_audit.jsonl',rows)
        print(result['candidate_id'],result['status'],result.get('reason',''),flush=True)
    summary={'created_at_utc':stamp(),'source_rows':len(rows),'status_counts':dict(Counter(r['status'] for r in rows)),'exclusion_reasons':dict(Counter(r.get('reason','') for r in rows if r['status']=='excluded')),
      'candidate_pairs':sum(r['status']=='candidate_local_CA_interface_change_review_pending' for r in rows),
      'questions':sum(len(p.get('questions',[])) for r in rows for p in r.get('partners',[])),
      'human_approved_pairs':0,'formal_test_scoring_authorized':False,'all_atom_interface_admitted_pairs':0,'GPU_hours':0,'model_API_calls':0,
      'limits':'Selected single-family local CA feasibility panel; not unbiased coverage or BSA/all-atom interface; domain/family and biological review pending.'}
    dump(OUT/'summary.json',summary)
    dump(OUT/'results.lock.json',{'created_at_utc':stamp(),'script_sha256':sha256(Path(__file__)),'dependencies':{p:sha256(ROOT/p) for p in ('conformation_grounding/week1_interface_followup.py','conformation_grounding/week1_interface_expansion.py')},'files':{p.relative_to(OUT).as_posix():sha256(p) for p in OUT.rglob('*') if p.is_file() and p.name!='results.lock.json'}})
    print(summary)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=('prepare','download','run')); args=parser.parse_args()
    if args.action=='download': interface.OUT=OUT; interface.download()
    else: {'prepare':prepare,'run':run}[args.action]()
