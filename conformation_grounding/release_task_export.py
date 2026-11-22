"""Clean public export of licensed Week-2 tasks; historical source files untouched."""
from __future__ import annotations
import argparse
from collections import Counter
import copy
from pathlib import Path
import shutil
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from .io import ROOT,dump,load,read_jsonl,write_jsonl,sha256,stamp

BASE=ROOT/'review/release_completion_20261025'
OUT=BASE/'public_exports/tasks'


def run(out=OUT):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('public_export_requires_empty_directory')
    pairs={};questions=[];rejected=[];evidence=[];raw_rights={};source_hashes={};docs={}
    def source(path):
        path=Path(path);path=path if path.is_absolute() else ROOT/path
        source_hashes[path.relative_to(ROOT).as_posix()]=sha256(path)
        return read_jsonl(path)
    def register_raw(path,lineage):
        path=ROOT/str(path).replace('\\','/');h=sha256(path);pdb=path.stem.upper()
        rel='raw/'+pdb+'_'+h[:12]+'.cif';target=out/rel
        if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        if sha256(target)!=h:raise ValueError('raw_copy_integrity')
        source_hashes[path.relative_to(ROOT).as_posix()]=h
        if rel not in docs:docs[rel]=MMCIF2Dict(str(target))
        citations=docs[rel].get('_citation.id',[])
        ci=citations.index('primary') if 'primary' in citations else(0 if citations else None)
        primary={key:docs[rel].get('_citation.'+key,[])[ci] for key in ('title','pdbx_database_id_DOI','pdbx_database_id_PubMed')
                 if ci is not None and ci<len(docs[rel].get('_citation.'+key,[]))}
        raw_rights[rel]={'path':rel,'sha256':h,'lineage':lineage,'license_expression':'CC0-1.0',
            'source_url':'https://files.rcsb.org/download/'+pdb+'.cif','attribution':'Protein Data Bank, '+pdb,
            'deposited_primary_citation':primary,
            'selection_basis':'CryptoBench frozen pair' if lineage=='CryptoBench' else 'Named fixed primary-literature/RCSB exploratory panel'}
        return rel,h,pdb
    def chain_metadata(raw,label,auth,operation=None):
        if raw not in docs:docs[raw]=MMCIF2Dict(str(out/raw))
        doc=docs[raw];entity=dict(zip(doc['_struct_asym.id'],doc['_struct_asym.entity_id']))[label]
        rows=[(int(p),mon) for e,p,mon in zip(doc['_entity_poly_seq.entity_id'],doc['_entity_poly_seq.num'],doc['_entity_poly_seq.mon_id']) if e==entity]
        seq=[mon for _,mon in sorted(rows)]
        return {'label_chain':label,'auth_chain':auth,'chemical_sequence':seq,'operation_id':operation}
    def state(path,chains,lineage,assembly=None):
        rel,h,pdb=register_raw(path,lineage)
        return {'path':rel,'sha256':h,'pdb_id':pdb,'assembly_id':assembly,
            'chains':[chain_metadata(rel,c['label_chain'],c['auth_chain'],c.get('operation_id')) for c in chains]}
    def pair(pid,states,lineage,role,origin=None,sequence=True):
        value={'pair_id':pid,'states':states,'source_lineage':lineage,'historical_split':role,
            'historical_origin_id':origin,'sequence_identical_required':sequence,
            'joint_release_split':'pending_final_joint_graph','model_scoring_exposure_added':False}
        if pid in pairs and pairs[pid]!=value:raise ValueError('pair_identity_collision:'+pid)
        pairs[pid]=value
    def label(qid,pid,task,tier,distances,result,**kw):
        questions.append({'question_id':qid,'pair_id':pid,'task':task,'tier':tier,'distances_angstrom':distances,
            'label':result,'evaluator_only_truth':True,'formal_test_authorized':False,**kw})
    # All accepted expansion interfaces have explicitly retained CryptoBench lineage.
    expanded=source(BASE/'task_expansion/interface/labels_evaluator_only.jsonl')
    for r in expanded:
        if r['source']!='CryptoBench':raise ValueError('unlicensed_interface_lineage')
        states={}
        for s in ('A','B'):
            witnesses=r['atom_witnesses'][s];chain_specs=[]
            for index in (0,1):
                w=next(x for x in witnesses if x['chain_index']==index)
                chain_specs.append({'label_chain':w['label_chain'],'auth_chain':w['origin_auth'],'operation_id':w['operation']['id']})
            states[s]=state(r['raw_sources'][s]['path'],chain_specs,'CryptoBench',r['raw_sources'][s]['assembly_id'])
        pid=r['candidate_id'];pair(pid,states,'CryptoBench',r['historical_split'],pid)
        label(r['question_id'],pid,'interface','basic_symmetric_CA_interface',dict(zip(('A','B'),r['distances_angstrom'])),r['label'],positions=r['positions'],metric='CA')
        evidence.append({'question_id':r['question_id'],'atom_mapping_witnesses':r['atom_witnesses']})
    # Literature panels: all valid and quarantined definitions are public;
    # the MBP derivative is deliberately excluded because its pairing came from ProMiSE.
    for folder in ('gates_v2','additional_markers'):
        rows=source(BASE/'task_expansion'/folder/'candidate_audit.jsonl')
        for r in rows:
            if r['source']!='primary_literature_RCSB':continue
            states={s:state(r['raw_sources'][s]['path'],[{'label_chain':r['label_chain_'+s],'auth_chain':r['auth_chain_'+s]}],'literature_defined') for s in ('A','B')}
            pid=r['pair_id'];pair(pid,states,'literature_defined','new_exploratory_literature',pid,sequence=not any('sequence_mismatch' in x for x in r['reasons']))
            common={'definition':r['definition'],'source_doi':r['source_doi'],'source_locator':r['source_locator']}
            if r['status']=='qualified':
                label(r['question_id'],pid,'distance',r['tier'],r['distances_angstrom'],r['label']['direction'],**common)
                evidence.append({'question_id':r['question_id'],'atom_mapping_witnesses':r['atom_witnesses']})
            else:rejected.append({'question_id':r['question_id'],'pair_id':pid,'task':'distance','tier':r['tier'],'reasons':r['reasons'],**common})
    # Existing independently curated PotF panel. Author numbers come from its
    # preserved mappings, not the shifted label_seq positions used for geometry.
    for r in source('review/week2_20261025/contact_gate/labels_and_independent_evidence.jsonl'):
        if r['task']!='gate':continue
        a,b=[Path(r['raw_sources'][s]['path'].replace('\\','/')).stem for s in ('A','B')]
        pid='literature_PotF_'+a+'_'+b;states={}
        for s in ('A','B'):
            m=r['atom_mappings'][s][0];states[s]=state(r['raw_sources'][s]['path'],[{'label_chain':m['label_chain'],'auth_chain':m['auth_chain']}],'literature_defined')
        pair(pid,states,'literature_defined','development',pid)
        mapping={m['position']:m for m in r['atom_mappings']['A']}
        definition={'groups':[[int(mapping[p]['auth_seq_id']) for p in group] for group in r['groups']],
            'expected':{m['auth_seq_id']:m['residue_name'] for m in mapping.values()}}
        label(r['question_id'],pid,'distance','literature_gate_geometry_CA',r['primary_distances'],r['primary_labels']['direction'],
            definition=definition,source_doi=r['source_doi'],source_locator='Introduction p0020, Results p0060 and Figures1-3; D39-R254 and R91-E184 interlobe salt bridges',
            adaptation='CA separation at literature gate sites; cannot identify actual sidechain salt-bridge formation or functional gate accessibility.')
        evidence.append({'question_id':r['question_id'],'atom_mapping_witnesses':r['atom_mappings']})
    # HIV is from a separately collected fixed RCSB panel, never the unrelated
    # original ProMiSE protein-induced candidate list.
    hiv=next(r for r in source('experiments/week1_interface_followup_20261023/curated_hiv_protease/candidate_audit.jsonl') if r['candidate_id']=='hiv_panel_01')
    if hiv['source']!='RCSB fixed HIV-protease exploratory panel':raise ValueError('HIV_selection_lineage_changed')
    mapping_path=ROOT/'review/week2_20261025/interface/assembly_atom_mapping.json';source_hashes[mapping_path.relative_to(ROOT).as_posix()]=sha256(mapping_path);mapping=load(mapping_path)
    states={}
    for s,pdb in [('A','1HHP'),('B','1HSG')]:
        specs=[{'label_chain':c['label_chain'],'auth_chain':c['origin_auth'],'operation_id':c['operation']['id']} for c in mapping[pdb].values()]
        states[s]=state(hiv['states'][s]['raw_path'],specs,'literature_defined','1')
    pid='literature_HIV_1HHP_1HSG';pair(pid,states,'literature_defined','development','w1_interface_001')
    for metric in ('ca','heavy'):
        for r in source('review/week2_20261025/interface/'+metric+'_eligible_labels.jsonl'):
            label(r['question_id'],pid,'interface','basic_symmetric_'+r['metric']+'_interface',
                {s:r['distance_'+s+'_angstrom'] for s in ('A','B')},r['label'],positions=r['positions'],metric=r['metric'])
    dump(out/'hiv_assembly_atom_mapping.json',mapping)
    # Pocket labels remain quarantine. Original CryptoBench site lists are licensed;
    # export only those ten rows, never the mixed pilot manifest.
    old={r['pair_id']:r for r in read_jsonl(ROOT/'data_manifest/pilot_manifest.jsonl')}
    candidates=[]
    for r in source('review/week2_20261025/pocket/candidate_decisions.jsonl'):
        entry=old[r['pair_id']]
        if entry['source']!='CryptoBench':raise ValueError('unlicensed_pocket_source')
        states={}
        for s in ('A','B'):
            rel,h,pdb=register_raw(entry['raw_'+s],'CryptoBench')
            states[s]={'path':rel,'sha256':h,'pdb_id':pdb,'label_chain':entry['metadata_'+s]['label_chain'],'auth_chain':entry['metadata_'+s]['auth_chain']}
        candidates.append({'pair_id':r['pair_id'],'source_lineage':'CryptoBench','historical_split':'development',
            'sequence_length':entry['sequence_length'],'states':states,'site_positions':r['site_positions'],
            'source_tokens_mapping':r['source_tokens_mapping'],'pocket_interpretation':r['pocket_interpretation']})
    pocket=source('review/week2_20261025/pocket/measurements.jsonl')
    write_jsonl(out/'pairs.jsonl',list(pairs.values()));write_jsonl(out/'questions.jsonl',questions)
    write_jsonl(out/'distance_quarantine.jsonl',rejected);write_jsonl(out/'mapping_witnesses.jsonl',evidence)
    write_jsonl(out/'pocket_candidates.jsonl',candidates);write_jsonl(out/'pocket_quarantine.jsonl',pocket)
    pocket_source=ROOT/'conformation_grounding/week2_pocket.py';source_hashes[pocket_source.relative_to(ROOT).as_posix()]=sha256(pocket_source)
    # Freeze only the pure numerical definitions. The historical CLI is excluded,
    # and the standalone replay takes its complete input from this public export.
    numeric=pocket_source.read_text(encoding='utf8').split('\ndef main(argv=None):',1)[0]
    numeric=numeric.replace('from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl','')
    (out/'pocket_numeric.py').write_text(numeric,encoding='utf8')
    shutil.copyfile(ROOT/'conformation_grounding/release_task_recompute.py',out/'recompute.py')
    pp=ROOT/'review/week2_20261025/pocket/protocol.json';source_hashes[pp.relative_to(ROOT).as_posix()]=sha256(pp)
    dump(out/'pocket_protocol.json',load(pp))
    for rel in ('conformation_grounding/release_task_export.py','conformation_grounding/release_task_recompute.py',
                'configs/week1_gating_followup_20261023.json','experiments/week1_interface_followup_20261023/curated_hiv_protease/selection.json',
                'data_manifest/upstream/cryptobench.json','review/release_completion_20261025/rights/owner_authorization.json'):
        source_hashes[rel]=sha256(ROOT/rel)
    provenance={'created_at_utc':stamp(),'asset_scope':'Coordinate-grounding tasks and explicit pocket quarantine; not biological openness truth.',
        'excluded_unlicensed_derivative_question_count':2,'excluded_derivative_reason':'MBP pairing retained internally because original selection came from ProMiSE; primary mention does not erase provenance.',
        'journal_fulltext_redistributed':False,'journal_evidence':[{'doi':s['doi'],'locator':s['locator'],'fulltext_sha256':sha256(ROOT/s['local_fulltext']) if s.get('local_fulltext') else None} for s in
            load(BASE/'task_expansion/gates_v2/protocol.json')['sources']+load(BASE/'task_expansion/additional_markers/protocol.json')['sources'] if s['protein']!='MBP'],
        'frozen_source_artifact_fingerprints':[{'artifact_name':Path(p).name,'sha256':h} for p,h in source_hashes.items() if not p.endswith('.cif')],
        'licenses':'PDB coordinates CC0; CryptoBench source pairing/site metadata MIT; new authored labels/definitions CC-BY-4.0; authored executable code MIT.',
        'source_claim_limits':{'MglB_table1_rounded_values':[50,45],'MglB_raw_CA_values':[52.026378732331544,46.36962236205941],
            'interpretation':'Direction agrees, exact numbers differ; no exact numerical literature replication claim. Gate-site proxy, domain closure and marker tiers remain separate.'}}
    provenance['journal_evidence'].append({'doi':'10.1016/j.jbc.2021.101419','locator':'Introduction p0020, Results p0060 and Figures1-3',
        'fulltext_sha256':sha256(ROOT/'resources/week1_literature_fulltext_20261023/potf.xml')})
    dump(out/'provenance.json',provenance)
    for rel in ('LICENSE.code','LICENSE.data','licenses/CryptoBench_DATA_LICENSE_MIT.txt','licenses/CC0-1.0.txt','licenses/CC-BY-4.0.txt'):
        path=BASE/'rights'/rel
        if not path.exists():raise ValueError('required_license_notice_missing:'+rel)
        dst=out/'licenses'/Path(rel).name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dst)
    summary={'created_at_utc':stamp(),'qualified_questions':len(questions),'tier_counts':dict(Counter(r['tier'] for r in questions)),
        'qualified_pairs':len({r['pair_id'] for r in questions}),'all_pairs_including_distance_quarantine':len(pairs),
        'distance_quarantine_definitions':len(rejected),'pocket_candidates':len(candidates),'pocket_protocols_quarantined':len(pocket),
        'pocket_opening_labels':0,'raw_CIF_assets':len(raw_rights),'XML_PDF_assets':0,'model_calls':0,'human_approvals':0,
        'joint_split':'Pending final cross-task graph; historical roles retained, no new test authorization',
        'offline_command':'python tasks/recompute.py --root tasks --report task_recompute_report.json',
        'dependencies':['Python>=3.10','Biopython','Gemmi','NumPy']}
    dump(out/'summary.json',summary)
    rights=[];provenance_hash=sha256(out/'provenance.json')
    for p in sorted(out.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(out).as_posix()
        if rel in raw_rights:r=raw_rights[rel]
        else:r={'path':rel,'sha256':sha256(p),'lineage':'project_code' if p.suffix=='.py' else('upstream_license_notice' if rel.startswith('licenses/') else'audit_metadata_only'),
            'license_expression':'MIT' if p.suffix=='.py' or 'CryptoBench' in rel or rel=='licenses/LICENSE.code' else('CC0-1.0' if 'CC0' in rel else'CC-BY-4.0')}
        r.update(lineage_evidence={'provenance.json':provenance_hash},sanitized_export=True)
        rights.append(r)
    write_jsonl(out/'asset_rights.jsonl',rights)
    dump(out/'manifest.sha256.json',{p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file() and '__pycache__' not in p.parts})
    dump(BASE/'public_exports/task_export_internal_source_hashes.json',source_hashes)
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);run(p.parse_args().out)
