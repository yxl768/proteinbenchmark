"""Predeclared literature-site distance extension on two additional proteins.

CYP3A4 labels are CA proxies at published gating residues. AdK labels track
published domain-closure coordinates; neither denotes functional accessibility.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import itertools
from pathlib import Path
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from .io import ROOT,dump,load,read_jsonl,write_jsonl,sha256,stamp
from .geometry import CANONICAL,read_chain,column
from .publication_contact import compare_parsers,deposited_chemistry
from .week1_interface_followup import chemical_metadata
from .week2_contact_gate import (read_primary,read_verifier,primary_distance,verifier_distance,
    primary_gate,verifier_gate,control_cases)

OUT=ROOT/'review/release_completion_20261025/task_expansion/gates'
SOURCES=[
 {'protein':'AdK','pdbs':['4AKE','1AKE'],'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC2980752/',
  'doi':'10.1016/j.bpj.2010.09.040','locator':'Figure1 caption and Methods; interresidue CA domain-closure coordinates',
  'title':'On the Roles of Substrate Binding and Hinge Unfolding in Conformational Changes of Adenylate Kinase',
  'definitions':[{'id':'adk_LID_CORE','tier':'literature_domain_closure','groups':[[127],[194]],'expected':{'127':'ALA','194':'ALA'}},
                 {'id':'adk_NMP_LID','tier':'literature_domain_closure','groups':[[55],[127]],'expected':{'55':'ALA','127':'ALA'}},
                 {'id':'adk_NMP_CORE','tier':'literature_domain_closure','groups':[[55],[169]],'expected':{'55':'ALA','169':'VAL'}},
                 {'id':'adk_within_CORE_control','tier':'predeclared_within_domain_control','groups':[[169],[194]],'expected':{'169':'VAL','194':'ALA'}}],
  'source_note':'Primary article Figure1 explicitly uses these three CA distances. Control joins two source-defined CORE positions; not a literature gate.',
  'fulltext_status':'Primary publisher/PMC text verified by web; EuropePMC fullTextXML returned HTTP500, not archived as fulltext.'},
 {'protein':'CYP3A4','pdbs':['1TQN','1W0E','1W0F','1W0G'],
  'url':'https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003714',
  'doi':'10.1371/journal.pcbi.1003714','locator':'Table1; substrate ingress/egress channels; Figure4',
  'title':'A Multiscale Approach to Modelling Drug Metabolism by Membrane-Bound Cytochrome P450 Enzymes',
  'local_fulltext':'review/release_completion_20261025/task_expansion/gates/sources/cyp3a4.xml',
  'structure_citation_doi':'10.1126/science.1099736',
  'structure_panel_basis':'1TQN is primary simulation starting structure; 1W0E/F/G are the three co-reported Science2004 structures; enumerate all six unordered combinations.',
  'definitions':[{'id':'cyp_2a','tier':'literature_gate_CA_proxy','groups':[[57],[215]],'expected':{'57':'PHE','215':'PHE'}},
                 {'id':'cyp_2b','tier':'literature_gate_CA_proxy','groups':[[108],[220]],'expected':{'108':'PHE','220':'PHE'}},
                 {'id':'cyp_2c','tier':'literature_gate_CA_proxy','groups':[[108],[241]],'expected':{'108':'PHE','241':'PHE'}},
                 {'id':'cyp_2e','tier':'literature_gate_CA_proxy','groups':[[108],[120]],'expected':{'108':'PHE','120':'ILE'}},
                 {'id':'cyp_3','tier':'literature_gate_CA_proxy','groups':[[213],[241]],'expected':{'213':'PHE','241':'PHE'}},
                 {'id':'cyp_S','tier':'literature_gate_CA_proxy','groups':[[212],[482]],'expected':{'212':'ARG','482':'LEU'}}],
  'source_note':'The paper names sidechain gating residues. CA separation is an explicitly adapted coordinate-only proxy, not the paper sidechain aperture, open/closed or accessibility truth.'}]


def map_author_groups(parsed,groups,expected):
    positions={}
    for author in {n for g in groups for n in g}:
        matches=[p for p,m in parsed['mapping'].items() if m['auth_seq_id']==str(author) and m['insertion_code'] in ('.','?','')]
        if len(matches)!=1:raise ValueError('missing_or_ambiguous_author_CA:'+str(author))
        p=matches[0];m=parsed['mapping'][p]
        if m['residue_name']!=expected[str(author)]:raise ValueError('literature_residue_identity_mismatch:'+str(author))
        if abs(m['occupancy']-1.)>1e-6:raise ValueError('query_CA_not_full_occupancy:'+str(author))
        positions[author]=p
    return [[positions[n] for n in g] for g in groups]


def run(out=OUT):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'results.lock.json').exists():raise ValueError('completed_output_immutable')
    # Inputs may already be public downloads, but no distance is measured until
    # the complete source panel and all query definitions below are frozen.
    protocol={'created_at_utc':stamp(),'sources':SOURCES,'auth_chain':'A','metric':'Euclidean CA separation',
        'units':'angstrom','stable_interval_inclusive':[-.5,.5],
        'selection':'Fixed source-named panels; all pairs/definitions including stable and rejected cases retained.',
        'identity':'Full deposited canonical chemical sequence and disulfide topology must match; no covalent adduct/modification.',
        'numbering':'Published author positions mapped independently to label_seq by both raw parsers, identities and blank insertion code required.',
        'quality':'Query CA unique/noaltloc/full occupancy; missing positions are quarantined, never repaired or aligned away.',
        'claim':'Coordinate-grounding of a named distance; no biological gate openness or ligand accessibility label.',
        'historical_exposure':'New literature-selected panels are exploratory sources; no model calls or change to old split files.',
        'controls':'Proper SE3, A/B reversal, identical states, relabeling, accurate facts, missing/invalid input abstention.',
        'human_approvals':0,'model_calls':0,'formal_test_authorized':False}
    dump(out/'protocol.json',protocol)
    dump(out/'protocol.lock.json',{'sha256':sha256(out/'protocol.json')})
    inputs={};structures=[];cache={}
    for rel in ('conformation_grounding/task_expansion_gates.py','conformation_grounding/week2_contact_gate.py',
                'conformation_grounding/publication_contact.py','conformation_grounding/geometry.py'):
        inputs[rel]=sha256(ROOT/rel)
    for source in SOURCES:
        if source.get('local_fulltext'):inputs[source['local_fulltext']]=sha256(ROOT/source['local_fulltext'])
        for pdb in source['pdbs']:
            path=out/'raw'/f'{pdb}.cif';digest=sha256(path)
            if digest!=load(path.with_suffix('.cif.source.json'))['sha256']:raise ValueError('raw_cache_changed')
            inputs[path.relative_to(ROOT).as_posix()]=digest
            doc=MMCIF2Dict(str(path));meta=chemical_metadata(doc,'A');label=meta['label_chain']
            p,v=read_primary(path,'A',label),read_verifier(path,'A',label)
            maximum=compare_parsers(p,v);chem=deposited_chemistry(doc,'A',label)
            # Re-run chemistry rejection used by frozen original datasets.
            chemical_errors=list(chem['quarantine_reasons'])
            try: read_chain(path,{'kind':'auth','chain':'A'})
            except ValueError as e:chemical_errors.append(str(e))
            cache[pdb]=(p,v,chem,chemical_errors)
            structures.append({'pdb_id':pdb,'auth_chain':'A','label_chain':label,'protein':source['protein'],
                'path':path.relative_to(ROOT).as_posix(),'sha256':digest,'sequence_sha256':meta['sequence_sha256'],
                'sequence':meta['sequence'],'chemical_sequence':p['chemical_sequence'],
                'chemical_quarantine_reasons':sorted(set(chemical_errors)),'topology':chem['disulfide_topology'],
                'usable_CA':len(p['coords']),'excluded_CA':p['excluded'],'max_parser_coordinate_error_angstrom':maximum,
                'resolution':column(doc,'_refine.ls_d_res_high'),'title':column(doc,'_struct.title'),
                'independent_preparation_review':'no unannotated chemical-preparation equivalence inferred from coordinate metadata'})
    write_jsonl(out/'structures.jsonl',structures)
    bypdb={r['pdb_id']:r for r in structures};audit=[];labels=[];controls=[]
    for source in SOURCES:
        for a,b in itertools.combinations(source['pdbs'],2):
            pair_id='literature_'+source['protein']+'_'+a+'_'+b
            common_reasons=[]
            if cache[a][0]['chemical_sequence']!=cache[b][0]['chemical_sequence']:common_reasons.append('complete_deposited_chemical_sequence_mismatch')
            if cache[a][2]['disulfide_topology']!=cache[b][2]['disulfide_topology']:common_reasons.append('disulfide_topology_mismatch')
            common_reasons.extend(s+':'+x for s in (a,b) for x in cache[s][3])
            for definition in source['definitions']:
                qid='gate_expansion::'+pair_id+'::'+definition['id']
                row={'question_id':qid,'pair_id':pair_id,'protein':source['protein'],'source':'primary_literature_RCSB',
                    'pdb_A':a,'pdb_B':b,'auth_chain_A':'A','auth_chain_B':'A',
                    'label_chain_A':bypdb[a]['label_chain'],'label_chain_B':bypdb[b]['label_chain'],
                    'source_doi':source['doi'],'source_url':source['url'],'source_locator':source['locator'],
                    'definition':definition,'tier':definition['tier'],'reasons':list(common_reasons),
                    'raw_sources':{s:{'path':bypdb[p]['path'],'sha256':bypdb[p]['sha256']} for s,p in [('A',a),('B',b)]},
                    'sequence_sha256_A':bypdb[a]['sequence_sha256'],'sequence_sha256_B':bypdb[b]['sequence_sha256'],
                    'human_approved':False,'model_calls':0,'formal_test_authorized':False,'evaluator_only_truth':True}
                if not row['reasons']:
                    try:
                        groups={};distances={};independent={};witnesses={};coords={}
                        for s,pdb in [('A',a),('B',b)]:
                            p,v,_,_=cache[pdb]
                            groups[s]=map_author_groups(p,definition['groups'],definition['expected'])
                            if groups[s]!=map_author_groups(v,definition['groups'],definition['expected']):raise ValueError('independent_author_mapping_mismatch')
                            distances[s]=primary_distance(p['coords'],groups[s]);independent[s]=verifier_distance(v['coords'],groups[s])
                            witnesses[s]=[{'label_seq_id':pos,'primary_mapping':p['mapping'][pos],'independent_mapping':v['mapping'][pos],
                                'primary_xyz':p['coords'][pos],'independent_xyz':v['coords'][pos]} for g in groups[s] for pos in g]
                            coords[s]={pos:list(p['coords'][pos]) for g in groups[s] for pos in g}
                        if groups['A']!=groups['B']:raise ValueError('cross_state_author_to_sequence_mapping_mismatch')
                        lab=primary_gate(distances['A'],distances['B']);val=verifier_gate(independent['A'],independent['B'])
                        error=max(abs(distances[s]-independent[s]) for s in ('A','B'))
                        if error>1e-6 or lab['direction']!=val['direction']:raise ValueError('independent_gate_label_mismatch')
                        row.update(status='qualified',groups=groups,distances_angstrom=distances,independent_distances_angstrom=independent,
                            label=lab,independent_label=val,atom_witnesses=witnesses,max_independent_error_angstrom=error,
                            band_sensitivity={str(band):primary_gate(distances['A'],distances['B'],band)['direction'] for band in (.25,.5,1.)})
                        checks=control_cases(qid,'gate',coords['A'],coords['B'],groups['A'])
                        if not all(c['passed'] for c in checks):raise ValueError('deterministic_control_failed')
                        controls.extend(checks);labels.append(row.copy())
                    except ValueError as e:row['reasons'].append(str(e))
                if row['reasons']:row['status']='quarantined'
                audit.append(row)
    for p,h in inputs.items():
        if sha256(ROOT/p)!=h:raise ValueError('input_changed:'+p)
    for name,rows in [('candidate_audit',audit),('labels_evaluator_only',labels),('deterministic_controls',controls)]:write_jsonl(out/(name+'.jsonl'),rows)
    summary={'created_at_utc':stamp(),'candidate_pairs':len({r['pair_id'] for r in audit}),'candidate_definitions':len(audit),
        'qualified_definitions':len(labels),'qualified_pairs':len({r['pair_id'] for r in labels}),
        'qualified_proteins':sorted({r['protein'] for r in labels}),'qualified_exact_sequences':len({r['sequence_sha256_A'] for r in labels}),
        'tier_counts':dict(Counter(r['tier'] for r in labels)),'direction_counts':dict(Counter(r['label']['direction'] for r in labels)),
        'quarantine_reasons':dict(Counter(x for r in audit for x in r['reasons'])),
        'deterministic_controls':len(controls),'all_controls_pass':all(r['passed'] for r in controls),
        'max_independent_error_angstrom':max([r['max_independent_error_angstrom'] for r in labels]+[0]),
        'human_approvals':0,'model_calls':0,'formal_test_authorized':False,
        'limits':'CYP gate-site CA proxy and AdK domain-closure coordinates are separate tiers. No causal ligand effect, biological openness, membrane-reconstituted validation or cross-family performance claim.'}
    dump(out/'summary.json',summary);dump(out/'inputs.sha256.json',inputs)
    dump(out/'results.lock.json',{'created_at_utc':stamp(),'script_sha256':sha256(Path(__file__)),
        'files':{p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='results.lock.json'}})
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);run(parser.parse_args().out)
