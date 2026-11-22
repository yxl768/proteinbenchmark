"""Fixed literature FRET-site CA markers, kept distinct from biological gates.

MBP is a derivative of an existing ProMiSE pair and retains that provenance and
historical development role. MglB is a newly collected primary-literature panel.
No FRET experimental readout or functional aperture is inferred from CA labels.
"""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from .io import ROOT,dump,load,read_jsonl,write_jsonl,sha256,stamp
from .geometry import read_chain
from .publication_contact import compare_parsers,deposited_chemistry
from .week1_interface_followup import chemical_metadata
from .week2_contact_gate import (read_primary,read_verifier,primary_distance,verifier_distance,
    primary_gate,verifier_gate,control_cases)
from .task_expansion_gates import map_author_groups

OUT=ROOT/'review/release_completion_20261025/task_expansion/additional_markers'
SOURCES=[
 {'protein':'MBP','pdbs':['1N3X','1N3W'],'source':'ProMiSE',
  'original_dataset_root':'datasets/expanded_v2','local_pair_id':'pair_0044',
  'sequence_selection_provenance':'Previously collected ProMiSE pair; source rights and exposure history are inherited even though a later primary article also names both accessions.',
  'doi':'10.7554/eLife.37248','url':'https://elifesciences.org/articles/37248',
  'locator':'Figure1 caption, Video1 and Figure8; named top/bottom FRET sites',
  'local_fulltext':'resources/week1_literature_fulltext_20261023/mbp.xml',
  'tier':'literature_conformation_marker_CA',
  'adaptation':'Source constructs use Anap/acceptor modifications and W340A. Labels here use native deposited CA at source-named positions, not dye centers or experimental FRET distances. Source state names are not ground-truth geometry labels.',
  'definitions':[{'id':'mbp_top_295_237','groups':[[295],[237]],'expected':{'295':'LYS','237':'THR'}},
                 {'id':'mbp_bottom_322_309','groups':[[322],[309]],'expected':{'322':'GLU','309':'GLU'}}]},
 {'protein':'MglB_GBP','pdbs':['2FW0','2FVY'],'source':'primary_literature_RCSB',
  'doi':'10.3390/molecules23123105','url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC6320824/',
  'locator':'Section2.1, Figure1, Table1 and Methods4.1',
  'local_fulltext':'review/release_completion_20261025/task_expansion/additional_markers/sources/gbp.xml',
  'tier':'literature_conformation_marker_CA',
  'adaptation':'Source directly reports native-structure CA distances for sites42/137 as approx50/45 Angstrom for2FW0/2FVY. Its experimental construct introduces Q42C/K137C and dyes; those are not present or inferred here.',
  'definitions':[{'id':'mglb_42_137','groups':[[42],[137]],'expected':{'42':'GLN','137':'LYS'}}],
  'published_rounded_CA_distances_angstrom':[50,45]}]


def run(out=OUT):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'results.lock.json').exists():raise ValueError('completed_output_immutable')
    old=next(r for r in read_jsonl(ROOT/'datasets/expanded_v2/data_manifest/pilot_manifest.jsonl') if r['pair_id']=='pair_0044')
    owner=next(r for r in read_jsonl(ROOT/'splits/family_holdout_v2/split_manifest.jsonl') if r['pair_id']=='pair_0044' and r['dataset_root']=='datasets/expanded_v2')
    if [Path(old['raw_'+s]).stem for s in ('A','B')]!=SOURCES[0]['pdbs']:raise ValueError('historical_pair_identity_changed')
    protocol={'created_at_utc':stamp(),'sources':SOURCES,'metric':'Euclidean CA separation in Angstrom; no functional gate labels',
        'selection':'All source-named marker pairs fixed before their geometry is evaluated; all negative and rejected outcomes retained.',
        'stable_interval_inclusive':[-.5,.5],'identity':'Identical full deposited chemical sequence and disulfide topology; reject annotated modifications.',
        'numbering':'Blank insertion code and unique author position independently mapped to label_seq; native identities checked.',
        'quality':'Unambiguous full-occupancy CA only; no missing-atom imputation.',
        'historical_exposure':'MBP retains ProMiSE/development history; MglB is newly selected exploratory literature panel. No model scoring.',
        'human_approvals':0,'model_calls':0,'formal_test_authorized':False}
    dump(out/'protocol.json',protocol);dump(out/'protocol.lock.json',{'sha256':sha256(out/'protocol.json')})
    inputs={};structures=[];cache={}
    for rel in ('conformation_grounding/task_expansion_markers.py','conformation_grounding/task_expansion_gates.py',
                'conformation_grounding/week2_contact_gate.py','conformation_grounding/publication_contact.py',
                'conformation_grounding/geometry.py','datasets/expanded_v2/data_manifest/pilot_manifest.jsonl',
                'splits/family_holdout_v2/split_manifest.jsonl'):
        inputs[rel]=sha256(ROOT/rel)
    for source in SOURCES:
        inputs[source['local_fulltext']]=sha256(ROOT/source['local_fulltext'])
        for index,pdb in enumerate(source['pdbs']):
            if source['protein']=='MBP':
                s=('A','B')[index];path=ROOT/'datasets/expanded_v2'/old['raw_'+s]
                if sha256(path)!=old['raw_sha256_'+s]:raise ValueError('frozen_raw_hash_mismatch')
            else:
                path=out/'raw'/f'{pdb}.cif'
                if sha256(path)!=load(path.with_suffix('.cif.source.json'))['sha256']:raise ValueError('cached_raw_hash_mismatch')
            inputs[path.relative_to(ROOT).as_posix()]=sha256(path)
            doc=MMCIF2Dict(str(path));meta=chemical_metadata(doc,'A');label=meta['label_chain']
            p,v=read_primary(path,'A',label),read_verifier(path,'A',label)
            maximum=compare_parsers(p,v);chem=deposited_chemistry(doc,'A',label);errors=list(chem['quarantine_reasons'])
            try:read_chain(path,{'kind':'auth','chain':'A'})
            except ValueError as e:errors.append(str(e))
            cache[pdb]=(p,v,chem,errors)
            structures.append({'pdb_id':pdb,'auth_chain':'A','label_chain':label,'protein':source['protein'],
                'path':path.relative_to(ROOT).as_posix(),'sha256':sha256(path),'sequence':meta['sequence'],
                'sequence_sha256':meta['sequence_sha256'],'chemical_sequence':p['chemical_sequence'],
                'chemical_quarantine_reasons':errors,'topology':chem['disulfide_topology'],
                'usable_CA':len(p['coords']),'excluded_CA':p['excluded'],'max_parser_coordinate_error_angstrom':maximum,
                'source':source['source'],'historical_split':owner['split'] if source['protein']=='MBP' else 'new_exploratory_literature'})
    write_jsonl(out/'structures.jsonl',structures);by_pdb={r['pdb_id']:r for r in structures}
    audits=[];labels=[];controls=[]
    for source in SOURCES:
        a,b=source['pdbs'];pair_id='datasets/expanded_v2::pair_0044' if source['protein']=='MBP' else 'literature_MglB_GBP_2FW0_2FVY'
        reasons=[]
        if cache[a][0]['chemical_sequence']!=cache[b][0]['chemical_sequence']:reasons.append('complete_deposited_chemical_sequence_mismatch')
        if cache[a][2]['disulfide_topology']!=cache[b][2]['disulfide_topology']:reasons.append('disulfide_topology_mismatch')
        reasons.extend(p+':'+e for p in (a,b) for e in cache[p][3])
        for definition in source['definitions']:
            row={'question_id':'marker_expansion::'+pair_id+'::'+definition['id'],'pair_id':pair_id,
                'protein':source['protein'],'source':source['source'],'source_doi':source['doi'],'source_url':source['url'],
                'source_locator':source['locator'],'tier':source['tier'],'adaptation':source['adaptation'],
                'definition':definition,'pdb_A':a,'pdb_B':b,'auth_chain_A':'A','auth_chain_B':'A',
                'label_chain_A':by_pdb[a]['label_chain'],'label_chain_B':by_pdb[b]['label_chain'],
                'raw_sources':{s:{'path':by_pdb[p]['path'],'sha256':by_pdb[p]['sha256']} for s,p in [('A',a),('B',b)]},
                'sequence_sha256_A':by_pdb[a]['sequence_sha256'],'sequence_sha256_B':by_pdb[b]['sequence_sha256'],
                'historical_split':owner['split'] if source['protein']=='MBP' else 'new_exploratory_literature',
                'original_dataset_root':source.get('original_dataset_root'),'local_pair_id':source.get('local_pair_id'),
                'historical_family_component_id':owner['family_component_id'] if source['protein']=='MBP' else None,
                'evaluator_only_truth':True,'human_approved':False,'model_calls':0,'model_exposure_added':False,
                'formal_test_authorized':False,'reasons':list(reasons)}
            if not row['reasons']:
                try:
                    groups={};distances={};independent={};witnesses={};coords={}
                    for s,pdb in [('A',a),('B',b)]:
                        p,v,_,_=cache[pdb];groups[s]=map_author_groups(p,definition['groups'],definition['expected'])
                        if groups[s]!=map_author_groups(v,definition['groups'],definition['expected']):raise ValueError('independent_author_mapping_mismatch')
                        distances[s]=primary_distance(p['coords'],groups[s]);independent[s]=verifier_distance(v['coords'],groups[s])
                        witnesses[s]=[{'label_seq_id':pos,'primary_mapping':p['mapping'][pos],'independent_mapping':v['mapping'][pos],
                            'primary_xyz':p['coords'][pos],'independent_xyz':v['coords'][pos]} for g in groups[s] for pos in g]
                        coords[s]={pos:list(p['coords'][pos]) for g in groups[s] for pos in g}
                    if groups['A']!=groups['B']:raise ValueError('cross_state_author_mapping_mismatch')
                    primary=primary_gate(distances['A'],distances['B']);verify=verifier_gate(independent['A'],independent['B'])
                    error=max(abs(distances[s]-independent[s]) for s in ('A','B'))
                    if error>1e-6 or primary['direction']!=verify['direction']:raise ValueError('independent_geometry_or_label_mismatch')
                    checks=control_cases(row['question_id'],'gate',coords['A'],coords['B'],groups['A'])
                    if not all(c['passed'] for c in checks):raise ValueError('deterministic_control_failed')
                    row.update(status='qualified',groups=groups,distances_angstrom=distances,
                        independent_distances_angstrom=independent,label=primary,independent_label=verify,
                        atom_witnesses=witnesses,max_independent_error_angstrom=error,
                        band_sensitivity={str(band):primary_gate(distances['A'],distances['B'],band)['direction'] for band in (.25,.5,1.)})
                    if source.get('published_rounded_CA_distances_angstrom'):
                        expected=source['published_rounded_CA_distances_angstrom']
                        row['published_rounded_CA_check']={'expected':expected,'max_rounding_difference_angstrom':max(abs(distances[s]-expected[i]) for i,s in enumerate(('A','B'))),
                            'note':'Independent external approximate reference, not used to overwrite or select computed labels.'}
                    controls.extend(checks);labels.append(row.copy())
                except ValueError as e:row['reasons'].append(str(e))
            if row['reasons']:row['status']='quarantined'
            audits.append(row)
    for p,h in inputs.items():
        if sha256(ROOT/p)!=h:raise ValueError('protected_input_changed:'+p)
    for name,rows in [('candidate_audit',audits),('labels_evaluator_only',labels),('deterministic_controls',controls)]:write_jsonl(out/(name+'.jsonl'),rows)
    summary={'created_at_utc':stamp(),'candidate_pairs':len(SOURCES),'candidate_definitions':len(audits),
        'qualified_pairs':len({r['pair_id'] for r in labels}),'qualified_definitions':len(labels),
        'qualified_proteins':sorted({r['protein'] for r in labels}),'tier_counts':dict(Counter(r['tier'] for r in labels)),
        'direction_counts':dict(Counter(r['label']['direction'] for r in labels)),
        'quarantine_reasons':dict(Counter(x for r in audits for x in r['reasons'])),
        'deterministic_controls':len(controls),'all_controls_pass':all(r['passed'] for r in controls),
        'max_independent_error_angstrom':max([r['max_independent_error_angstrom'] for r in labels]+[0]),
        'human_approvals':0,'model_calls':0,'formal_test_authorized':False,
        'limits':'Two named conformation-marker proteins, not two new biological-gate families. No functional gate, FRET-dye, ligand-accessibility, causal or cross-family-performance labels. MBP is an existing pair, and retained ProMiSE provenance may restrict redistribution.'}
    dump(out/'summary.json',summary);dump(out/'inputs.sha256.json',inputs)
    dump(out/'results.lock.json',{'created_at_utc':stamp(),'script_sha256':sha256(Path(__file__)),
        'files':{p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='results.lock.json'}})
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);run(parser.parse_args().out)
