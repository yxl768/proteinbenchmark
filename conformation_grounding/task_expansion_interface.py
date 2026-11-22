"""Fixed whole-corpus basic interface extension; no model scoring or split edits."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import gemmi
import numpy as np
from .io import ROOT,dump,load,read_jsonl,write_jsonl,sha256,stamp
from .week2_interface import build_state,validate_pair,PROTOCOL as BASE_PROTOCOL
from .publication_contact import known_preparation_reasons

OUT=ROOT/'review/release_completion_20261025/task_expansion/interface'


def classify(a,b):
    if not all(math.isfinite(x) and x>=0 for x in (a,b)):
        raise ValueError('nonfinite_or_negative_distance')
    if not all(x<=7.5 or x>=8.5 for x in (a,b)):
        return None
    if a<8:
        value='retained' if b<8 else 'lost'
    else:
        value='gained' if b<8 else 'absent'
    if value in ('retained','absent') and (abs(b-a)>.5 or max(a,b)>16):
        return None
    return value


def symmetric_matrix(chains,positions,key):
    x=np.asarray([chains[0]['residues'][p]['CA'][key][0] for p in positions])
    y=np.asarray([chains[1]['residues'][p]['CA'][key][0] for p in positions])
    directed=np.linalg.norm(x[:,None,:]-y[None,:,:],axis=2)
    return np.minimum(directed,directed.T)


def raw_witness(chains,i,j):
    result=[]
    for ci,p in ((0,i),(1,j),(0,j),(1,i)):
        c=chains[ci]; result.append({'chain_index':ci,'label_seq_id':p,'origin_auth':c['origin_auth'],
            'label_chain':c['label_chain'],'operation':c['operation'],
            'CA':c['mapping'][str(p)+'/CA']['CA'],
            'independent_assembly_xyz':c['residues'][p]['CA']['independent'][0]})
    return result


def selected_labels(states):
    length=validate_pair(states)
    chains=[list(s.values()) for s in states]
    positions=[p for p in range(1,length+1) if all('CA' in c['residues'][p] for st in chains for c in st)]
    if len(positions)/length<.9:
        raise ValueError('common_full_occupancy_CA_coverage_below_0_9')
    matrices=[symmetric_matrix(s,positions,'primary') for s in chains]
    counts=Counter(); selected=[];maximum=0.
    for offset,i in enumerate(positions):
        for jindex in range(offset,len(positions)):
            j=positions[jindex];distances=[float(m[offset,jindex]) for m in matrices]
            label=classify(*distances)
            if label is None:continue
            counts[label]+=1
            if counts[label]>3:continue
            independent=[]; directionals=[]; invariance=[]
            for s in chains:
                a=s[0]['residues'];b=s[1]['residues']
                values=[math.dist(a[i]['CA']['independent'][0],b[j]['CA']['independent'][0]),
                        math.dist(a[j]['CA']['independent'][0],b[i]['CA']['independent'][0])]
                independent.append(min(values));directionals.append(values)
                swapped=min(math.dist(b[i]['CA']['independent'][0],a[j]['CA']['independent'][0]),
                            math.dist(b[j]['CA']['independent'][0],a[i]['CA']['independent'][0]))
                invariance.append(abs(swapped-min(values))<1e-9)
            error=max(abs(x-y) for x,y in zip(distances,independent));maximum=max(maximum,error)
            if error>1e-4 or classify(*independent)!=label or not all(invariance):
                raise ValueError('independent_label_or_chain_swap_mismatch')
            reverse={'gained':'lost','lost':'gained','retained':'retained','absent':'absent'}
            if classify(*independent[::-1])!=reverse[label]:raise ValueError('state_reversal_failed')
            selected.append({'positions':[i,j],'label':label,'distances_angstrom':distances,
                'independent_distances_angstrom':independent,'directional_distances_angstrom':directionals,
                'independent_max_error_angstrom':error,'chain_swap_invariant':True,'state_reversal_pass':True,
                'atom_witnesses':{name:raw_witness(s,i,j) for name,s in zip(('A','B'),chains)}})
    return selected,dict(counts),{'common_CA':len(positions),'sequence_length':length,
        'max_label_error_angstrom':maximum,'missing_or_ambiguous_positions':sorted(set(range(1,length+1))-set(positions))}


def run(out=OUT):
    out=Path(out).resolve()
    if (out/'results.lock.json').exists():raise ValueError('completed_output_immutable')
    out.mkdir(parents=True,exist_ok=True)
    inputs={}; candidates=[]
    splits={(r['dataset_root'],r['pair_id']):r for r in read_jsonl(ROOT/'splits/family_holdout_v2/split_manifest.jsonl')}
    for root in ('.','datasets/expanded_v2'):
        manifest=ROOT/root/'data_manifest/pilot_manifest.jsonl';inputs[manifest.relative_to(ROOT).as_posix()]=sha256(manifest)
        for entry in read_jsonl(manifest):
            states={}
            for s in ('A','B'):
                path=ROOT/root/entry['raw_'+s]
                if sha256(path)!=entry['raw_sha256_'+s]:raise ValueError('frozen_raw_hash_mismatch')
                relative=path.relative_to(ROOT).as_posix();inputs[relative]=sha256(path)
                states[s]={'path':relative,'sha256':inputs[relative],'pdb_id':path.stem,
                    'assembly_id':entry['metadata_'+s]['reference'].get('assembly','1'),
                    'assembly_id_basis':'source_explicit' if entry['metadata_'+s]['reference'].get('assembly') else 'predeclared_RCSB_biological_assembly_1'}
            owner=splits[(root,entry['pair_id'])]
            candidates.append({'candidate_id':root+'::'+entry['pair_id'], 'original_dataset_root':root,
                'local_pair_id':entry['pair_id'],'source':entry['source'],'source_group':entry['source_group'],
                'sequence_group_id':entry['sequence_group_id'],'historical_family_component_id':owner['family_component_id'],
                'historical_split':owner['split'],'states':states})
    for rel in ('conformation_grounding/task_expansion_interface.py','conformation_grounding/week2_interface.py',
                'conformation_grounding/geometry.py','conformation_grounding/publication_contact.py',
                'splits/family_holdout_v2/split_manifest.jsonl'):
        inputs[rel]=sha256(ROOT/rel)
    protocol={'created_at_utc':stamp(),'selection':'All 246 frozen pairs; no label/model-based pair preselection.',
        'assembly_selection':'Existing explicit source assembly ID, otherwise RCSB biological assembly 1 fixed before geometry.',
        'scope':'Pure two-chain homodimer local CA interface; identical full target/partner sequences and chemical topology.',
        'metric':BASE_PROTOCOL['homodimer_metric'],'CA':BASE_PROTOCOL['CA'],
        'coverage':'At least90 percent full-occupancy unambiguous CA common to both chains and both states.',
        'question_selection':'Lexicographic first three of each eligible gained/lost/retained/absent category; all pool counts retained, no model results.',
        'independence':'Gemmi complete biological assembly merge_dist=0 vs separate raw MMCIF/independent scalar matrices and math.dist.',
        'missingness':'No atom imputation, unsupported polymers and ambiguous stoichiometry excluded.',
        'same_complex':'Same PDB and assembly retained only as invariant control, never changed-state evidence.',
        'exposure':'Dataset-author truth curation does not change historical split or create model exposure.',
        'human_approvals':0,'model_calls':0,'formal_test_authorized':False}
    dump(out/'protocol.json',protocol);write_jsonl(out/'candidate_registry.jsonl',candidates)
    dump(out/'selection.lock.json',{'protocol_sha256':sha256(out/'protocol.json'),'candidates_sha256':sha256(out/'candidate_registry.jsonl')})
    audit=[];labels=[]
    for index,row in enumerate(candidates,1):
        record=dict(row)
        try:
            reason=known_preparation_reasons(row['states']['A']['pdb_id'],row['states']['B']['pdb_id'])
            if reason:raise ValueError(';'.join(reason))
            states=[];checks=[]
            # Read assembly composition before heavy independent parsing.
            for s in ('A','B'):
                spec=row['states'][s];path=ROOT/spec['path'];st=gemmi.read_structure(str(path))
                st.transform_to_assembly(spec['assembly_id'],gemmi.HowToNameCopiedChain.AddNumber,merge_dist=0.)
                poly=[c for c in st[0] if any(r.entity_type==gemmi.EntityType.Polymer for r in c)]
                if len(poly)!=2:raise ValueError('not_two_polymer_biological_assembly')
            for s in ('A','B'):
                spec=row['states'][s];state,check=build_state(ROOT/spec['path'],spec['assembly_id'],set())
                states.append(state);checks.append(check)
            n=validate_pair(states)
            if hashlib.sha256(next(iter(states[0].values()))['sequence'].encode()).hexdigest()!=row['sequence_group_id']:
                raise ValueError('assembly_sequence_does_not_match_frozen_target')
            selected,counts,coverage=selected_labels(states)
            same=(row['states']['A']['pdb_id'],row['states']['A']['assembly_id'])==(row['states']['B']['pdb_id'],row['states']['B']['assembly_id'])
            if same and (counts.get('gained',0) or counts.get('lost',0)):
                raise ValueError('same_complex_false_change')
            changed=bool(counts.get('gained',0) or counts.get('lost',0));stable=bool(counts.get('retained',0) or counts.get('absent',0))
            record.update(status='qualified_changed_and_stable' if changed and stable else 'qualified_stable_only_control',
                label_pool_counts=counts,coverage=coverage,independent_atom_checks=checks,
                assembly_chain_names=[list(s) for s in states],sequence=next(iter(states[0].values()))['sequence'],
                exact_sequence_groups=1,selected_questions=len(selected),same_complex=same)
            for k,q in enumerate(selected,1):
                labels.append({'question_id':'interface_expansion::'+row['candidate_id']+f'::q{k:02}',
                    'candidate_id':row['candidate_id'],'task':'local_homodimer_symmetric_CA_interface',
                    'original_dataset_root':row['original_dataset_root'],'local_pair_id':row['local_pair_id'],
                    'source':row['source'],'source_group':row['source_group'],
                    'sequence_group_id':row['sequence_group_id'],'historical_family_component_id':row['historical_family_component_id'],
                    'historical_split':row['historical_split'],'raw_sources':row['states'],
                    'pair_status':record['status'],'evaluator_only_truth':True,'model_exposure_added':False,
                    'formal_test_authorized':False,**q})
        except (ValueError,RuntimeError,IndexError,KeyError) as e:
            record.update(status='quarantined',reason=str(e),exception_type=type(e).__name__)
        audit.append(record)
        write_jsonl(out/'candidate_audit.jsonl',audit)
        if index%10==0 or record['status']!='quarantined':print(index,record['candidate_id'],record['status'],record.get('selected_questions',''),flush=True)
    write_jsonl(out/'labels_evaluator_only.jsonl',labels)
    for p,h in inputs.items():
        if sha256(ROOT/p)!=h:raise ValueError('protected_input_changed:'+p)
    qualified=[r for r in audit if r['status']!='quarantined']
    summary={'created_at_utc':stamp(),'audited_pairs':len(audit),'status_counts':dict(Counter(r['status'] for r in audit)),
        'quarantine_reasons':dict(Counter(r['reason'] for r in audit if r['status']=='quarantined')),
        'qualified_pair_count':len(qualified),'selected_verified_labels':len(labels),
        'selected_label_counts':dict(Counter(r['label'] for r in labels)),
        'qualified_exact_sequence_groups':len({r['sequence_group_id'] for r in qualified}),
        'qualified_historical_family_components':len({r['historical_family_component_id'] for r in qualified}),
        'qualified_source_counts':dict(Counter(r['source'] for r in qualified)),
        'qualified_original_splits':dict(Counter(r['historical_split'] for r in qualified)),
        'maximum_independent_error_angstrom':max([r['independent_max_error_angstrom'] for r in labels]+[0]),
        'protected_source_files_unchanged':len(inputs),'human_approved':0,'model_calls':0,'new_model_exposure':False,
        'family_caveat':'Historical family components are not a new claim of remote homology independence; use combined domain audit.',
        'limits':'Only local CA labels; no BSA, heavy-atom claim, binding affinity, biological causality or human review.'}
    dump(out/'summary.json',summary);dump(out/'inputs.sha256.json',inputs)
    dump(out/'results.lock.json',{'created_at_utc':stamp(),'script_sha256':sha256(Path(__file__)),
        'files':{p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='results.lock.json'}})
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);run(parser.parse_args().out)
