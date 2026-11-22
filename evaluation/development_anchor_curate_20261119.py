"""Additional development conformations, preserving every anchor's family partition."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import numpy as np
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from conformation_grounding.geometry import read_chain,sample_questions,Reject
from conformation_grounding import release_contact_expansion as release
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation.development_anchor_search_20261119 import EXP,OUT,DATA


def aligned_rmsd(a,b):
    common=sorted(a['coords'].keys()&b['coords'].keys())
    if len(common)/len(a['sequence'])<.85:raise Reject('redundancy_comparison_common_CA_below85percent')
    aa=np.array([a['coords'][p] for p in common]);bb=np.array([b['coords'][p] for p in common])
    aa-=aa.mean(0);bb-=bb.mean(0)
    u,_,v=np.linalg.svd(aa.T@bb);sign=np.linalg.det(u@v)
    rotation=u@np.diag([1,1,1 if sign>0 else -1])@v
    value=float(np.sqrt(np.mean(np.sum((aa@rotation-bb)**2,axis=1))))
    return value


def main():
    if (OUT/'admission.lock.json').exists():
        for p,h in load(OUT/'admission.lock.json')['files'].items():assert sha256(ROOT/p)==h,p
        print('ALREADY_FROZEN',json.dumps(load(OUT/'admission_summary.json')),flush=True);return
    protocol=load(EXP/'protocol.json');config=load(ROOT/'configs/pilot.json')
    assert sha256(ROOT/'configs/pilot.json')==protocol['config_sha256']
    anchors={r['anchor_key']:r for r in load(EXP/'anchors.json')};queue=load(EXP/'candidates.json')
    freeze(EXP/'curation_implementation.json',dict(candidate_sha256=sha256(EXP/'candidates.json'),anchor_sha256=sha256(EXP/'anchors.json'),
        protocol_sha256=sha256(EXP/'protocol.json'),script_sha256=sha256(__file__),
        unchanged_source_hashes={n:sha256(ROOT/n) for n in ['conformation_grounding/geometry.py','conformation_grounding/release_contact_expansion.py']},
        label_rng_seed=20261025,orientation='Original candidate-ID parity rule',
        counting='Additional pairs within existing proteins and conservative groups; source groups and sequence hashes are intentionally reused, never counted as new independent families.',
        prior_endpoint_scope='Compare new endpoints to every old endpoint for that exact anchor and every earlier accepted endpoint. All comparisons require85percent common CA. Require at least one endpoint>=0.25A from every old endpoint. At most2 accepted per anchor and37 overall.'))
    release.OUT=DATA
    cache=release.cache_paths()
    for p in (ROOT/'datasets').glob('*/structures/raw/*.cif'):
        if p.with_suffix('.cif.source.json').exists():cache.setdefault(p.stem.upper(),p)
    def prior(name):return read_jsonl(DATA/name) if (DATA/name).exists() else []
    audited=prior('data_manifest/audit.jsonl');accepted=prior('data_manifest/pilot_manifest.jsonl')
    labels=prior('labels_private/pilot_labels.jsonl');evidence=prior('review/independent_evidence.jsonl');controls=prior('review/deterministic_controls.jsonl')
    done={r['candidate_id'] for r in audited if r['status']!='pipeline_error'}
    anchor_counts=Counter(m['source_candidate']['anchor_key'] for m in accepted)
    used_endpoints=defaultdict(list)
    def parse(path,reference):return read_chain(path,reference)
    for m in accepted:
        for s in 'AB':used_endpoints[m['source_candidate']['anchor_key']].append(parse(DATA/m['raw_'+s],m['metadata_'+s]['reference']))
    def old_endpoints(key):
        if key not in old:
            a=anchors[key];old[key]=[]
            for r in a['raw'].values():
                p=ROOT/r['path'];assert sha256(p)==r['sha256']
                old[key].append(parse(p,dict(kind='auth',chain=r['chain'])))
        return old[key]+used_endpoints[key]
    old={};downloads={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for qi,c in enumerate(queue):
            if len(accepted)>=37:break
            key=c['anchor_key'];a0=anchors[key]
            if c['candidate_id'] in done or anchor_counts[key]>=2:continue
            row=dict(candidate_id=c['candidate_id'],anchor_key=key,pdb_A=c['pdb_A'],pdb_B=c['pdb_B'])
            try:
                for upcoming in queue[qi:qi+6]:
                    if anchor_counts[upcoming['anchor_key']]>=2:continue
                    for s in 'AB':
                        pdb=upcoming['pdb_'+s]
                        if pdb not in downloads:downloads[pdb]=pool.submit(release.get_structure,pdb,cache,True)
                paths=[downloads[c['pdb_'+s]].result() for s in 'AB']
                chains=[read_chain(p,c['reference_'+s]) for p,s in zip(paths,'AB')]
                a,b=chains
                if a['sequence']!=a0['sequence'] or b['sequence']!=a0['sequence']:raise Reject('anchor_full_construct_sequence_mismatch')
                if a['chemical_sequence']!=b['chemical_sequence']:raise Reject('full_construct_chemical_sequence_mismatch')
                if a['metadata']['disulfide_topology']!=b['metadata']['disulfide_topology']:raise Reject('disulfide_topology_mismatch')
                if any(ch['metadata']['n_models']!=1 for ch in chains):raise Reject('multimodel_structure')
                length=len(a['sequence'])
                if not config['min_length']<=length<=config['max_length']:raise Reject('length_outside_protocol')
                if len(a['coords'].keys()&b['coords'].keys())/length<config['min_common_ca_fraction']:raise Reject('insufficient_common_CA')
                pair_rmsd=aligned_rmsd(a,b)
                if pair_rmsd<.25:raise Reject('pair_aligned_RMSD_below0.25A')
                endpoints=old_endpoints(key)
                nearest=[min(aligned_rmsd(ch,oldch) for oldch in endpoints) for ch in chains]
                if max(nearest)<.25:raise Reject('both_endpoints_redundant_with_previous_anchor_conformations')
                row.update(pair_aligned_RMSD_A=pair_rmsd,nearest_previous_endpoint_RMSD_A=nearest)
                swapped=int(c['candidate_id'][:8],16)%2==1
                if swapped:chains.reverse();paths.reverse();a,b=chains
                rng=np.random.default_rng(20261025+int(c['candidate_id'][:8],16))
                common,questions,pools=sample_questions(a,b,config,rng)
                pid=f'dev19anchor_pair_{len(accepted)+1:04d}'
                new_evidence,new_controls=release.independently_validate(paths,chains,questions,pid)
                normalized=dict(pair_id=pid,sequence=a['sequence'],chain='chain_1',positions=common,
                    coordinates_A={str(p):a['coords'][p].tolist() for p in common},coordinates_B={str(p):b['coords'][p].tolist() for p in common})
                dump(DATA/'structures/normalized'/(pid+'.json'),normalized);dump(DATA/'mapping'/(pid+'.json'),{'A':a['mapping'],'B':b['mapping']})
                entry=dict(pair_id=pid,sequence_group_id=hashlib.sha256(a['sequence'].encode()).hexdigest(),source=c['source'],source_group=a0['source_group'],
                    source_candidate=c,development_anchor=a0['anchor'],domain_keys=a0['domain_keys'],display_states_swapped=swapped,sequence_length=length,sequence=a['sequence'],
                    chemical_sequence_identical=True,scope='intrachain_CA_only',common_ca_count=len(common),
                    raw_A=paths[0].relative_to(DATA).as_posix(),raw_B=paths[1].relative_to(DATA).as_posix(),raw_sha256_A=sha256(paths[0]),raw_sha256_B=sha256(paths[1]),
                    metadata_A=a['metadata'],metadata_B=b['metadata'],question_count=len(questions),available_label_pools=pools,
                    normalized_sha256=sha256(DATA/'structures/normalized'/(pid+'.json')),human_approved=False,model_exposed=False,formal_test_authorized=False,
                    pair_aligned_RMSD_A=pair_rmsd,nearest_previous_endpoint_RMSD_A=nearest)
                accepted.append(entry);evidence.extend(new_evidence);controls.extend(new_controls)
                labels.extend(dict(question_id=f'{pid}_q{i:02d}',pair_id=pid,sequence_group_id=entry['sequence_group_id'],**q,
                    contact_A=q['distance_A_angstrom']<8,contact_B=q['distance_B_angstrom']<8,
                    delta_distance_angstrom=q['distance_B_angstrom']-q['distance_A_angstrom']) for i,q in enumerate(questions,1))
                used_endpoints[key].extend(chains);anchor_counts[key]+=1
                row.update(status='accepted',pair_id=pid)
                print('ACCEPT',pid,a0['source_group'],c['pdb_A'],c['pdb_B'],flush=True)
            except Exception as e:
                row.update(status='rejected' if isinstance(e,(Reject,ValueError)) else 'pipeline_error',reason=str(e),exception_type=type(e).__name__)
            audited.append(row)
            for name,items in [('data_manifest/audit',audited),('data_manifest/pilot_manifest',accepted),('labels_private/pilot_labels',labels),
                               ('review/independent_evidence',evidence),('review/deterministic_controls',controls)]:write_jsonl(DATA/(name+'.jsonl'),items)
            if len(audited)%10==0:print('ANCHOR_PROGRESS',len(audited),'/',len(queue),'accepted',len(accepted),flush=True)
            if row['status']=='pipeline_error':raise RuntimeError('Technical failure preserved; resolve before counting screen complete: '+str(row))
    admit(accepted,labels,evidence,controls,audited)


def admit(members,labels,evidence,controls,audit):
    ee={r['question_id']:r for r in evidence}
    qualified=[q for q in labels if ee[q['question_id']]['quality_qualified']]
    assert all(r['passed'] for r in controls)
    # Family membership is inherited by exact whole sequence, never split by a new PDB pair.
    joint={m['dataset_root']+'::'+m['pair_id']:m['homology_component_id'] for m in read_jsonl(ROOT/'splits/release_joint_v3/members.jsonl')}
    for p in [ROOT/'datasets/development_extension_20261118/splits/development_admission_20261118.jsonl',ROOT/'review/development_remaining_admission_20261118/development_admission.jsonl']:
        if p.exists():joint.update({r['dataset_root']+'::'+r['pair_id']:r['group'] for r in read_jsonl(p)})
    split=[];public=[]
    for m in members:
        key=m['development_anchor'];group=joint[key]
        qq=[q for q in qualified if q['pair_id']==m['pair_id']]
        assert any(q['change'] in {'gained','lost'} for q in qq) and any(q['change'] in {'retained','absent'} for q in qq)
        split.append(dict(pair_id=m['pair_id'],dataset_root=DATA.relative_to(ROOT).as_posix(),group=group,split='development_only',
            development_anchor=key,source_group=m['source_group'],domain_keys=m['domain_keys'],admitted_questions=len(qq),new_independent_families=0,
            original_test_membership_changed=False,training_updates=0,model_outputs=0))
        for q in qq:
            public.append(dict(question_id=q['question_id'],pair_id=m['pair_id'],group=group,split='development_only',task='ca_contact_change',query_chain='chain_1',
                query_residues=q['residues'],atom='CA',cutoff_angstrom=8.,normalized_structure=(DATA/'structures/normalized'/(m['pair_id']+'.json')).relative_to(ROOT).as_posix(),sequence=m['sequence']))
    write_jsonl(DATA/'labels_private/development_qualified.jsonl',qualified)
    write_jsonl(OUT/'development_admission.jsonl',split);write_jsonl(OUT/'development_questions.jsonl',public)
    result=dict(admitted=True,pairs=len(members),questions=len(qualified),raw_questions=len(labels),new_independent_families=0,
        anchors_with_admissions=len({m['development_anchor'] for m in members}),combined_available_pairs=63+len(members),
        combined_available_questions=663+len(qualified),combined_available_groups=21,remaining_pairs_to_100=max(0,37-len(members)),
        audited_candidates=len(audit),reasons=dict(Counter(r.get('reason') for r in audit if r['status']=='rejected')),
        deterministic_controls=len(controls),all_controls_passed=True,max_independent_distance_error_A=max((r['max_independent_error_angstrom'] for r in evidence),default=0),
        same_anchor_versions_same_partition=True,new_training_updates=0,new_model_outputs=0,human_expert_signatures=0)
    dump(OUT/'admission_summary.json',result)
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for d in [DATA,EXP,OUT] for p in d.rglob('*') if p.is_file() and p.name!='admission.lock.json'}
    freeze(OUT/'admission.lock.json',dict(files=hashes,original_test_changed=False,model_targets_separated=True))
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
