"""Replay the image experiment, natural controls, and updated family accounting."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json,math
import gemmi
import numpy as np
from design_family_extension import wilson


def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def digest(p):return sha256(Path(p).read_bytes()).hexdigest()


def cluster(values,key):
    by=defaultdict(list)
    for r,v in values:by[r[key]].append(float(v))
    means=np.array([np.mean(v) for _,v in sorted(by.items())]);ci=None
    if len(means)>=8:
        sampled=np.random.default_rng(20261210).choice(means,(10000,len(means)),replace=True).mean(axis=1)
        ci=np.quantile(sampled,[.025,.975]).tolist()
    return dict(n=len(values),groups=len(by),correct=sum(float(v) for _,v in values),
        micro=float(np.mean([v for _,v in values])),macro=float(means.mean()),macro_ci95=ci)


def fit(x,y):
    x=np.array(x);y=np.array(y);cx=x.mean(0);cy=y.mean(0)
    u,_,vh=np.linalg.svd((y-cy).T@(x-cx));r=u@vh
    if np.linalg.det(r)<0:u[:,-1]*=-1;r=u@vh
    return r,cx,cy,float(np.sqrt(np.mean(np.sum(((y-cy)@r-(x-cx))**2,axis=1))))


def label(a,b):
    return {('contact','contact'):'retained',('contact','no_contact'):'lost',
        ('no_contact','contact'):'gained',('no_contact','no_contact'):'absent'}[a,b]


def verify_originals(base,scores):
    manifest=load(base/'data_manifest/completion_results_20261210.json')
    assert digest(base/manifest['archive_path'])==manifest['archive_sha256']
    exported={(ds,r['model'],r['response']['request_id']):r['response'] for ds in manifest['datasets'] for r in scores[ds]}
    seen=set()
    with ZipFile(base/manifest['archive_path']) as z:
        index=json.loads(z.read('ARCHIVE_MANIFEST.json'))
        assert set(z.namelist())==set(index)|{'ARCHIVE_MANIFEST.json'}
        for name,v in index.items():
            data=z.read(name);assert len(data)==v['bytes'] and sha256(data).hexdigest()==v['sha256']
        for item in manifest['responses']:
            key=item['dataset'],item['model'],item['request_id'];assert key not in seen
            assert json.loads(z.read(item['member']))==exported[key];seen.add(key)
        calibration=manifest['calibration'];assert len(calibration)==manifest['calibration_responses']
        assert len({r['member'] for r in calibration})==len(calibration)
        primary_members={r['member'] for r in manifest['responses']}
        for r in calibration:
            assert r['member'] not in primary_members and json.loads(z.read(r['member']))['request_id']==r['request_id']
    assert seen==set(exported) and len(seen)==manifest['original_response_rows']
    return dict(responses=len(seen),archive_members=len(index),native_fields_exact=True,
        calibration_responses=manifest['calibration_responses'],visual_packet=manifest['visual_packet'])


def verify_joint_graph(z,graph_member):
    obj=json.loads(z.read(graph_member));members={};parent={}
    def root(s):
        while parent[s]!=s:parent[s]=parent[parent[s]];s=parent[s]
        return s
    def join(a,b):
        a,b=root(a),root(b);parent[max(a,b)]=min(a,b)
    for name,h in obj['parent_graphs'].items():
        data=z.read(name);assert sha256(data).hexdigest()==h
        owners={}
        for sid,v in json.loads(data)['members'].items():
            if sid not in members:members[sid]=dict(features=set(),roles=set());parent[sid]=sid
            members[sid]['features'].update(v['features']);members[sid]['roles'].update(v.get('roles',v.get('exposure',[])))
            if v['group'] in owners:join(sid,owners[v['group']])
            else:owners[v['group']]=sid
    owners={}
    for sid,v in members.items():
        for f in v['features']:
            if f in owners:join(sid,owners[f])
            else:owners[f]=sid
    fasta=z.read('review/completion_joint_20261210/all_sequences.fasta');assert sha256(fasta).hexdigest()==obj['sequence_sha256']
    seqs={}
    for part in fasta.decode().split('>')[1:]:
        lines=part.splitlines();sid=lines[0];seq=''.join(lines[1:]);assert sha256(seq.encode()).hexdigest()==sid
        assert sid not in seqs;seqs[sid]=seq
    assert set(seqs)==set(members)
    sources=json.loads(z.read('experiments/completion_joint_20261210/sequence_sources.json'))['files'];source_sequences={}
    for name,h in sources.items():
        data=z.read(name);assert sha256(data).hexdigest()==h
        for part in data.decode().split('>')[1:]:
            lines=part.splitlines();sid=lines[0].split()[0];seq=''.join(lines[1:]);assert sha256(seq.encode()).hexdigest()==sid
            if sid in source_sequences:assert source_sequences[sid]==seq
            source_sequences[sid]=seq
    assert all(source_sequences.get(s)==seq for s,seq in seqs.items())
    alignment=z.read('review/completion_joint_20261210/alignments.tsv');assert sha256(alignment).hexdigest()==obj['alignment_sha256'];edges=0;unique_edges=set()
    for line in alignment.decode().splitlines():
        a,b,pid,n,qc,tc=line.split('\t');assert a in members and b in members
        if (float(pid)>=30 and min(float(qc),float(tc))>=.8) or (float(pid)>=40 and int(n)>=80):
            join(a,b);edges+=1
            if a!=b:unique_edges.add(tuple(sorted((a,b))))
    roles=defaultdict(set)
    for sid,v in members.items():roles[root(sid)].update(v['roles'])
    rebuilt={sid:dict(group='family/'+root(sid)[:20],features=sorted(v['features']),roles=sorted(roles[root(sid)])) for sid,v in members.items()}
    assert rebuilt==obj['members']
    return dict(parent_graphs=len(obj['parent_graphs']),sequences=len(seqs),accepted_alignment_records=edges,unique_nonself_sequence_edges=len(unique_edges),
        components=len({v['group'] for v in rebuilt.values()}),reconstructed_exact=True)


def verify_sources(base):
    source=load(base/'data_manifest/completion_sources_20261210.json')
    assert digest(base/source['archive_path'])==source['archive_sha256']
    with ZipFile(base/source['archive_path']) as z:
        index=json.loads(z.read('ARCHIVE_MANIFEST.json'))
        assert set(z.namelist())==set(index)|{'ARCHIVE_MANIFEST.json'}
        for name,v in index.items():
            b=z.read(name);assert len(b)==v['bytes'] and sha256(b).hexdigest()==v['sha256']
        def read(name):return json.loads(z.read(name))
        graph=read(source['joint_graph']['member'])['members']
        assert sha256(z.read(source['joint_graph']['member'])).hexdigest()==source['joint_graph']['sha256']
        source['joint_graph_verification']=verify_joint_graph(z,source['joint_graph']['member'])
        screen_checks={};screen_sites={};screen_records=[];full_grid_details=[]
        for name,summary in source['screening'].items():
            screened=[json.loads(s) for s in z.read('review/'+name+'/pocket_screen.jsonl').decode().splitlines()]
            fixed=read('experiments/'+name+'/pocket_fixed_sites.json')
            physical=read('experiments/'+name+'/pocket_physical_nomination.json') if 'experiments/'+name+'/pocket_physical_nomination.json' in index else None
            assert len(screened)==len(fixed)==summary['pocket_summary']['fixed_sites']
            if physical is not None:assert len(physical)==summary['pocket_summary']['nominated_physical_pairs']
            assert len({r['candidate']['site_sampling_sha256'] for r in screened})==len(screened)
            assert dict(Counter(r.get('reason','measured') for r in screened))==summary['pocket_summary']['reasons']
            assert all(r['classification']=='evidence_insufficient' for r in screened)
            measurements=full=0
            for r in screened:
                sid=r['candidate']['site_sampling_sha256']
                c=r['candidate'];li=c['ligand_instance']
                key=(c['apo'],c['apo_chain'],c['holo'],c['holo_chain'],li['label_asym_id'],li['auth_chain'],li['auth_seq_id'],li['insertion_code'],li['CCD'])
                screen_records.append(dict(batch=name,site_sampling_sha256=sid,site_key=list(key)))
                if key in screen_sites:
                    prior=screen_sites[key]
                    assert prior['candidate']['site_sampling_sha256']==sid and prior.get('reason')==r.get('reason')
                else:screen_sites[key]=r
                native=read('review/'+name+'/pocket_v2/individual_geometry/'+sid+'.json')
                assert native['row']==r
                if not r.get('checks'):continue
                assert r['source']==r['candidate']['source']
                ms=native['measurements'];measurements+=len(ms);full+=1
                sign=1 if r['delta_aperture']>0 else -1
                assert math.isclose(r['delta_aperture'],r['aperture']['T']-r['aperture']['R'],abs_tol=1e-10)
                for m in ms:
                    delta=m['T']['connected_A3']-m['R']['connected_A3']
                    assert abs(m['delta_connected_A3']-delta)<1e-10
                    assert abs(m['relative']-abs(delta)/max(m['T']['connected_A3'],m['R']['connected_A3'],1e-8))<1e-10
                    assert m['delta_endpoints']==len(m['T']['endpoints'])-len(m['R']['endpoints'])
                    assert abs(m['delta_mc']-(m['T']['mc_free_A3']-m['R']['mc_free_A3']))<1e-10
                primary=[m for m in ms if m['spacing']==.5 and m['probe']==1.4];assert primary
                full_grid_details.append(dict(batch=name,site_sampling_sha256=sid,
                    apo=c['apo'],apo_chain=c['apo_chain'],holo=c['holo'],holo_chain=c['holo_chain'],
                    ligand_instance=li,delta_aperture_A=r['delta_aperture'],
                    primary_signed_volume_range_A3=[min(sign*m['delta_connected_A3'] for m in primary),max(sign*m['delta_connected_A3'] for m in primary)],
                    primary_relative_range=[min(m['relative'] for m in primary),max(m['relative'] for m in primary)],
                    checks=r['checks']))
                for a,b in ((40,.15),(50,.2),(60,.25)):
                    assert r['thresholds'][str((a,b))]==all(sign*m['delta_connected_A3']>=a and m['relative']>=b for m in primary)
                assert r['checks']['primary_volume']==r['thresholds'][str((50,.2))]
                assert r['checks']['directions_all']==all(all(sign*m[k]>0 for k in ('delta_connected_A3','delta_mc','delta_endpoints')) for m in ms)
                assert not all(r['checks'].values())
            screen_checks[name]=dict(fixed_sites=len(screened),full_grid_sites=full,grid_comparisons=measurements,admitted=0)
        source['screening_verification']=screen_checks
        chain_pairs={tuple(sorted(((k[0],k[1]),(k[2],k[3])))) for k in screen_sites}
        source['screening_totals']=dict(records=len(screen_records),unique_sites=len(screen_sites),
            repeated_records=len(screen_records)-len(screen_sites),unordered_chain_pairs=len(chain_pairs),
            distinct_entry_chain_pairs=sum(a[0]!=b[0] for a,b in chain_pairs),
            same_entry_chain_pairs=sum(a[0]==b[0] for a,b in chain_pairs),
            full_grid_unique_sites=sum(bool(r.get('checks')) for r in screen_sites.values()),
            full_grid_details=full_grid_details,
            reasons_unique=dict(Counter(r.get('reason','measured') for r in screen_sites.values())),
            duplicate_records=[r for r in screen_records if sum(x['site_key']==r['site_key'] for x in screen_records)>1])
        visual=read('experiments/visual_natural_20261210/visual_cases.json')
        natural=read('experiments/visual_natural_20261210/natural_cases.json')
        functional=read('experiments/functional_cinnamomin_20261210/functional_questions_private.json')
        assert len(visual)==64 and len(natural)==32 and len(functional)==2
        annot={q['question_id']:q['resolved'] for q in read('review/visual_natural_joint_20261210/summary.json')['rows']}
        contacts={(r['question_id'],r['state']):json.loads(r['prompt'].split('\nInput:\n',1)[1])
            for r in rows(base/'questions/contact.jsonl') if r['condition']=='coordinates' and r['protocol']=='single'}
        for q in visual:
            for s in ('A','B'):
                p=contacts[q['question_id'],s];assert p['sequence']==q['sequence'] and p['query_atoms']==q['query_atoms']
                center=np.mean([p['coordinates'][k] for k in q['query_atoms']],axis=0)
                assert np.allclose(center,q['source_centers'][s],atol=1e-8)
                assert set(p['coordinates'])==set(q['states'][s])
                for k,v in p['coordinates'].items():assert np.allclose(np.array(v)-center,q['states'][s][k],atol=1e-6)
        cache={}
        def ca(h,ch):
            if (h,ch) in cache:return cache[h,ch]
            raw=z.read('raw_structures/'+h+'.cif');assert sha256(raw).hexdigest()==h
            st=gemmi.make_structure_from_block(gemmi.cif.read_string(raw.decode()).sole_block());assert len(st)==1
            points={}
            for chain in st[0]:
                for r in chain:
                    if r.subchain!=ch or r.label_seq is None:continue
                    aa=[a for a in r if a.name=='CA']
                    if len(aa)==1 and aa[0].altloc=='\x00' and aa[0].occ>=.999 and aa[0].b_iso<=80:
                        points[int(r.label_seq)]=np.array(list(aa[0].pos))
            cache[h,ch]=points;return points
        for q in natural:
            raw=q['raw_states'];assert raw['A']['pdb_id']!=raw['B']['pdb_id']
            a,b=(ca(raw[s]['sha256'],raw[s]['label_chain']) for s in ('A','B'))
            common=sorted(a.keys()&b.keys());assert len(common)/len(q['sequence'])>=.8
            rmsd=fit([a[k] for k in common],[b[k] for k in common])[3]
            assert abs(rmsd-q['global_CA_RMSD'])<1e-8 and rmsd>=.5
            tr=q['B_to_A_transform'];rot=np.array(tr['rotation']);assert abs(np.linalg.det(rot)-1)<1e-8
            local=q['local_ids'];fitlocal=fit([a[k] for k in local],[b[k] for k in local])
            assert abs(fitlocal[3]-q['local_CA_RMSD'])<1e-8 and fitlocal[3]<=.25
            for s,points in (('A',a),('B',b)):
                for k,v in q['states'][s].items():
                    xyz=points[int(k.split(':')[1])]
                    if s=='B':xyz=(xyz-tr['B_center'])@rot+tr['A_center']
                    assert np.allclose(xyz,v,atol=1e-6)
            distances=[math.dist(*(q['states'][s][k] for k in q['query_atoms'])) for s in ('A','B')]
            assert abs(distances[1]-distances[0])<=.25001 and min(abs(d-8) for d in distances)>=.99999
            for k in q['distal_ids']:
                assert min(abs(k-int(t.split(':')[1])) for t in q['query_atoms'])>=5
                assert min(math.dist(q['states'][s]['chain_1:'+str(k)+':CA'],q['states'][s][t]) for s in ('A','B') for t in q['query_atoms'])>10
                displacement=math.dist(q['states']['A']['chain_1:'+str(k)+':CA'],q['states']['B']['chain_1:'+str(k)+':CA'])
                assert displacement>=.99999 and abs(displacement-q['distal_displacements'][str(k)])<2e-6
        # Source reconstruction for the new functional family uses label-index positions saved in the case.
        functional_distances=[]
        for q in functional:
            for s,src in q['source_states'].items():
                raw=z.read('raw_structures/'+src['sha256']+'.cif');assert sha256(raw).hexdigest()==src['sha256']
                st=gemmi.make_structure_from_block(gemmi.cif.read_string(raw.decode()).sole_block())
                chain=st[0].find_chain(src['author_chain']);pts=[]
                for patch in q['positions']:
                    xyz=[]
                    for pos in patch:
                        aa=[a for res in chain if res.seqid.num==pos and res.seqid.icode==' ' for a in res if a.name=='CA' and a.altloc=='\x00' and a.occ>=.999]
                        assert len(aa)==1;xyz.append(list(aa[0].pos))
                    pts.append(np.mean(xyz,axis=0))
                distance=math.dist(*pts);assert abs(distance-q['distances'][s])<1e-8;functional_distances.append(distance)
    return source,index,graph,visual,natural,functional,annot,functional_distances


def compute(scores,base,out):
    needed={'visual_contact','natural_outside','functional_cinnamomin'}
    if not needed<=scores.keys():return dict(status='not_registered')
    provenance=verify_originals(base,scores)
    source,index,graph,visual,natural,functional,annot,functional_distances=verify_sources(base)
    cases={q['question_id']:q for q in visual+natural};records=[];batches={};inputs=outputs=images=0
    packet=base/provenance['visual_packet'];packet_hash=None
    with ZipFile(packet) as z:
        locknames=[n for n in z.namelist() if n.endswith('/packet.lock.json')];assert len(locknames)==1
        lockname,=locknames;prefix=lockname.rsplit('/',1)[0]+'/'
        packet_hash=sha256(z.read(lockname)).hexdigest();lock=json.loads(z.read(lockname))
        for n,h in lock['files'].items():assert sha256(z.read(prefix+n)).hexdigest()==h
        packet_requests={q['request_id']:q for q in [json.loads(s) for s in z.read(prefix+'requests.jsonl').decode().splitlines()]}
        assert len(packet_requests)==480
        for ds in ('visual_contact','natural_outside'):
            for r in scores[ds]:
                t,a=r['request'],r['response'];q=cases[t['question_id']];c=t['condition'];target=r['target']
                packet_request=packet_requests[t['request_id']]
                assert sha256(packet_request['prompt'].encode()).hexdigest()==t['prompt_sha256']==a['prompt_sha256']
                assert all(packet_request[k]==t[k] for k in ('question_id','group','condition','cohort'))
                states=q['states']
                if 'swapped' in c:states={'A':states['B'],'B':states['A']}
                elif c=='V_same_A':states={'A':states['A'],'B':states['A']}
                elif c=='V_missing_B':states={'A':states['A'],'B':{}}
                elif c=='S':states={'A':{},'B':{}}
                answers={s:('contact' if math.dist(*(atoms[k] for k in q['query_atoms']))<8 else 'no_contact') for s,atoms in states.items() if all(k in atoms for k in q['query_atoms'])}
                assert all(target['answer_'+s]==answers.get(s) for s in ('A','B'))
                assert target['change']==(label(answers['A'],answers['B']) if len(answers)==2 else None)
                assert target['abstain']==(len(answers)!=2)
                data=json.loads(packet_request['prompt'].split('\nInput:\n',1)[1])
                assert data['query_atoms']==q['query_atoms'] and data['contact_cutoff_angstrom']==8
                if c not in ('F','S','N_facts') and not c.startswith('V'):
                    expected=states
                    if c=='N_local':expected={s:{k:v for k,v in atoms.items() if int(k.split(':')[1]) in q['local_ids']} for s,atoms in states.items()}
                    if c.endswith('_SE3'):
                        rot=np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])
                        expected={s:{k:np.round(np.array(v)@rot+[11.,-7.,3.],6).tolist() for k,v in atoms.items()} for s,atoms in expected.items()}
                    assert data['states']==expected
                elif c in ('F','N_facts'):
                    for s,fact in data['facts'].items():
                        assert fact['atom_pair']==q['query_atoms'] and abs(fact['distance_angstrom']-target['distances'][s])<=1e-6
                elif c=='S':assert data['sequence']==q['sequence'] and 'states' not in data and 'facts' not in data
                assert a['packet_sha256']==packet_hash and a['finite_logits_checked']
                usage=a['inputs'];assert usage['input_tokens']<=8192 and a['output_tokens']<=128
                assert usage['image_count']==int('image' in t)
                if 'image' in t:
                    assert sha256(z.read(prefix+t['image'])).hexdigest()==t['image_sha256']==a['image_sha256']
                    assert a['vision_encoder_calls_in_batch']>0 and usage['pixel_values_shape'][0]==sum(int(np.prod(v)) for v in usage['image_grid_thw'])
                joint=graph[sha256(q['sequence'].encode()).hexdigest()]['group']
                rec=dict(question_id=q['question_id'],condition=c,group=t['group'],joint_group=joint,annotation_resolved=annot[q['question_id']],target_change=target['change'],**r['score'])
                rec.update(at_output_limit=a['output_tokens']==128,blank=not a['raw_response'].strip());records.append(rec)
                batches[a['job']+'|'+'|'.join(a['batch_request_ids'])]=a['batch_seconds']
                inputs+=usage['input_tokens'];outputs+=a['output_tokens'];images+=usage['image_count']
    assert len(records)==480 and images==128
    tables=[]
    for c in sorted({r['condition'] for r in records}):
        part=[r for r in records if r['condition']==c]
        tables.append(dict(condition=c,questions=len(part),resolved_annotation_questions=sum(r['annotation_resolved'] for r in part),
            target_changes=dict(Counter(str(r['target_change']) for r in part)),
            by_target_change={str(change):dict(n=len(rr),pair_correct=sum(r['pair_correct'] for r in rr),
                triplet_correct=sum(r['triplet_correct'] for r in rr))
                for change in sorted({r['target_change'] for r in part},key=str)
                for rr in [[r for r in part if r['target_change']==change]]},
            predictions=dict(Counter(json.dumps(r['prediction'],sort_keys=True) for r in part)),
            output_limit_hits=sum(r['at_output_limit'] for r in part),blank=sum(r['blank'] for r in part),
            metrics={m:{k:cluster([(r,r[m]) for r in part],k) for k in ('group','joint_group')} for m in ('schema_valid','pair_correct','triplet_correct','abstention_correct')}))
    by={(r['question_id'],r['condition']):r for r in records};comparisons=[]
    for l,r in [('V','C'),('V','F'),('N_outside','N_local'),('N_outside_SE3','N_outside'),('N_outside_swapped','N_outside'),('V_SE3','V'),('V_swapped','V')]:
        ids=sorted({q for q,c in by if c==l}&{q for q,c in by if c==r})
        values=[(by[q,l],int(by[q,l]['triplet_correct'])-int(by[q,r]['triplet_correct'])) for q in ids]
        consistency=[];both_valid=both_correct=0
        for qid in ids:
            a,b=by[qid,l],by[qid,r];ap,bp=a['prediction'],b['prediction'];ok=bool(ap and bp)
            both_valid+=ok;both_correct+=a['triplet_correct'] and b['triplet_correct']
            if ok and 'swapped' in l:
                ap=dict(ap,answer_A=ap['answer_B'],answer_B=ap['answer_A'],change={'gained':'lost','lost':'gained','retained':'retained','absent':'absent',None:None}[ap['change']])
            consistency.append((a,bool(ok and ap==bp)))
        comparisons.append(dict(left=l,right=r,delta_triplet={k:cluster(values,k) for k in ('group','joint_group')},
            left_only=sum(v==1 for _,v in values),right_only=sum(v==-1 for _,v in values),both_valid=both_valid,both_correct=both_correct,
            prediction_consistency={k:cluster(consistency,k) for k in ('group','joint_group')}))
    visual_result=dict(tables=tables,comparisons=comparisons,usage=dict(input_tokens=inputs,output_tokens=outputs,images=images,batches=len(batches),sum_batch_seconds=sum(batches.values())),
        source_verification=dict(visual_questions=64,natural_pairs=32,natural_atoms_recovered=True,functional_state_distances=len(functional_distances)))
    save(out/'visual_natural_metrics.json',visual_result)
    from visual_choice_metrics import compute as compute_choice
    choice=compute_choice(scores,base,out,graph,visual,provenance['visual_packet'])
    # Reconcile the E6 frozen questions against the same full graph used above.
    vfamilies={q['question_id']:graph[sha256(q['sequence'].encode()).hexdigest()] for q in visual}
    e6_clear={q for q,v in vfamilies.items() if not any(s.startswith('E6') for s in v['roles'])}
    e6_rows=[dict(r,current_group=vfamilies[r['request']['question_id']]['group']) for r in scores['training'] if r['request']['condition']=='paired']
    assert {r['request']['question_id'] for r in e6_rows}==set(vfamilies)
    e6_tables=[]
    for arm in sorted({r['model'].split('/')[0] for r in e6_rows}):
        for subset in ('all','E6_clear'):
            part=[r for r in e6_rows if r['model'].split('/')[0]==arm and (subset=='all' or r['request']['question_id'] in e6_clear)]
            e6_tables.append(dict(arm=arm,subset=subset,questions=len({r['request']['question_id'] for r in part}),
                configurations=len({r['model'] for r in part}),metrics={k:cluster([(r,r['score'][k]) for r in part],'current_group') for k in ('labels_correct','complete_answer_correct')}))
    e6_buckets=defaultdict(list)
    for r in e6_rows:e6_buckets[r['model'].split('/')[0],r['request']['question_id']].append(r['score'])
    e6_diffs=[]
    for arm in ('paired','paired_plus_invariance','paired_plus_evidence'):
        for subset,ids in (('all',set(vfamilies)),('E6_clear',e6_clear)):
            metrics={}
            for k in ('labels_correct','complete_answer_correct'):
                vals=[(dict(group=vfamilies[q]['group']),float(np.mean([v[k] for v in e6_buckets[arm,q]]))-float(np.mean([v[k] for v in e6_buckets['single_state',q]]))) for q in sorted(ids)]
                metrics[k]=cluster(vals,'group')
            e6_diffs.append(dict(left=arm,right='single_state',subset=subset,metrics=metrics))
    e6_current=dict(frozen_questions=len(vfamilies),clear_questions=len(e6_clear),clear_groups=len({vfamilies[q]['group'] for q in e6_clear}),
        E6_connected_questions=len(vfamilies)-len(e6_clear),tables=e6_tables,
        paired_differences=e6_diffs,
        records=[dict(question_id=q,**v) for q,v in sorted(vfamilies.items())])
    protocol_rows=[dict(r,current_group=vfamilies[r['question_id']]['group']) for r in load(out/'single_dual_question_scores.json')]
    protocol_tables=[]
    for arm in sorted({r['arm'] for r in protocol_rows}):
        for subset in ('all','E6_clear'):
            part=[r for r in protocol_rows if r['arm']==arm and (subset=='all' or r['question_id'] in e6_clear)]
            protocol_tables.append(dict(arm=arm,subset=subset,questions=len({r['question_id'] for r in part}),
                configurations=len({r['model'] for r in part}),metrics={k:cluster([(r,r[k]) for r in part],'current_group')
                    for k in ('single_pair','dual_pair','dual_triplet','single_complete','dual_complete','delta_pair','delta_triplet')}))
    e6_current['protocol_tables']=protocol_tables
    # Latest graph is used for this update; the prior December 9 frozen table remains reproducible.
    all_cases=load(base/'labels_private/functional_source_cases.json')+functional
    with ZipFile(base/'data_manifest/family_extension_evidence_20261209.zip') as z:
        for name in ('independent_families_20261209','independent_functional_t4_20261209'):
            all_cases+=json.loads(z.read('experiments/'+name+'/functional_questions_private.json'))
    fmap={q['question_id']:graph[sha256(q['sequence'].encode()).hexdigest()] for q in all_cases}
    clear={q for q,v in fmap.items() if not any(s.startswith('E6') for s in v['roles'])}
    covered=dict(questions=len(fmap),families=len({v['group'] for v in fmap.values()}),E6_clear_questions=len(clear),E6_clear_families=len({fmap[q]['group'] for q in clear}))
    pooled=[];all_functional=[]
    for ds in ('functional','functional_extension','functional_cinnamomin'):
        for r in scores[ds]:all_functional.append(dict(r,latest_group=fmap[r['request']['question_id']]['group']))
    for model in sorted({r['model'] for r in all_functional}):
        for condition in sorted({r['request']['condition'] for r in all_functional}):
            for subset in ('all','E6_clear'):
                part=[r for r in all_functional if r['model']==model and r['request']['condition']==condition and (subset=='all' or r['request']['question_id'] in clear)]
                if part:pooled.append(dict(model=model,condition=condition,subset=subset,metric=cluster([(r,r['score']['complete_correct']) for r in part],'latest_group')))
    confirm=defaultdict(set);directions=defaultdict(set)
    old_ids={q['question_id'] for q in load(base/'labels_private/functional_source_cases.json')}
    for q in all_cases:
        if q['question_id'] in old_ids:continue
        v=fmap[q['question_id']];assert not any(s.startswith(('E6','pilot')) for s in v['roles'])
        confirm[v['group']].add(q['question_id']);directions[q['change']].add(v['group'])
    register=load(base/'configs/completion_20261210/confirmation_register.json')
    primary={fmap[r['primary_question']]['group']:r['primary_question'] for r in register['functional']};precision=[]
    assert len(primary)==len(register['functional'])
    assert set(primary)==set(confirm) and all(q in confirm[g] for g,q in primary.items())
    for model in sorted({r['model'] for r in all_functional}):
        selected=[r for r in all_functional if r['model']==model and r['request']['condition']=='paired' and r['request']['question_id']==primary.get(r['latest_group'])]
        assert len(selected)==len(confirm)
        k=sum(r['score']['complete_correct'] for r in selected);ci=wilson(k,len(selected))
        precision.append(dict(model=model,correct=k,families=len(selected),ci95=ci,observed_full_width=ci[1]-ci[0],planned_families=93,missing_families=93-len(selected)))
    distance_source=load(base/'labels_private/evidence/distance_family_expansion_20261129/questions_private.json')
    quality=rows(base/'data_manifest/selection/distance_family_expansion_20261129/source_quality_audit.jsonl')
    original_primary={q['question_id'] for q in quality if q['cohort']=='family_isolated' and q['quality_qualified']}
    latest=[]
    for q in distance_source:
        v=graph[sha256(q['sequence'].encode()).hexdigest()]
        latest.append(dict(question_id=q['question_id'],original_group=q['group'],group=v['group'],roles=v['roles'],
            original_primary=q['question_id'] in original_primary,E6_clear=not any(s.startswith('E6') for s in v['roles'])))
    distance_clear={q['question_id']:q['group'] for q in latest if q['original_primary'] and q['E6_clear']}
    distance_tables=[]
    for model in sorted({r['model'] for r in scores['distance']}):
        for c in ('paired','facts','fixed_tools','agent'):
            part=[dict(group=distance_clear[r['request']['question_id']],correct=r['score']['complete_correct']) for r in scores['distance']
                if r['model']==model and r['request']['condition']==c and r['request']['question_id'] in distance_clear]
            distance_tables.append(dict(model=model,condition=c,metric=cluster([(r,r['correct']) for r in part],'group')))
    # Reconcile the prior pilot units without changing their measured outcomes or precision targets.
    old_source=load(base/'data_manifest/family_extension_20261209.json')
    with ZipFile(base/old_source['archive']['path']) as z:oldgraph=json.loads(z.read(old_source['joint_graph']['member']))['members']
    remap=defaultdict(set)
    for sid,v in oldgraph.items():remap[v['group']].add(graph[sid]['group'])
    assert all(len(v)==1 for v in remap.values())
    current_interfaces=interface_accounting(scores,base,graph,{k:next(iter(v)) for k,v in remap.items()})
    pilot=load(base/'configs/independent_families_20261209/joint_sample_size.json')
    buckets=defaultdict(list)
    for r in pilot['pilot_primary_rows']:
        v=dict(r,previous_joint_family=r['family'],family=next(iter(remap[r['family']])))
        buckets[v['panel'],v['model'],v['family']].append(v)
    pilot_rows=[min(v,key=lambda r:sha256(r['question'].encode()).hexdigest()) for v in buckets.values()]
    design=[]
    for panel,model in sorted({(r['panel'],r['model']) for r in pilot_rows}):
        part=[r for r in pilot_rows if r['panel']==panel and r['model']==model];k=sum(r['correct'] for r in part)
        design.append(dict(panel=panel,model=model,pilot_families=len(part),pilot_correct=k,pilot_ci95=wilson(k,len(part)),
            planning_rate_envelope=[0,1],primary_full_width=.20,required_families=93))
    result=dict(status='passed',provenance=provenance,source_members=len(index),coverage=covered,functional_pooled=pooled,
        functional_primary=primary,functional_precision=precision,direction_families={k:len(directions[k]) for k in ('increased','decreased','stable')},
        distance_current=dict(records=latest,clear_primary=len(distance_clear),clear_primary_families=len(set(distance_clear.values())),tables=distance_tables),
        current_pilot_design=dict(rows=pilot_rows,panel_design=design,confirmation_families=93,per_class_families=39,paired_difference_families=171),
        screening=source['screening'],screening_verification=source['screening_verification'],screening_totals=source['screening_totals'],joint_graph_verification=source['joint_graph_verification'],current_interfaces=current_interfaces,
        visual_and_natural=visual_result,visual_choice=choice,e6_current=e6_current)
    save(out/'completion_metrics.json',result)
    return dict(status='passed',responses=provenance['responses'],coverage=covered,visual_questions=64,natural_pairs=32,strict_pocket_new_families=sum(v['pocket_summary']['admitted_families'] for v in source['screening'].values()))


def interface_accounting(scores,base,graph,remap):
    def family(seq):return graph[sha256(seq.encode()).hexdigest()]['group']
    mapping={};aa=dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),'ARNDCQEGHILKMFPSTWYV'))
    for q in rows(base/'questions/bsa_six_groups.jsonl'):
        if q['condition']!='sequence_only':continue
        seqs=json.loads(q['prompt'].split('Data follows.\n',1)[1])['sequences']
        groups={family(''.join(aa[a] for a in s)) for s in seqs};assert len(groups)==1
        mapping[q['question_id']]=next(iter(groups))
    for q in rows(base/'questions/composition.jsonl'):
        if q.get('task') not in ('interface_angle','interface_count') or q['condition']!='sequence':continue
        seqs=json.loads(q['prompt'].split('Input:\n',1)[1])['sequences']
        groups={family(s) for s in seqs.values()};assert len(groups)==1
        mapping[q['question_id']]=next(iter(groups))
    for ds in ('composition_extension','composition_confirmation','bsa_extension'):
        for r in scores[ds]:mapping[r['request']['question_id']]=remap[r['request']['group']]
    tables=[];coverage={}
    for panel,sets in [('BSA',('bsa_six_groups','bsa_extension')),('interface_angle',('composition','composition_extension','composition_confirmation')),('interface_count',('composition','composition_extension','composition_confirmation'))]:
        rr=[dict(r,latest_group=mapping[r['request']['question_id']]) for ds in sets for r in scores[ds]
            if panel=='BSA' or r['request'].get('task')==panel]
        coverage[panel]=dict(questions=len({r['request']['question_id'] for r in rr}),families=len({r['latest_group'] for r in rr}))
        for c in sorted({r['request']['condition'] for r in rr}):
            part=[r for r in rr if r['request']['condition']==c]
            tables.append(dict(panel=panel,condition=c,metric=cluster([(r,r['score']['complete_correct']) for r in part],'latest_group')))
    # Reuse frozen family primary questions, then audit the current graph for new exposure.
    frozen=load(base/'results/family_extension_metrics.json')['confirmation_primary_rows'];primary=[]
    for r in frozen:
        if r['panel']=='functional':continue
        g=remap[r['family']];roles={role for v in graph.values() if v['group']==g for role in v['roles']}
        assert not any(s.startswith(('E6','pilot')) for s in roles)
        primary.append(dict(r,previous_family=r['family'],family=g))
    return dict(coverage=coverage,tables=tables,confirmation_primary=primary)


if __name__=='__main__':
    result=verify_sources(Path(__file__).resolve().parents[1])
    print(json.dumps(dict(source_members=len(result[1]),visual_questions=len(result[3]),natural_pairs=len(result[4]),functional_state_distances=len(result[7]))))
