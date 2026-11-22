"""Recompute natural gate-distance cases separately from strict pocket-opening labels."""
from collections import Counter,defaultdict
from functools import lru_cache
import json
import math
import subprocess
import numpy as np
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from conformation_grounding import release_task_recompute as geo
from evaluation.aperture_distance_screen_20261116 import digest
from evaluation.crossfamily_pockets_20261110 import state
from evaluation.native_family_packet_20261115 import freeze
from evaluation.remaining_qa_packet_20261111 import build_question
from evaluation.aperture_followup_tools_20261117 import fixed_workflow
from evaluation.score_remaining_qa_20261113 import score_row

OUT=ROOT/'review/cryptobank_aperture_20261118'
EXP=ROOT/'experiments/cryptobank_aperture_20261118'
CASES=[ROOT/'review'/n for n in ['cryptobank_pocket_20261117/geometry_cases.jsonl','cryptobank_remainder_20261117/technical_recovery/reconciled_cases.jsonl','cryptobank_high_resolution_20261117/geometry_cases.jsonl']]
PREVIOUS=ROOT/'experiments/aperture_distance_20261116/questions_private.json'

@lru_cache(maxsize=180)
def atoms(pdb,auth):
    s=state(pdb,auth);doc=geo.read_cif(s['file']);xyz={}
    for idx in range(1,len(s['seq'])+1):
        try:xyz[idx]=np.asarray(geo.atom(doc,s['label'],idx,'CA')['xyz'])
        except ValueError:continue
    return tuple(s['seq']),xyz,dict(pdb_id=pdb,author_chain=auth,label_chain=s['label'],path=s['file'].relative_to(ROOT).as_posix(),sha256=sha256(s['file']))

def components(candidates):
    seqs={digest(r['sequence']):r['sequence'] for r in candidates}
    features=defaultdict(set)
    for r in candidates:
        features[digest(r['sequence'])].update(set(r['source_pfams'])|set(r['conservative_family'][5:].split(',')))
    parent={s:s for s in seqs}
    def root(s):
        while parent[s]!=s:parent[s]=parent[parent[s]];s=parent[s]
        return s
    def join(a,b):
        x,y=root(a),root(b);parent[max(x,y)]=min(x,y)
    for a in seqs:
        for b in seqs:
            if a<b and features[a]&features[b]:join(a,b)
    fasta=OUT/'pool.fasta';body=''.join('>'+s+'\n'+v+'\n' for s,v in sorted(seqs.items()))
    OUT.mkdir(parents=True,exist_ok=True)
    if fasta.exists():assert fasta.read_text()==body
    else:fasta.write_text(body,encoding='ascii')
    matches=OUT/'within_pool.tsv'
    if not matches.exists():
        args=[str(ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'),'easy-search',str(fasta),str(fasta),str(matches),str(OUT/'mmseqs_work'),'--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov']
        with (OUT/'mmseqs.log').open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
    for line in matches.read_text().splitlines():
        a,b,ident,n,qcov,tcov=line.split('\t')
        if (float(ident)>=30 and min(float(qcov),float(tcov))>=.8) or (float(ident)>=40 and int(n)>=80):join(a,b)
    return {s:'aperture_family/'+root(s)[:16] for s in seqs}

def run():
    prior=load(PREVIOUS);prior_source=[r for n in ['pocket_family_blind_20261115','pocket_blind_metadata_retry_20261116'] for r in read_jsonl(ROOT/'review'/n/'geometry_cases.jsonl')]
    source=[r for p in CASES for r in read_jsonl(p)]
    assert len({r['candidate']['physical_sampling_sha256'] for r in source})==len(source)
    protocol=dict(source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in CASES},previous_questions_sha256=sha256(PREVIOUS),
        selection='Freeze all qualifying cohort records before measuring new distances. Keep the original fixed two ligand-lining patches, canonical identical chemical sequences, all query CAs at occupancy one, common CA coverage >=80%, distinct single-model structures, proper-rotation aligned CA RMSD >=0.25 A and original 0.5 A change boundary. Natural stable inclusion |delta|<=0.25 A. Exclude all PDBs used for the eight earlier questions.',
        sample='Union shared CATH, Pfam, identical sequences and frozen MMseqs 30%/80% both or 40%/80 residues. One SHA-selected question per connected component and signed change stratum; forbid reuse of the same unordered PDB pair within the selected panel. Measures geometric opening, not validated functional gating.',
        model_outputs_for_selection=False,geometry_previously_exposed=True,unchanged_strict_pocket_labels=True)
    freeze(EXP/'protocol.json',protocol)
    groups=components([r['candidate'] for r in source+prior_source])
    excluded={st['pdb_id'] for q in prior for st in q['source_states'].values()}
    old_groups={groups[digest(q['sequence'])] for q in prior}
    rows=[];good=defaultdict(list)
    for rec in source:
        s=rec['candidate'];key=s['physical_sampling_sha256'];gid=groups[digest(s['sequence'])]
        row=dict(candidate_id=key,pdb=[s['holo'],s['apo']],group=gid);rows.append(row)
        try:
            patches=rec.get('preflight',{}).get('aperture_patches')
            geo.require(bool(patches),'fixed_patches_unavailable')
            geo.require(s['holo']!=s['apo'] and not excluded.intersection(row['pdb']),'reused_prior_deposit_or_self')
            states=[atoms(s[k],s[k+'_chain']) for k in ['holo','apo']]
            seq0,a,_=states[0];seq1,b,_=states[1]
            geo.require(seq0==seq1 and set(seq0)<=set(geo.SIDE),'full_sequence')
            ids=sorted(set(a)&set(b));pos=set(sum(patches,[]));coverage=len(ids)/len(seq0)
            geo.require(coverage>=.8 and pos<=set(ids),'incomplete_query_or_common_CA')
            x,y=[np.array([v[i] for i in ids]) for v in [a,b]];x-=x.mean(axis=0);y-=y.mean(axis=0)
            u,_,vt=np.linalg.svd(y.T@x)
            if np.linalg.det(u@vt)<0:u[:,-1]*=-1
            rmsd=float(np.sqrt(np.sum((y@u@vt-x)**2)/len(ids)));geo.require(rmsd>=.25,'global_change_below_0.25_A')
            ds={};coords={};provenance={}
            for side,(_,v,src) in zip('AB',states):
                centers=np.array([np.mean([v[j] for j in pp],axis=0) for pp in patches])
                ds[side]=math.dist(*centers);coords[side]={str(j):(v[j]-centers.mean(axis=0)).round(4).tolist() for j in sorted(pos)};provenance[side]=src
            delta=ds['B']-ds['A'];row.update(distances=ds,delta=delta,global_CA_rmsd=rmsd)
            geo.require(abs(delta)<=.25 or abs(delta)>.5,'stable_margin_0.25_to_0.5')
            label='increased' if delta>.5 else 'decreased' if delta<-.5 else 'stable'
            row.update(eligible=True,change=label)
            q=dict(question_id='AC'+key[:16],pair_id='aperture/'+s['holo']+'_'+s['apo'],group=gid,task='gate',positions=patches,sequence=s['sequence'],atoms=coords,distances=ds,change=label,global_CA_rmsd=rmsd,common_CA_coverage=coverage,source_states=provenance,source_candidate_id=key,not_a_strict_opening_label=True)
            good[gid,label].append(q)
        except (ValueError,KeyError,IndexError) as e:row.update(eligible=False,reason=str(e))
    selected=[];pairs=set()
    for key in sorted(good,key=lambda k:(len(good[k]),k)):
        for q in sorted(good[key],key=lambda q:digest(q['question_id'])):
            pair=tuple(sorted(s['pdb_id'] for s in q['source_states'].values()))
            if pair in pairs:continue
            selected.append(q);pairs.add(pair);break
    freeze(EXP/'questions_private.json',selected);write_jsonl(OUT/'screen.jsonl',rows)
    fixed=[]
    for q in selected:
        prompt,t=build_question(q,'paired');data=json.loads(prompt.split('Data: ',1)[1]);ans,trace=fixed_workflow(data)
        meta={k:q[k] for k in ['question_id','pair_id','task','group']};meta.update(condition='paired',request_id=digest(q['question_id']+'|fixed')[:24]);t.update(meta)
        score=score_row(meta,t,dict(raw_response=json.dumps(ans),output_tokens=1))
        assert score['complete_answer_correct'] and all(abs(ans['distance_'+s]-q['distances'][s])<.002 for s in 'AB')
        fixed.append(dict(question_id=q['question_id'],trace=trace,score=score))
    write_jsonl(OUT/'fixed_workflow.jsonl',fixed)
    summary=dict(screened=len(rows),with_fixed_patches=sum('aperture_patches' in r.get('preflight',{}) for r in source),eligible=sum(r['eligible'] for r in rows),questions=len(selected),families=len({q['group'] for q in selected}),panel_components_absent_from_original_six=len({q['group'] for q in selected}-old_groups),by_change=dict(Counter(q['change'] for q in selected)),fixed_workflow_correct=len(fixed),fixed_calls=sum(len(r['trace']) for r in fixed),LLM_generations=0,strict_labels_added=0,rejections=dict(Counter(r['reason'] for r in rows if not r['eligible'])))
    dump(OUT/'summary.json',summary);print(json.dumps(summary))

if __name__=='__main__':run()
