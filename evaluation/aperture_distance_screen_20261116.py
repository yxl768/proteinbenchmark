"""Separate CA aperture-distance audit; never relabel failed strict-pocket examples."""
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib
import json
import math
import subprocess
import gemmi
import numpy as np
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from conformation_grounding import release_task_recompute as geo
from evaluation import crossfamily_pockets_20261110 as pocket
from evaluation.pocket_family_blind_20261115 import freeze

EXP=ROOT/'experiments/aperture_distance_20261116'
OUT=ROOT/'review/aperture_distance_20261116'
SOURCES=[ROOT/'review/pocket_family_blind_20261115/geometry_cases.jsonl',
         ROOT/'review/pocket_blind_metadata_retry_20261116/geometry_cases.jsonl']


def digest(s):return hashlib.sha256(s.encode()).hexdigest()


@lru_cache(maxsize=100)
def state(pdb,auth):
    s=pocket.state(pdb,auth);d=geo.read_cif(s['file']);seq=d['sequences'][s['label']]
    ca={}
    for i in range(1,len(seq)+1):
        try:ca[i]=np.array(geo.atom(d,s['label'],i,'CA')['xyz'])
        except ValueError:pass
    return s,d,ca


def main():
    EXP.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(date='2026-11-16',source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in SOURCES},
        scope='CA centroid separation at deterministic ligand-lining patches, separate from strict composite opening, full-atom pocket accessibility, and literature-validated functional gates.',
        geometry_prior_exposure=True,model_output_prior_exposure=False,family_blind_composite_test=False,
        selection='All138 previously family-isolated APObind specs. Fixed existing reference patch definition; require exact canonical full chemical sequences, distinct single-model experimental deposits, complete unambiguous full-occupancy query CAs, >=80percent common valid CA coverage, global aligned CA RMSD>=0.25A. Retain all rejection records.',
        stable='|delta|<=0.25A inside the original stable class0.5A. Not duplicates or rigidly transformed copies.',
        changed='|delta|>0.5A. Mid-margin stable0.25..0.5A retained in screen but not sampled.',
        sampling='One hash-ranked question per connected family and stratum(changed/stable). Family components join any shared CATH, Pfam, or MMseqs global30percent80percent-both or local40percent80res homology. No model outputs used.',
        prior_isolation='Reuse frozen754-member/E6/domain exclusion audits; candidate models have not answered these questions. Prior geometry exposure prevents claiming untouched prospective blind labels.',
        strict_pocket_thresholds_changed=False,script_sha256=sha256(__file__))
    freeze(EXP/'screen_protocol.json',protocol)
    sources=[r for p in SOURCES for r in read_jsonl(p)]
    assert len(sources)==138
    specs={r['candidate']['physical_sampling_sha256']:r['candidate'] for r in sources}
    keys=sorted(specs);parent={k:k for k in keys}
    def root(k):
        while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
        return k
    def join(a,b):
        a,b=root(a),root(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    ann={k:set(v['conservative_family'].removeprefix('CATH:').split(','))|set(v['source_pfams']) for k,v in specs.items()}
    for i,a in enumerate(keys):
        for b in keys[i+1:]:
            if ann[a]&ann[b] or specs[a]['sequence']==specs[b]['sequence']:join(a,b)
    seqs={digest(v['sequence']):v['sequence'] for v in specs.values()}
    fasta=OUT/'candidate_sequences.fasta';text=''.join('>'+k+'\n'+s+'\n' for k,s in sorted(seqs.items()))
    if fasta.exists():assert fasta.read_text()==text
    else:fasta.write_text(text)
    align=OUT/'candidate_self.tsv'
    if not align.exists():
        args=[str(ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'),'easy-search',str(fasta),str(fasta),str(align),str(OUT/'mmseqs_work'),
              '--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
        with (OUT/'mmseqs.log').open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
    seqkeys=defaultdict(list)
    for k,s in specs.items():seqkeys[digest(s['sequence'])].append(k)
    for line in align.read_text().splitlines():
        a,b,pid,n,qcov,tcov,*_=line.split('\t');pid=float(pid)/100
        if (pid>=.3 and min(float(qcov),float(tcov))>=.8) or (pid>=.4 and int(n)>=80):
            for x in seqkeys[a]:
                for y in seqkeys[b]:join(x,y)
    groups={k:'aperture_family/'+root(k)[:16] for k in keys}
    freeze(EXP/'family_components.json',dict(candidate_groups=groups,components=len(set(groups.values())),
        alignment_sha256=sha256(align),annotation_sources=protocol['source_sha256']))
    rows=[];good=defaultdict(list)
    for i,r in enumerate(sources,1):
        s=r['candidate'];key=s['physical_sampling_sha256'];row=dict(candidate_id=key,group=groups[key],apo=s['apo'],holo=s['holo'])
        rows.append(row)
        try:
            pf=r.get('preflight',{});geo.require('aperture_patches' in pf,'fixed_aperture_definition_unavailable')
            geo.require(s['apo']!=s['holo'],'same_deposit')
            states=[state(s['holo'],s['holo_chain']),state(s['apo'],s['apo_chain'])]
            a,da,ca=states[0];b,db,cb=states[1]
            geo.require(a['seq']==b['seq'] and set(a['seq'])<=set(geo.SIDE),'full_chemical_sequence_mismatch')
            patches=pf['aperture_patches'];positions=set(x for p in patches for x in p)
            geo.require(positions<=ca.keys() and positions<=cb.keys(),'query_CA_incomplete_or_ambiguous')
            common=sorted(ca.keys()&cb.keys());coverage=len(common)/len(a['seq'])
            geo.require(coverage>=.8,'low_valid_common_CA_coverage')
            x=np.array([ca[j] for j in common]);y=np.array([cb[j] for j in common]);x-=x.mean(0);y-=y.mean(0)
            u,_,vh=np.linalg.svd(y.T@x);rot=u@vh
            if np.linalg.det(rot)<0:u[:,-1]*=-1;rot=u@vh
            rmsd=float(np.sqrt(np.mean(np.sum((y@rot-x)**2,axis=1))))
            row.update(common_CA_coverage=coverage,global_CA_rmsd=rmsd)
            geo.require(rmsd>=.25,'global_change_below_0.25_A')
            atoms={};distances={};provenance={}
            for side,(ss,dd,cc) in zip(('A','B'),states):
                centers=[np.mean([cc[j] for j in pp],axis=0) for pp in patches];d=math.dist(*centers)
                origin=np.mean(centers,axis=0)
                atoms[side]={str(j):np.round(cc[j]-origin,4).tolist() for j in sorted(positions)}
                distances[side]=d
                provenance[side]=dict(path=ss['file'].relative_to(ROOT).as_posix(),sha256=sha256(ss['file']),label_chain=ss['label'],author_chain=s['holo_chain'] if side=='A' else s['apo_chain'],pdb_id=s['holo'] if side=='A' else s['apo'])
            delta=distances['B']-distances['A'];label='increased' if delta>.5 else 'decreased' if delta<-.5 else 'stable'
            row.update(status='measured',distances=distances,delta=delta,change=label)
            geo.require(abs(delta)<=.25 or abs(delta)>.5,'stable_selection_margin_0.25_to_0.5')
            stratum='stable' if abs(delta)<=.25 else 'changed'
            q=dict(question_id='AD'+key[:16],task='gate',subtask='geometric_aperture_distance',pair_id='aperture/'+s['holo']+'_'+s['apo'],
                group=groups[key],positions=patches,sequence=s['sequence'],atoms=atoms,distances=distances,change=label,selection_stratum=stratum,
                global_CA_rmsd=rmsd,common_CA_coverage=coverage,source_states=provenance,source_candidate_id=key,
                original_strict_pocket_status=r['classification'],not_a_strict_opening_label=True)
            good[groups[key],stratum].append(q);row['eligible']=True
        except (ValueError,KeyError,IndexError) as exc:row.update(eligible=False,reason=str(exc))
        if i%20==0:print('APERTURE_AUDIT',i,'/',len(sources),flush=True)
    selected=[min(v,key=lambda q:digest(q['question_id'])) for k,v in sorted(good.items())]
    freeze(EXP/'questions_private.json',selected)
    write_jsonl(OUT/'candidates.jsonl',rows)
    summary=dict(screened=len(rows),eligible=sum(r.get('eligible',False) for r in rows),questions=len(selected),
        families=len({q['group'] for q in selected}),by_stratum=dict(Counter(q['selection_stratum'] for q in selected)),
        by_change=dict(Counter(q['change'] for q in selected)),rejections=dict(Counter(r['reason'] for r in rows if not r.get('eligible',False))),
        model_generations=0,strict_positive_pocket_labels_added=0,prospective_blind_composite_test=False)
    dump(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
