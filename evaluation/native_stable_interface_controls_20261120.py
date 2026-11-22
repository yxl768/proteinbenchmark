"""Identify family-audited stable controls from true complete heteromer pairs."""
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation import native_heterocomplexes_20261110 as geometry
from evaluation.native_family_expansion_20261115 import complete_state,digest
from evaluation.native_model_system_siblings_20261120 import SETS
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation.md_reaudit_pockets_20261114 import fetch

NAME='native_stable_interface_controls_20261120'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))


def mappings(meta,chain):
    types={}
    for typ in ('CATH','Pfam'):
        matched=set();positions=set()
        for key,val in meta.get(typ,{}).items():
            if typ=='CATH' and key.split('.')[0] not in {'1','2','3','4'}:continue
            for m in val['mappings']:
                if m.get('struct_asym_id',m['chain_id'])!=chain['label_chain']:continue
                matched.add(key)
                positions.update(range(m['start']['residue_number'],m['end']['residue_number']+1))
        types[typ]=sorted(matched)
        if typ=='CATH':
            length=len(chain['sequence']);types['coverage']=len(positions & set(range(1,length+1)))/length
    return types


def fasta(p,body):
    if p.exists():assert p.read_text()==body
    else:p.write_text(body,encoding='ascii')


def run():
    parents=[ROOT/'review'/('native_model_system_siblings_'+str(i)+'_20261120') for i in range(3)]
    previous=ROOT/'review/native_pool_extension_20261117';old=load(previous/'family_independence_audit.json')
    old_cdk=ROOT/'review/native_cdk2_exact_partners_20261117'
    old2=load(old_cdk/'family_independence_audit.json')
    domain_old={k for p in old['records'] for k in p['CATH']}|{k for c in old2['checks'] for k in c['CATH']}
    pfam_old={k for filename in old['source_metadata_sha256'] for k in next(iter(load(ROOT/filename).values())).get('Pfam',{})}
    pfam_old.update(k for c in old2['checks'] for k in c['Pfam'])
    src=inspect.getsource(geometry.make_pair)
    pred="geo.require(any(q['change'] in ('gained','lost') for q in qs),'no_contact_change_at_frozen_margin')"
    assert src.count(pred)==1
    stable=src.replace(pred,"geo.require({q['change'] for q in qs}=={'retained','absent'} and len(qs)==6,'not_six_margin_stable_queries')")
    existing=EXP/'protocol.json'
    original_code='55a08f63343db8c7428ca1675978c18806552edec3c5546587f4a2fa6ba3f997'
    if existing.exists():assert sha256(existing)=='0c39bf08798f69b48ed5e90c7205955b74bb7e3a6d655faa664329b2bf58de43'
    freeze(existing,dict(selection='Use every previous five-anchor candidate that completed structural checks but had no gained/lost query at the 7/9 A margin. Retain identical/full biological assemblies, every original coordinate, independent raw mmCIF recomputation and three deterministic queries per stable class. All six selected questions must be stable; no claim about all near-threshold contacts. Select the SHA-first family-eligible pair per independent interaction system. Exclude any CATH/Pfam partner overlap or MMseqs2 homology with five earlier native families and between admitted systems. Require >=80% per-chain CATH coverage and concordant CATH/Pfam in both states. A diagnostic control cohort, with no newly admitted rearranged interfaces.',
        parents={str(p.name):sha256(p/'pair_audit.jsonl') for p in parents},geometry_sha256=sha256(geometry.__file__),
        stable_function_sha256=hashlib.sha256(stable.encode()).hexdigest(),previous_family_audits=[sha256(previous/'family_independence_audit.json'),sha256(old_cdk/'family_independence_audit.json')],code_sha256=original_code))
    freeze(EXP/'rejection_handling.json',dict(parent_sha256=sha256(existing),implementation_sha256=sha256(__file__),
        change='Record a candidate without six original-margin questions as excluded and continue to the next preregistered pair. Same acceptance rule.'))
    namespace=dict(geometry.__dict__);exec(compile(stable,'<original geometry with stable-control acceptance>','exec'),namespace)
    geometry.geo.read_cif=lru_cache(maxsize=4)(geometry.geo.read_cif)
    candidates=[];audit=[];annotations={}
    for i,parent in enumerate(parents):
        paths={r['pdb']:ROOT/r['path'] for r in read_jsonl(parent/'state_audit.jsonl') if r['eligible']}
        states={}
        for row in read_jsonl(parent/'pair_audit.jsonl'):
            if row.get('reason')!='no_contact_change_at_frozen_margin':continue
            a,b=row['A'],row['B']
            for pdb in (a,b):
                if pdb not in states:states[pdb]=complete_state(paths[pdb])
                if pdb not in annotations:
                    ann=RES/'annotations'/(pdb+'.json')
                    fetch('https://www.ebi.ac.uk/pdbe/api/mappings/'+pdb.lower(),ann)
                    annotations[pdb]=load(ann)[pdb.lower()]
            group=SETS[i][row['seed']]
            try:case=namespace['make_pair'](dict(name=group,reference=a),b,states[a],states[b])
            except ValueError as exc:
                if str(exc)!='not_six_margin_stable_queries':raise
                audit.append(dict(pair_id=group+'/'+a+'_'+b,group=group,checks=[],reasons=[str(exc)],accepted=False))
                continue
            check=dict(pair_id=case['pair_id'],group=group,checks=[],reasons=[])
            audit.append(check);domains=defaultdict(set)
            for s,pdb in [('A',a),('B',b)]:
                for chain in states[pdb]['chains']:
                    m=mappings(annotations[pdb],chain);seq=digest(chain['sequence'])
                    check['checks'].append(dict(state=s,pdb=pdb,chain=chain['label_chain'],sequence_sha256=seq,**m))
                    if m['coverage']<.8 or not m['CATH'] or not m['Pfam']:check['reasons'].append('unresolved_domain_or_coverage')
                    if set(m['CATH'])&domain_old or set(m['Pfam'])&pfam_old:check['reasons'].append('previous_native_domain')
                    domains[seq].add((tuple(m['CATH']),tuple(m['Pfam'])))
            if any(len(v)!=1 for v in domains.values()):check['reasons'].append('domain_discordance')
            candidates.append((case,check))
    OUT.mkdir(exist_ok=True,parents=True)
    seqs={digest(c['sequence']):c['sequence'] for case,_ in candidates for c in case['states']['A']['chains']}
    if seqs:
        newfa=OUT/'new.fasta';oldfa=OUT/'references.fasta';aln=OUT/'alignments.tsv'
        new=''.join('>'+k+'\n'+v+'\n' for k,v in sorted(seqs.items()));fasta(newfa,new)
        combined=''.join('>old_'+l[1:]+'\n' if l.startswith('>') else l+'\n' for p in (previous/'native_family_sequences.fasta',old_cdk/'new_partners.fasta') for l in p.read_text().splitlines())+new
        fasta(oldfa,combined)
        if not aln.exists():
            cmd=[str(ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'),'easy-search',str(newfa),str(oldfa),str(aln),str(OUT/'mmseqs_work'),
                '--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
            with (OUT/'mmseqs.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        matches=defaultdict(set)
        for line in aln.read_text().splitlines():
            q,t,sim,n,cq,ct,*_=line.split('\t')
            if float(sim)>=30 and min(float(cq),float(ct))>=.8 or float(sim)>=40 and int(n)>=80:matches[q].add(t)
    else:matches={}
    accepted=[];old_sequences=set();taken=set();registry=load(ROOT/'experiments/strict_family_search_20261120/exclusion_registry.json')
    for case,check in sorted(candidates,key=lambda row:digest(row[0]['pair_id'])):
        g=check['group'];ch=check['checks']
        ps={p for c in ch for p in c['Pfam']};ds={d for c in ch for d in c['CATH']};ss={c['sequence_sha256'] for c in ch}
        homologs={t for q in ss for t in matches.get(q,())}
        if any(t.startswith('old_') for t in homologs):check['reasons'].append('prior_sequence_homology')
        if g in taken:check['reasons'].append('same_interaction_system')
        elif ps&pfam_old or ds&domain_old or homologs&old_sequences:check['reasons'].append('domain_or_sequence_overlap')
        check['reasons']=sorted(set(check['reasons']));check['accepted']=not check['reasons']
        check['wider_benchmark_overlap']={'CATH':sorted(ds&set(registry['CATH'])),'Pfam':sorted(ps&set(registry['Pfam']))}
        if check['accepted']:
            accepted.append(case);taken.add(g);pfam_old.update(ps);domain_old.update(ds);old_sequences.update(ss)
    write_jsonl(OUT/'family_audit.jsonl',audit);write_jsonl(OUT/'qualified_stable_cases.jsonl',accepted)
    result=dict(complete_pairs=len(audit),source_interaction_groups=len({c['group'] for c in audit}),assessed_native_control_families=len(accepted),
        new_rearranged_interface_families=0,qualified_pairs=[c['pair_id'] for c in accepted],stable_questions=sum(len(c['questions']) for c in accepted),
        prior_native_families=5,prospective_wider_blind=False,model_outputs=0,
        annotation_sha256={p:sha256(RES/'annotations'/(p+'.json')) for p in annotations},decisions=dict(Counter(r for c in audit for r in c['reasons'])))
    dump(OUT/'summary.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':run()
