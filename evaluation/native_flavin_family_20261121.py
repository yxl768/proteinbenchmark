"""Audit both partners of the diffraction-distinct stable assembly against the native family panel."""
from collections import defaultdict
import hashlib
import inspect
import subprocess

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import native_flavin_siblings_20261121 as sibling
from evaluation import native_stable_interface_controls_20261120 as stable
from evaluation.pocket_family_blind_20261115 import freeze

NAME='native_flavin_family_20261121'
EXP,OUT,RES=(ROOT/folder/NAME for folder in ('experiments','review','resources'))


def run():
    old=ROOT/'review/native_pool_extension_20261117';cdk=ROOT/'review/native_cdk2_exact_partners_20261117';yeast=ROOT/'review/native_stable_diffraction_20261120'
    old_audit=load(old/'family_independence_audit.json');cdk_audit=load(cdk/'family_independence_audit.json')
    yeast_audit=read_jsonl(yeast/'family_audit.jsonl');assert all(r['accepted'] for r in yeast_audit)
    previous_domains={k for r in old_audit['records'] for k in r['CATH']}|{k for r in cdk_audit['checks'] for k in r['CATH']}
    previous_pfam={k for p in old_audit['source_metadata_sha256'] for k in next(iter(load(ROOT/p).values())).get('Pfam',{})}
    previous_pfam.update(k for r in cdk_audit['checks'] for k in r['Pfam'])
    yeast_seq={c['sequence'] for case in read_jsonl(yeast/'qualified_stable_cases.jsonl') for c in case['states']['A']['chains']}
    for r in yeast_audit:
        previous_domains.update(k for c in r['checks'] for k in c['CATH']);previous_pfam.update(k for c in r['checks'] for k in c['Pfam'])
    prior_fasta=[old/'native_family_sequences.fasta',cdk/'new_partners.fasta']
    source=sibling.OUT/'pair_audit.jsonl'
    freeze(EXP/'protocol.json',dict(source_sha256=sha256(source),implementation=sha256(__file__),stable_method_sha256=sha256(stable.EXP/'protocol.json'),
        reference_files={p.relative_to(ROOT).as_posix():sha256(p) for p in (*prior_fasta,old/'family_independence_audit.json',cdk/'family_independence_audit.json',yeast/'family_audit.jsonl',yeast/'qualified_stable_cases.jsonl')},
        selection='Every independent-diffraction pair passing the original full native structure gate but having only stable contacts. Apply the published 7/9 A stable-control construction, six independent mmCIF checks. Require concordant CATH/Pfam with >=80% CATH coverage in each copy in both states, no previous native family/similarity for either partner, including the recently added yeast stable family. Report wider historical domain overlap separately.'))
    paths={r['pdb']:ROOT/r['file'] for r in read_jsonl(sibling.OUT/'state_audit.jsonl') if r['passed']}
    rec,=[r for r in read_jsonl(source) if r['diffraction']=='distinct' and r['geometry']=='no_contact_change_at_frozen_margin']
    a,b=rec['A'],rec['B'];states={p:stable.complete_state(paths[p]) for p in (a,b)}
    src=inspect.getsource(stable.geometry.make_pair)
    src=src.replace("geo.require(any(q['change'] in ('gained','lost') for q in qs),'no_contact_change_at_frozen_margin')",
                    "geo.require({q['change'] for q in qs}=={'retained','absent'} and len(qs)==6,'not_six_margin_stable_queries')")
    assert hashlib.sha256(src.encode()).hexdigest()==load(stable.EXP/'protocol.json')['stable_function_sha256']
    ns=dict(stable.geometry.__dict__);exec(compile(src,'<frozen stable contact geometry>','exec'),ns)
    case=ns['make_pair'](dict(name='flavin_electron_transfer',reference=a),b,states[a],states[b]);assert len(case['questions'])==6
    check=dict(group=case['group'],pair_id=case['pair_id'],checks=[],annotation_sha256={});domains=defaultdict(set);problems=set()
    for part,p in [('A',a),('B',b)]:
        ann=RES/'annotations'/(p+'.json');stable.fetch('https://www.ebi.ac.uk/pdbe/api/mappings/'+p.lower(),ann)
        receipt=load(ann.with_suffix('.json.source.json'));assert receipt['sha256']==sha256(ann);check['annotation_sha256'][p]=sha256(ann)
        for chain in states[p]['chains']:
            m=stable.mappings(load(ann)[p.lower()],chain);seq=stable.digest(chain['sequence']);domains[seq].add((tuple(m['CATH']),tuple(m['Pfam'])))
            check['checks'].append(dict(state=part,pdb=p,chain=chain['label_chain'],sequence_sha256=seq,**m))
            if m['coverage']<.8 or not m['CATH'] or not m['Pfam']:problems.add('unresolved_domain_or_coverage')
            if set(m['CATH'])&previous_domains or set(m['Pfam'])&previous_pfam:problems.add('previous_native_domain')
    if any(len(v)!=1 for v in domains.values()):problems.add('domain_discordance')
    seqs={stable.digest(c['sequence']):c['sequence'] for c in states[a]['chains']};OUT.mkdir(exist_ok=True,parents=True)
    query=OUT/'new.fasta';target=OUT/'previous.fasta';aln=OUT/'alignments.tsv'
    stable.fasta(query,''.join('>'+k+'\n'+s+'\n' for k,s in sorted(seqs.items())))
    stable.fasta(target,''.join(p.read_text().rstrip()+'\n' for p in prior_fasta)+''.join('>yeast_'+stable.digest(s)+'\n'+s+'\n' for s in sorted(yeast_seq)))
    if not aln.is_file():
        exe=ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'
        args=[str(exe),'easy-search',str(query),str(target),str(aln),str(OUT/'mmseqs_work'),'--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
        with (OUT/'mmseqs.log').open('w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
    for line in aln.read_text().splitlines():
        _,_,sim,n,qc,tc,*_=line.split('\t')
        if (float(sim)>=30 and min(float(qc),float(tc))>=.8) or (float(sim)>=40 and int(n)>=80):problems.add('prior_sequence_homology')
    reg=load(ROOT/'experiments/strict_family_search_20261120/exclusion_registry.json')
    check['wider_benchmark_overlap']={typ:sorted({k for r in check['checks'] for k in r[typ]}&set(reg[typ])) for typ in ('CATH','Pfam')}
    check.update(accepted=not problems,reasons=sorted(problems),alignments_sha256=sha256(aln))
    write_jsonl(OUT/'family_audit.jsonl',[check]);write_jsonl(OUT/'qualified_stable_cases.jsonl',[case] if not problems else [])
    write_jsonl(OUT/'independent_geometry.jsonl',case['questions'])
    result=dict(qualified_native_stable_families=int(not problems),stable_questions_with_coordinates=6,changed_questions=0,reasons=sorted(problems),wider_benchmark_overlap=check['wider_benchmark_overlap'])
    dump(OUT/'summary.json',result);print('FLAVIN_FAMILY',result)


if __name__=='__main__':run()
