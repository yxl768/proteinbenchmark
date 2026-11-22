"""Verify both new partners against all four previous native panel families."""
from pathlib import Path
import subprocess
from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation.native_family_packet_20261115 import freeze
from evaluation.md_reaudit_pockets_20261114 import fetch
from evaluation.remaining_qa_packet_20261111 import digest

OUT=ROOT/'review/native_cdk2_exact_partners_20261117'
RES=ROOT/'resources/native_cdk2_exact_partners_20261117'
PRIOR=ROOT/'review/native_pool_extension_20261117'

def run():
    case,=read_jsonl(OUT/'eligible_cases.jsonl')
    old=load(PRIOR/'family_independence_audit.json');checks=[];ann={}
    old_domains={key for panel in old['records'] for key in panel['CATH']}
    old_pfam=set()
    for f in old['source_metadata_sha256']:
        old_pfam.update(next(iter(load(ROOT/f).values())).get('Pfam',{}))
    sets={};seqs={};errors=[]
    for side,st in case['states'].items():
        pdb=Path(st['source_path']).stem.upper()
        path=RES/'annotations'/(pdb+'.json')
        fetch('https://www.ebi.ac.uk/pdbe/api/mappings/'+pdb.lower(),path)
        metadata=load(path)[pdb.lower()];ann[pdb]=sha256(path)
        for c in st['chains']:
            seq=c['sequence'];s=digest(seq);seqs[s]=seq;domains=set();covered=set();pfam=set()
            def matches(m):return m.get('struct_asym_id',m['chain_id'])==c['label_chain']
            for typ in ('CATH','Pfam'):
                for key,val in metadata.get(typ,{}).items():
                    for m in val['mappings']:
                        if not matches(m):continue
                        if typ=='Pfam':pfam.add(key);continue
                        if key.split('.')[0] not in {'1','2','3','4'}:continue
                        domains.add(key);covered.update(range(m['start']['residue_number'],m['end']['residue_number']+1))
            coverage=len(covered.intersection(range(1,len(seq)+1)))/len(seq)
            checks.append(dict(state=side,chain=c['label_chain'],residues=len(seq),sequence_sha256=s,CATH=sorted(domains),Pfam=sorted(pfam),coverage=coverage))
            if coverage<.8 or not domains or not pfam or domains & old_domains or pfam & old_pfam:errors.append('domain_coverage_or_overlap')
            if s in sets and sets[s]!=(domains,pfam):errors.append('domain_discordance')
            sets[s]=(domains,pfam)
    fasta=OUT/'new_partners.fasta';body=''.join('>'+k+'\n'+v+'\n' for k,v in sorted(seqs.items()))
    if fasta.exists():assert fasta.read_text()==body
    else:fasta.write_text(body,encoding='ascii')
    old_seq=PRIOR/'native_family_sequences.fasta';aln=OUT/'new_vs_old.tsv'
    if not aln.exists():
        args=[str(ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'),'easy-search',str(fasta),str(old_seq),str(aln),str(OUT/'mmseqs_work'),'--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
        with (OUT/'new_vs_old.log').open('w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
    homology=[]
    for line in aln.read_text().splitlines():
        a,b,identity,n,qc,tc,*_=line.split('\t')
        if float(identity)>=30 and min(float(qc),float(tc))>=.8 or float(identity)>=40 and int(n)>=80:homology.append(line)
    if homology:errors.append('sequence_homology_to_previous_native_panel')
    registry=load(ROOT/'experiments/cryptobank_pocket_20261117/exclusion_registry.json')
    result=dict(passed=not errors,new_native_families=int(not errors),previous_families=4,checks=checks,errors=errors,
        overlap_with_wider_historical_CATH=sorted(set.union(*(v[0] for v in sets.values()))&set(registry['CATH'])),
        new_vs_old_homology=homology,alignment_sha256=sha256(aln),previous_sequences_sha256=sha256(old_seq),annotation_sha256=ann,
        prospective_family_blind=False,selected_case_sha256=sha256(OUT/'eligible_cases.jsonl'))
    freeze(OUT/'family_independence_audit.json',result);print(result)

if __name__=='__main__':run()
