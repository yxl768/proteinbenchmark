"""Audit the sole newly eligible native pair against the existing native panel."""
import subprocess
from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation.native_family_packet_20261115 import freeze
from evaluation.remaining_qa_packet_20261111 import digest

OUT=ROOT/'review/native_pool_extension_20261117'
def main():
    cases=read_jsonl(OUT/'eligible_cases.jsonl');assert len(cases)==1
    old=read_jsonl(ROOT/'review/native_family_expansion_20261115/selected_cases_pending_family_audit.jsonl')+read_jsonl(ROOT/'review/remaining_tasks_20261110/heteromers/selected_cases.jsonl')
    sequences={};records=[];source_hashes={}
    for case in cases+old:
        domains=[];coverage=[]
        for side,state in case['states'].items():
            pdb=(ROOT/state['source_path']).stem.upper()
            folder='native_pool_extension_20261117' if case in cases else 'native_family_expansion_20261115'
            path=ROOT/'resources'/folder/'annotations'/(pdb+'.json')
            d=load(path)[pdb.lower()];cath=set(d.get('CATH',{}));assert len(cath)==1
            source_hashes[path.relative_to(ROOT).as_posix()]=sha256(path);domains.append(cath)
            for c in state['chains']:
                sequences[digest(c['sequence'])]=dict(sequence=c['sequence'],family=next(iter(cath)))
                if case in cases:
                    covered=set()
                    for value in d['CATH'].values():
                        for m in value['mappings']:
                            if m.get('struct_asym_id',m['chain_id'])==c['label_chain']:
                                covered.update(range(m['start']['residue_number'],m['end']['residue_number']+1))
                    fraction=len(covered&set(range(1,len(c['sequence'])+1)))/len(c['sequence'])
                    assert fraction>=.8
                    coverage.append(dict(state=side,chain=c['label_chain'],coverage=fraction))
        assert domains[0]==domains[1]
        records.append(dict(pair_id=case['pair_id'],CATH=sorted(domains[0]),added_to_native_panel=case in cases,chain_coverage=coverage))
    assert len({r['CATH'][0] for r in records})==4
    fasta=OUT/'native_family_sequences.fasta';fasta.write_text(''.join('>'+k+'\n'+v['sequence']+'\n' for k,v in sorted(sequences.items())))
    align=OUT/'native_family_all_vs_all.tsv'
    args=[str(ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'),'easy-search',str(fasta),str(fasta),str(align),str(OUT/'mmseqs_work'),'--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
    if not align.exists():
        with (OUT/'mmseqs.log').open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
    edges=[]
    for line in align.read_text().splitlines():
        a,b,pid,length,qcov,tcov,*_=line.split('\t');identity=float(pid)/100
        if a!=b and ((identity>=.3 and min(float(qcov),float(tcov))>=.8) or (identity>=.4 and int(length)>=80)):
            assert sequences[a]['family']==sequences[b]['family'],'cross_family_homology'
            edges.append(dict(a=a,b=b,identity=identity,length=int(length)))
    registry=load(ROOT/'experiments/pocket_family_blind_20261115/exclusion_registry.json')
    newcath=records[0]['CATH'][0]
    report=dict(passed=True,new_native_families=1,total_native_families=4,records=records,sequence_count=len(sequences),sequence_edges=edges,
        all_vs_all_sha256=sha256(align),source_metadata_sha256=source_hashes,source_screen_sha256=sha256(OUT/'screen.jsonl'),
        already_in_historical_CATH_registry=newcath in registry['CATH'],family_blind_claim=False,
        caveat='One additional family within the native-LLM panel; deposited biological dimers, no functional oligomerization or strict-pocket claim, no pretraining-decontamination claim.',script_sha256=sha256(__file__))
    freeze(OUT/'family_independence_audit.json',report)
    print({k:report[k] for k in ['passed','new_native_families','total_native_families','already_in_historical_CATH_registry']})
if __name__=='__main__':main()
