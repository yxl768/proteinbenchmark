"""Audit simulation-group dependencies and score calibration of native first-token readouts."""
from collections import defaultdict
from itertools import combinations
from statistics import mean
import subprocess

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256


def simulation_groups():
    folder=ROOT/'review/atlas_family_panel_20261121';source=ROOT/'experiments/atlas_family_panel_20261121/selected.json'
    proteins={r['id']:r for r in load(source)};parents={k:k for k in proteins};edges=defaultdict(set)
    def root(k):
        while k!=parents[k]:
            parents[k]=parents[parents[k]];k=parents[k]
        return k
    def connect(a,b,reason):
        left,right=sorted((root(a),root(b)));parents[right]=left
        edges[tuple(sorted((a,b)))].add(reason)
    for a,b in combinations(sorted(proteins),2):
        for k in ('CATH','ECOD_H','Pfam'):
            if set(proteins[a][k]) & set(proteins[b][k]):connect(a,b,k)
    fasta=folder/'all_selected.fasta';content=''.join(f'>{k}\n{r["sequence"]}\n' for k,r in sorted(proteins.items()))
    if fasta.is_file():assert fasta.read_text()==content
    else:fasta.write_text(content,encoding='ascii')
    exe=ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'
    result=folder/'all_selected_mmseqs.tsv';temp=result.with_suffix('.partial.tsv')
    if not result.is_file():
        cmd=[str(exe),'easy-search',str(fasta),str(fasta),str(temp),str(folder/'all_selected_search'),'--min-seq-id','0.3',
            '-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov']
        with (folder/'all_selected_mmseqs.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        temp.replace(result)
    selfs=set()
    for line in result.read_text().splitlines():
        a,b,pident,length,qcov,tcov=line.split('\t')
        if a==b:selfs.add(a);continue
        if (float(pident)>=30 and min(float(qcov),float(tcov))>=.8) or (float(pident)>=40 and int(length)>=80):connect(a,b,'MMseqs2')
    assert selfs==set(proteins)
    groups=defaultdict(list)
    for k in sorted(proteins):groups[root(k)].append(k)
    summary=load(folder/'summary.json')
    assert summary['completed_proteins']==len(proteins)==50 and summary['selected_sha256']==sha256(source)
    for k,expected in summary['member_receipts'].items():
        member=folder/'individual'/(k+'.json');assert sha256(member)==expected
        data=load(member);archive=ROOT/'resources/atlas_stress_20261121'/(k+'.zip')
        assert sha256(archive)==data['archive_sha256']==load(archive.with_suffix('.source.json'))['sha256']
    output=dict(proteins=len(proteins),distinct_UniProt=len({r['uniprot'] for r in proteins.values()}),operational_groups=len(groups),
        groups=groups,edges=[dict(a=a,b=b,flags=sorted(flags)) for (a,b),flags in edges.items()],
        known_CATH_and_ECOD=sum(bool(p['CATH'] and p['ECOD_H']) for p in proteins.values()),known_Pfam=sum(bool(p['Pfam']) for p in proteins.values()),
        raw_archives_independently_hashed=len(proteins),source_sha256=sha256(source),mmseqs_sha256=sha256(result),binary_sha256=sha256(exe))
    dump(folder/'group_audit.json',output)
    print('ATLAS_GROUPS',len(groups),len(proteins))


def calibration():
    folder=ROOT/'review/guide_reaudit_20261121';path=folder/'native_probability_rows.jsonl'
    rows=read_jsonl(path);base=load(folder/'summary.json')['native'];assert len(rows)==len({r['request_id'] for r in rows})==208
    def bins(records):
        by=defaultdict(list)
        for r in records:
            score=max(r['conditional_probs'].values());assert abs(score-r['conditional_confidence'])<1e-10
            by[min(4,int(5*score))].append(r)
        cells=[]
        for i in range(5):
            subset=by[i]
            cells.append(dict(lower=i/5,upper=(i+1)/5,n=len(subset),
                correct=sum(r['restricted_correct'] for r in subset),average_confidence=mean(r['conditional_confidence'] for r in subset) if subset else None))
        ece=sum(abs(c['correct']-c['n']*c['average_confidence']) for c in cells if c['n'])/len(records)
        return dict(ECE=ece,cells=cells)
    output={}
    for cond in sorted(base):
        part=[r for r in rows if r['condition']==cond];assert len(part)==52 and len({r['question_id'] for r in part})==26
        multiple={g:bins([r for r in part if r['group']==g]) for g in sorted({r['group'] for r in part})}
        assert len(multiple)==3
        output[cond]=dict(pooled=bins(part),by_complex=multiple,macro_complex_ECE=mean(r['ECE'] for r in multiple.values()))
    dump(folder/'native_calibration.json',dict(raw_scored_sha256=sha256(path),scored_responses=208,independent_complexes=3,
        definition='Five fixed equal-width bins for the correct-option probability conditional on the five response options; confidence is the maximum of the conditional probabilities. The label is the correctness of the highest-probability option. Both option orders retained within each complex.',conditions=output))
    print('NATIVE_ECE',[(c,round(v['pooled']['ECE'],4)) for c,v in output.items()])


if __name__=='__main__':simulation_groups();calibration()
