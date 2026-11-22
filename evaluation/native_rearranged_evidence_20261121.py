"""Check diffraction and partner family independence for observed natural interface changes."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import subprocess

import gemmi
import numpy as np
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import native_partial_geometry_20261121 as observed
from evaluation import native_stable_interface_controls_20261120 as family
from evaluation import native_stable_diffraction_20261120 as diffraction
from evaluation.pocket_family_blind_20261115 import freeze

NAME='native_rearranged_evidence_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))


def reflections(pdb):
    try:
        return diffraction.factors(pdb)
    except (OSError,ValueError,RuntimeError) as error:
        return pdb,dict(error=str(error))


def compare_diffraction(a,b,paths,factors):
    if any(isinstance(factors[k],dict) for k in (a,b)):
        return dict(decision='unavailable',details={k:factors[k] for k in (a,b) if isinstance(factors[k],dict)})
    cells=[gemmi.read_structure(str(paths[k])).cell for k in (a,b)]
    values=[[v.a,v.b,v.c,v.alpha,v.beta,v.gamma] for v in cells]
    d=max(abs(i-j)/min(i,j) for i,j in zip(values[0][:3],values[1][:3]))
    angle=max(abs(i-j) for i,j in zip(values[0][3:],values[1][3:]))
    r,s=[factors[k][0] for k in (a,b)]
    shared=sorted(r.keys()&s.keys())
    frac=len(shared)/min(len(r),len(s))
    rho=float(np.corrcoef([r[k] for k in shared],[s[k] for k in shared])[0,1]) if len(shared)>1 else None
    duplicate=d<.0001 and angle<.01 and frac>=.99 and rho is not None and rho>=.9995
    distinct=len(shared)>=3000 and frac>=.50 and (d>=.01 or angle>=.5) and rho is not None and rho<.9995
    return dict(decision='distinct' if distinct else 'duplicate' if duplicate else 'unresolved',common_hkl=len(shared),
        shared_fraction=frac,pearson_amplitude=rho,unit_cells=values,max_relative_cell_change=d,max_angle_change=angle,
        structure_factor_sha256=[factors[k][2] for k in (a,b)])


def run():
    origin=observed.OUT/'pair_geometry.jsonl'
    atoms=observed.OUT/'observed_atoms.jsonl'
    cases=[r for r in read_jsonl(origin) if r['changed']]
    pdbs=sorted({r[k] for r in cases for k in ('A','B')})
    paths={r['pdb']:ROOT/r['path'] for r in read_jsonl(atoms) if r['pdb'] in pdbs}
    controls=ROOT/'review/native_flavin_family_20261121'
    prior_seqs=controls/'previous.fasta'
    old=ROOT/'review/native_pool_extension_20261117/family_independence_audit.json'
    cdk=ROOT/'review/native_cdk2_exact_partners_20261117/family_independence_audit.json'
    yeast=ROOT/'review/native_stable_diffraction_20261120/family_audit.jsonl'
    freeze(EXP/'protocol.json',dict(code_sha256=sha256(__file__),inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in (origin,atoms,old,cdk,yeast,prior_seqs)},
        scope='Check every newly measured physical pair with a 7/9 A interface change on all common observed residues. Apply previously registered common reflection, unit-cell, alignment and both-partner domain criteria independent of full-backbone model support. Report by unique partner system. A repeated accession or shared family cannot create another independent unit.'))
    assert set(paths)==set(pdbs)
    with patch.object(diffraction,'RES',RES),ThreadPoolExecutor(max_workers=3) as pool:
        factors=dict(pool.map(reflections,pdbs))
    base=load(old)
    old_cath={k for r in base['records'] for k in r['CATH']}
    old_pfam={k for f in base['source_metadata_sha256'] for k in next(iter(load(ROOT/f).values())).get('Pfam',{})}
    for r in [*load(cdk)['checks'],*(c for y in read_jsonl(yeast) for c in y['checks'])]:
        old_cath.update(r['CATH'])
        old_pfam.update(r['Pfam'])
    checks={};seqs={};raw_mapping={}
    for pdb,path in paths.items():
        state=observed.geometry.state(path,max_chains=12)
        target=RES/'annotations'/(pdb+'.json')
        family.fetch('https://www.ebi.ac.uk/pdbe/api/mappings/'+pdb.lower(),target)
        assert sha256(target)==load(target.with_suffix('.json.source.json'))['sha256']
        raw_mapping[pdb]=sha256(target)
        chains={}
        for c in state['chains']:
            seq_sha=family.digest(c['sequence'])
            seqs[seq_sha]=c['sequence']
            chains[c['label_chain']]=dict(sequence_sha256=seq_sha,**family.mappings(load(target)[pdb.lower()],c))
        checks[pdb]=chains
    query=OUT/'observed_partners.fasta'
    query.parent.mkdir(exist_ok=True,parents=True)
    family.fasta(query,''.join('>'+h+'\n'+s+'\n' for h,s in sorted(seqs.items())))
    aln=OUT/'previous_alignment.tsv'
    if not aln.exists():
        args=[str(ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'),'easy-search',str(query),str(prior_seqs),str(aln),str(OUT/'mmseqs_work'),
              '--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
        with (OUT/'mmseqs.log').open('w') as log:
            subprocess.run(args,check=True,stdout=log,stderr=subprocess.STDOUT)
    homology=set()
    for line in aln.read_text().splitlines():
        q,t,pct,n,qc,tc,*_=line.split('\t')
        if (float(pct)>=30 and min(float(qc),float(tc))>=.8) or (float(pct)>=40 and int(n)>=80):
            homology.add(q)
    rows=[]
    for case in cases:
        a,b=case['A'],case['B']
        domains=defaultdict(set);reasons=set()
        for c in [*checks[a].values(),*checks[b].values()]:
            domains[c['sequence_sha256']].add((tuple(c['CATH']),tuple(c['Pfam'])))
            if not c['CATH'] or not c['Pfam'] or c['coverage']<.8:reasons.add('unresolved_domain_or_coverage')
            if old_cath.intersection(c['CATH']) or old_pfam.intersection(c['Pfam']):reasons.add('previous_native_domain')
            if c['sequence_sha256'] in homology:reasons.add('previous_native_sequence_homology')
        if any(len(x)!=1 for x in domains.values()):reasons.add('domain_discordance')
        obs=compare_diffraction(a,b,paths,factors)
        rows.append(dict(A=a,B=b,system=case['system'],diffraction=obs,family_clear=not reasons,family_reasons=sorted(reasons),
                         native_eligible=case['qualified_native_pair'],checks={p:checks[p] for p in (a,b)}))
    write_jsonl(OUT/'pair_evidence.jsonl',rows)
    qualified={r['system'] for r in rows if r['diffraction']['decision']=='distinct' and r['family_clear']}
    result=dict(pairs=len(rows),distinct_diffraction=sum(r['diffraction']['decision']=='distinct' for r in rows),
        family_cleared_pairs=sum(r['family_clear'] for r in rows),systems_passing_both=sorted(qualified),
        qualified_full_native_pairs=sum(r['native_eligible'] and r['family_clear'] and r['diffraction']['decision']=='distinct' for r in rows),
        alignment_sha256=sha256(aln),mapping_sha256=raw_mapping,rows_sha256=sha256(OUT/'pair_evidence.jsonl'))
    dump(OUT/'summary.json',result)
    print('REARRANGED_EVIDENCE',result,flush=True)


if __name__=='__main__':
    run()
