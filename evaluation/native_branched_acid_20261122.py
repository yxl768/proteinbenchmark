"""Same-lattice, independently collected diffraction and matched native four-chain QA."""
import argparse
from datetime import date
import inspect
import subprocess

import gemmi
import numpy as np
from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation import native_glycine_assembly_20261122 as reference
from evaluation import score_native_glycine_20261122 as scoring
from evaluation.native_family_packet_20261115 import freeze


NAME='native_branched_acid_20261122'
EXP,OUT=(ROOT/d/NAME for d in ('experiments','review'))
POSITION_COUNT=1382
PAIR=('1UMC','1UMD')
WORKER=EXP/'worker.py'


def verify_data():
    met=ROOT/'review/native_metabolic_common_20261122'
    evidence=ROOT/'review/native_metabolic_evidence_20261122/pair_evidence.jsonl'
    records=read_jsonl(evidence);chosen,=[r for r in records if (r['A'],r['B'])==PAIR]
    assert chosen['family_clear'] and chosen['diffraction']['decision']=='unresolved'
    chem=load(met/'query_chemistry_summary.json')['summary'][chosen['system']+'/'+'_'.join(PAIR)]
    assert chem['questions']==chem['complete_all_query_sidechains']==9 and not chem['directly_covalent_queries']
    source=ROOT/'experiments/native_metabolic_common_20261122/selection.json'
    freeze(EXP/'eligibility.json',dict(selection=sha256(source),diffraction=sha256(evidence),
        prior_four_chain_protocol=sha256(reference.EXP/'protocol.json'),implementation=sha256(__file__),
        rule='Separate same-lattice diagnostic. Among the two newly measured high-margin branched-chain metabolic pairs select only pairs with different deposited acquisition beamlines, dates and wavelengths, matching full chemical partner constructs, independent homologous-family review and no covalent modification at any query residue. Verify non-identical experimental amplitude arrays and separately retained uncertainty estimates by resolution shell. Keep original common-reflection heuristic unresolved. No claim of a different crystal specimen or a different crystal form. Freeze all nine natural questions and score prospectively under the same six free-response and four choice conditions as the glycine assembly.'))
    atoms={r['pdb']:r for r in read_jsonl(met/'observed_atoms.jsonl')}
    data_dir=ROOT/'resources/native_metabolic_evidence_20261122/diffraction'
    crystal={};states={};sig={}
    for pdb in ('1UMB','1UMC','1UMD'):
        f=ROOT/atoms[pdb]['path'];assert sha256(f)==atoms[pdb]['sha256']
        st=reference.geometry.state(f);states[pdb]=st
        b=gemmi.cif.read(str(f)).sole_block()
        def field(x):return gemmi.cif.as_string(b.find_value(x))
        pol={e:tuple(m for q,n,m in b.find('_entity_poly_seq.',['entity_id','num','mon_id']) if q==e) for e in b.find_values('_entity_poly.entity_id')}
        ids=dict(tuple(x) for x in b.find('_struct_asym.',['id','entity_id']))
        assert len(pol)==2 and sum(len(c['sequence']) for c in st['chains'])==POSITION_COUNT
        pols={c['label_chain'] for c in st['chains']}
        for row in b.find('_struct_conn.',['conn_type_id','ptnr1_label_asym_id','ptnr2_label_asym_id']):
            if row[0] in ('covale','disulf'):assert not (set(list(row)[1:])&pols)
        sf=data_dir/(pdb+'-sf.cif')
        assert sha256(sf)==load(sf.with_suffix('.cif.source.json'))['sha256']
        cell=gemmi.read_structure(str(f)).cell
        crystal[pdb]=dict(source=atoms[pdb]['path'],sha256=sha256(f),space_group=field('_symmetry.space_group_name_H-M'),
            beamline=field('_diffrn_source.pdbx_synchrotron_beamline'),day=field('_diffrn_detector.pdbx_collection_date'),
            wavelength=float(field('_diffrn_radiation_wavelength.wavelength')),resolution=float(field('_reflns.d_resolution_high')),
            reported_observations=int(field('_reflns.number_obs')),factor_sha256=sha256(sf),
            full_protein_chemistry=[list(pol[ids[c['label_chain']]]) for c in st['chains']],
            no_covalent_link_to_protein=True,primary_doi=field('_citation.pdbx_database_id_DOI'))
        if pdb not in PAIR:continue
        sb=next(iter(gemmi.cif.read(str(sf))))
        values={}
        for h,k,l,v,sv in sb.find('_refln.',['index_h','index_k','index_l','F_meas_au','F_meas_sigma_au']):
            if v in ('?','.') or sv in ('?','.'):continue
            a,u=float(v),float(sv)
            if a<=0 or u<=0 or not np.isfinite([a,u]).all():continue
            key=tuple(map(int,[h,k,l]));assert key not in values
            values[key]=(float(cell.calculate_1_d2(key)),a,u)
        sig[pdb]=values
    def distinct(a,b):
        x,y=crystal[a],crystal[b]
        return x['beamline']!=y['beamline'] and x['day']!=y['day'] and x['wavelength']!=y['wavelength']
    passing=[(r['A'],r['B']) for r in records if r['system']==chosen['system'] and distinct(r['A'],r['B'])]
    assert passing==[PAIR]
    a,b=PAIR;x,y=crystal[a],crystal[b]
    assert x['full_protein_chemistry']==y['full_protein_chemistry'] and x['space_group']==y['space_group']
    assert x['primary_doi']==y['primary_doi']=='10.1016/j.jmb.2004.02.011' and x['factor_sha256']!=y['factor_sha256']
    keys=sorted(sig[a].keys()&sig[b].keys(),key=lambda k:(sig[a][k][0],k))
    assert len(keys)>50000
    aa=np.array([sig[a][k] for k in keys]);bb=np.array([sig[b][k] for k in keys]);shells=[]
    for indices in np.array_split(np.arange(len(keys)),10):
        ua,ub=aa[indices],bb[indices];scale=float(np.median(ua[:,1]/ub[:,1]))
        norm=np.abs(ua[:,1]-scale*ub[:,1])/np.hypot(ua[:,2],scale*ub[:,2])
        shells.append(dict(n=len(indices),amplitude_ratio=scale,median_normalized_difference=float(np.median(norm)),
            above_five_sigma=int((norm>5).sum()),absolute_fractional_discrepancy=float(np.abs(ua[:,1]-scale*ub[:,1]).sum()/ua[:,1].sum())))
    assert all(s['above_five_sigma']>0 for s in shells)
    gly=load(reference.OUT/'provenance.json');idh=next(r for r in read_jsonl(ROOT/'review/native_rearranged_evidence_20261121/pair_evidence.jsonl') if r['diffraction']['decision']=='distinct')
    def domains(check,key):return {v for c in check.values() for r in c.values() for v in r[key]}
    for k in ('CATH','Pfam'):
        assert domains(chosen['checks'],k).isdisjoint(domains(gly['domain_coverage'],k)|domains(idh['checks'],k))
    raw=(ROOT/'review/native_flavin_family_20261121/previous.fasta').read_text().rstrip()+'\n'
    idh_q=next(q for q in read_jsonl(ROOT/'review/native_partial_geometry_20261121/observed_contact_questions.jsonl') if q['group']==idh['system'])
    gly_q=next(q for q in read_jsonl(met/'observed_contact_questions.jsonl') if q['group']==gly['system'])
    for q in [idh_q,gly_q]:
        for k,v in q['sequences'].items():raw+='>'+q['group']+'_'+k+'\n'+v+'\n'
    qf=OUT/'queries.fasta';rf=OUT/'references.fasta';tsv=OUT/'alignment.tsv'
    seqs={c['sequence_sha256']:c['sequence'] for c in states[a]['chains']}
    assert len(seqs)==2
    reference.stable_bytes(qf,''.join('>'+k+'\n'+v+'\n' for k,v in sorted(seqs.items())).encode())
    reference.stable_bytes(rf,raw.encode())
    if not tsv.exists():
        cmd=[str(ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'),'easy-search',str(qf),str(rf),str(tsv),str(OUT/'mmseqs_work'),
             '--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
        with (OUT/'mmseqs.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    for ln in tsv.read_text().splitlines():
        q,t,p,n,qc,tc,*_=ln.split('\t');assert not((float(p)>=30 and min(float(qc),float(tc))>=.8) or (float(p)>=40 and int(n)>=80))
    proof=dict(primary=list(PAIR),system=chosen['system'],distinct_beamline_measurements=True,chemical_constructs_and_stoichiometry_equal=True,family_clear=True,
        independently_grown_specimens_verified=False,same_crystal_form=True,shared_HKL_heuristic=chosen['diffraction'],
        structures=crystal,registered_sources=sha256(source),family_reference_sha256=sha256(rf),family_query_sha256=sha256(qf),alignment_sha256=sha256(tsv),
        compared_sequences=raw.count('>'),days_between=abs((date.fromisoformat(x['day'])-date.fromisoformat(y['day'])).days),
        common_positive_measured_amplitudes_with_sigma=len(keys),normalized_shells=shells,query_chemistry=chem,domain_coverage=chosen['checks'],
        interpretation='Native four-chain responses on an additional sequence- and domain-independent protein system with distinct diffraction acquisitions. The two deposited forms are isomorphous. The prior lattice-change independence criterion remains unresolved. Resolution-shell differences describe measurements, not independent biological replicates.')
    freeze(OUT/'provenance.json',proof)
    print('BRANCHED_PROVENANCE',list(PAIR),len(keys),proof['days_between'],sum(s['above_five_sigma'] for s in shells),flush=True)


def derived(fn,env,substitutions):
    text=inspect.getsource(fn)
    for old,new,n in substitutions:
        assert text.count(old)==n,(fn.__name__,old,text.count(old),n);text=text.replace(old,new)
    exec(compile(text,str(EXP/('derived_'+fn.__name__+'.py')),'exec'),env)
    return env[fn.__name__]


def execute():
    verify_data()
    worker=ROOT/'cluster/native_glycine_assembly_worker_20261122.py'
    s=worker.read_text();assert s.count('pb_gly22_')==1
    reference.stable_bytes(WORKER,s.replace('pb_gly22_','pb_bran22_').encode())
    settings=dict(reference.__dict__,__file__=__file__,NAME=NAME,EXP=EXP,OUT=OUT,POSITION_COUNT=POSITION_COUNT,WORKER=WORKER)
    derived(reference.prepare_inputs,settings,[('len(seq)==1824','len(seq)==POSITION_COUNT',1),("[-1]==1824","[-1]==POSITION_COUNT",1)])
    build=derived(reference.main,settings,[("proof['independent_datasets_from_crystal_forms']","proof['distinct_beamline_measurements']",1),
        ('/1WYT_1WYU','/1UMC_1UMD',1),('dict(gained=3,','dict(lost=3,',1),('pb_gly22_','pb_bran22_',1),
        ("ROOT/'cluster/native_glycine_assembly_worker_20261122.py'",'WORKER',1),
        ('by independent primary publication following the unchanged shared-HKL screen','by distinct deposited beamline acquisitions in the same crystal form following the unchanged shared-HKL screen',1)])
    build()


def score(name,size,sha):
    env=dict(scoring.__dict__,EXP=EXP,OUT=OUT)
    call=derived(scoring.verify,env,[('native_glycine_results_','native_branched_results_',1),('pb_gly22_','pb_bran22_',1),
        ('==1824','==1382',1),('VERIFIED_GLYCINE','VERIFIED_BRANCHED_ACID',1)])
    call(name,size,sha)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['build','score']);p.add_argument('args',nargs='*');a=p.parse_args()
    if a.action=='build':execute()
    else:score(a.args[0],int(a.args[1]),a.args[2])
