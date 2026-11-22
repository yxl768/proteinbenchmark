"""Independently measure a literature-assigned lipid lid on matching experimental constructs."""
from hashlib import sha256 as digest
import math

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
import gemmi
import numpy as np

from conformation_grounding.io import ROOT,dump,fetch,load,sha256,write_jsonl
from conformation_grounding.publication_contact import deposited_chemistry
from conformation_grounding import release_task_recompute as geo
from evaluation import crossfamily_pockets_20261110 as source
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation.heldout_gates_20261110 import points

NAME='tocopherol_gate_20261121'
EXP,OUT=(ROOT/p/NAME for p in ('experiments','review'))
PATCHES=[[202,203,206,210],[133,179,182]]
AA={202:'ILE',203:'PHE',206:'VAL',210:'ILE',133:'PHE',179:'ILE',182:'VAL'}
STATES=[('1OIP','A'),('1OIZ','A'),('1OIZ','B')]


def run():
    paper='https://doi.org/10.1016/S0022-2836(03)00724-1'
    freeze(EXP/'protocol.json',dict(implementation_sha256=sha256(EXP/'implementation_registered.py'),states=[list(s) for s in STATES],
        reference=paper,source_structure_urls=['https://www.rcsb.org/structure/1OIP','https://www.rcsb.org/structure/1OIZ'],
        paper_evidence='Meier et al. 2003 pp. 727-729: four hydrophobic residues of the mobile lid, three pocket residues making the chromanol substituent indent. Protein is human alpha-tocopherol transfer protein. The exact two-centroid distance below is a benchmark operationalization by the evaluators.',
        author_position_groups=PATCHES,primary=['1OIP/A','1OIZ/A'],sensitivity=['1OIP/A','1OIZ/B'],
        selection='Named closed vitamin-E-bound structure and open detergent-bound structure. Freeze both sets of residue IDs from the primary publication before computing distances. Take chain A as the primary author-chain match; chain B of the same open entry is a crystal-copy sensitivity check only. Exact full deposited chemistry, no detected covalent adduct changes, one model, no inserted/ambiguous/partially occupied query CA, >=80% common CA and global fit RMSD >=0.25 A. Increased/decreased at |delta|>0.5 A; natural stable at <=0.25 A; intermediate excluded. Do not use the published qualitative states as numeric labels or count either pair as a strict pocket-volume positive.'))
    states={}
    freeze(EXP/'parser_path_amendment.json',dict(implementation_sha256=sha256(__file__),protocol_sha256=sha256(EXP/'protocol.json'),
        purpose='Pass the absolute raw mmCIF path to the existing gate measurement function, whose default root points to the earlier gate export. Preserve the registered atoms, directions, thresholds and raw provenance.'))
    for pdb,chain in STATES:
        path=fetch('https://files.rcsb.org/download/'+pdb+'.cif',source.RAW/(pdb+'.cif'))
        s=source.state(pdb,chain);doc=MMCIF2Dict(str(path));chem=deposited_chemistry(doc,chain,s['label'])
        assert len(s['st'])==1 and not chem['quarantine_reasons'] and not chem['disulfide_topology']
        seq=''.join(gemmi.find_tabulated_residue(v).one_letter_code for v in s['seq'])
        assert len(seq)==len(s['seq']) and set(s['seq'])<=set(geo.SIDE)
        states[pdb,chain]=dict(data=s,seq=seq,metadata=dict(pdb_id=pdb,author_chain=chain,label_chain=s['label'],sha256=sha256(path),
            path=path.relative_to(ROOT).as_posix(),resolution=float(doc['_refine.ls_d_res_high'][0]),chemistry=chem))
    assert all(x['data']['seq']==states[STATES[0]]['data']['seq'] for x in states.values())
    audits=[];qs=[]
    ref=states[STATES[0]]
    for i,key in enumerate(STATES[1:]):
        test=states[key];m=dict(sequence=ref['seq'],raw_states={s:dict(x['metadata'],path=str(ROOT/x['metadata']['path'])) for s,x in zip('AB',[ref,test])})
        defs=['mobile-lid and pocket-indent',*PATCHES];f=dict(anchors={str(k):v for k,v in AA.items()})
        a,b=[points(m,f,defs,s) for s in 'AB'];assert a[0]==b[0]
        shared=sorted(set(ref['data']['inv']['ca'])&set(test['data']['inv']['ca']));coverage=len(shared)/len(ref['seq'])
        x,y=[np.array([s['data']['inv']['ca'][j] for j in shared]) for s in (ref,test)]
        x-=x.mean(axis=0);y-=y.mean(axis=0);u,_,vt=np.linalg.svd(y.T@x)
        if np.linalg.det(u@vt)<0:u[:,-1]*=-1
        rmsd=float(np.sqrt(np.mean(np.sum((y@u@vt-x)**2,axis=1))))
        assert coverage>=.8 and rmsd>=.25
        delta=b[2]-a[2];label='increased' if delta>.5 else 'decreased' if delta<-.5 else 'stable' if abs(delta)<=.25 else 'unresolved'
        # Recompute the coordinate means and both distances from independently parsed, centered, rounded prompt coordinates.
        for value in (a,b):
            centers=[[sum(value[1][str(pos)][k] for pos in g)/len(g) for k in range(3)] for g in value[0]]
            assert abs(math.dist(*centers)-value[2])<.0002
        result=dict(reference=ref['metadata'],comparison=test['metadata'],full_deposited_residues=len(ref['seq']),
            sequence_sha256=digest(ref['seq'].encode()).hexdigest(),common_CA=len(shared),common_CA_coverage=coverage,global_CA_fit_RMSD_A=rmsd,
            author_position_groups=PATCHES,label_position_groups=a[0],distance_A=a[2],distance_B=b[2],delta_Angstrom=delta,change=label,
            primary=i==0,independent_family_count=int(i==0),comparison_ligand='Triton X-100',reference_ligand='RRR-alpha-tocopherol')
        audits.append(result)
        if i==0 and label!='unresolved':
            qs.append(dict(question_id='GTTP'+digest(b'1OIP-A|1OIZ-A|lipid-lid-v1').hexdigest()[:12],pair_id='TTP_1OIP_1OIZ',
                          task='gate',group='TTP/P49638',sequence=ref['seq'],positions=a[0],atoms={'A':a[1],'B':b[1]},
                          distances={'A':a[2],'B':b[2]},change=label))
    write_jsonl(OUT/'geometry.jsonl',audits);freeze(EXP/'questions_private.json',qs)
    dump(OUT/'summary.json',dict(publication=paper,protocol_sha256=sha256(EXP/'protocol.json'),physical_pairs=1,
        primary_questions=len(qs),crystal_copy_sensitivity=1,primary=audits[0],sensitivity=audits[1],
        sensitivity_direction_agrees=audits[0]['change']==audits[1]['change'],new_strict_pocket_families=0,
        applicability='Literature-assigned natural functional lid; intrachain coordinate benchmark. Each crystal has a different ligand and the open state has additional lattice/dimer interactions.'))
    print('FUNCTIONAL_LID',[(r['comparison']['author_chain'],r['distance_A'],r['distance_B'],r['delta_Angstrom'],r['change']) for r in audits],flush=True)


if __name__=='__main__':run()
