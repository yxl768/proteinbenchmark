"""Independent input geometry plus prespecified descriptive output diagnostics."""
import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256
from evaluation.pocket_family_blind_20261115 import freeze

OUT=ROOT/'review/guide_completion_20261116'
PACKETS=['native_completion_20261116','aperture_distance_20261116']


def inputs():
    freeze(OUT/'analysis_protocol.json',dict(date='2026-11-16',scope='Descriptive supplement; scientific thresholds and main scoring unchanged.',
        numeric='MAE only over finite supplied fields; publish valid-numeric count and fixed total beside every conditional error. CA tolerance sensitivity0.25/0.5/1.0A with invalid fields retained as failures.',
        strata='Natural changed/stable aperture questions separately; artificial identical_A excluded from natural stability counts.',
        controls='A/B-normalized labels and distances(tolerance0.5A); only jointly schema-valid answers eligible. Report jointly correct separately. No success from identical malformed raw texts.',
        baseline='Unfitted constant stable predictor for natural paired/swapped aperture changes; fixed prior, no class fitted on new test outputs.',
        confidence='No invented model confidence or Brier/ECE from absent confidence fields. No family interval from fewer than eight independent groups.',
        script_sha256=sha256(__file__)))
    exp=ROOT/'experiments'/PACKETS[0];targets={r['request_id']:r for r in read_jsonl(exp/'targets_private.jsonl')}
    records=[];parser=PDBParser(QUIET=True)
    for r in read_jsonl(exp/'requests.jsonl'):
        t=targets[r['request_id']];data=json.loads(r['prompt'].split('Data: ',1)[1]);errors=[]
        for block,f in zip(data['structure_blocks_in_order'],r['pdb_files']):
            assert sha256(exp/f['path'])==f['sha256']
            structure=parser.get_structure('input',str(exp/f['path']))[0];xyz={};row0=1
            for alias,m in block['chain_map'].items():
                residues=list(structure[m['pdb_chain']]);assert len(residues)==m['residues']
                assert m['embedding_rows_1_based']==[row0,row0+len(residues)-1];row0+=len(residues)
                for residue in residues:
                    assert all(a in residue for a in ['N','CA','C','O'])
                    xyz[alias+':'+str(residue.id[1])+':CA']=residue['CA'].coord.astype(float)
            side=t['side'] or block['state'];groups=data['query_groups'][block['state']]
            pairs=[(a,b) for a,b in product(*groups) if r['task']!='homointerface' or a.split(':')[0]!=b.split(':')[0]]
            dist=min(float(np.linalg.norm(xyz[a]-xyz[b])) for a,b in pairs)
            error=abs(dist-t['states'][side]['distance']);assert error<.002
            assert t['states'][side]['answer']==('contact' if dist<8 else 'no_contact')
            errors.append(error)
        records.append(dict(request_id=r['request_id'],condition=r['condition'],native_blocks=len(errors),max_error_A=max(errors,default=0)))
    gate=[]
    for q in load(ROOT/'experiments/aperture_distance_20261116/questions_private.json'):
        for side,s in q['source_states'].items():
            path=ROOT/s['path'];assert sha256(path)==s['sha256'];doc=MMCIF2Dict(str(path));xyz={}
            names=['label_asym_id','label_seq_id','label_atom_id','label_alt_id','occupancy','pdbx_PDB_model_num','Cartn_x','Cartn_y','Cartn_z']
            wanted={p for group in q['positions'] for p in group}
            for label,pos,atom,alt,occ,model,x,y,z in zip(*(doc['_atom_site.'+n] for n in names)):
                if label!=s['label_chain'] or not pos.isdigit() or int(pos) not in wanted or atom!='CA' or model!='1':continue
                assert int(pos) not in xyz and alt in ('.','?') and abs(float(occ)-1)<1e-6
                xyz[int(pos)]=np.array([float(x),float(y),float(z)])
            assert xyz.keys()==wanted
            centers=[np.stack([xyz[p] for p in pp]).mean(0) for pp in q['positions']]
            distance=float(np.sqrt(np.sum(np.square(centers[0]-centers[1]))));error=abs(distance-q['distances'][side]);assert error<1e-8
            gate.append(dict(question_id=q['question_id'],state=side,raw_CIF_geometry_error_A=error))
    report=dict(passed=True,native_requests=len(records),native_structure_blocks=sum(r['native_blocks'] for r in records),
        max_native_error_A=max(r['max_error_A'] for r in records),aperture_questions=len(gate)//2,
        max_aperture_raw_error_A=max(r['raw_CIF_geometry_error_A'] for r in gate),native_parser='Biopython PDBParser; packet builder used Gemmi',
        aperture_parser='Independent direct atom-site table and NumPy centroid arithmetic',native_checks=records,aperture_checks=gate)
    dump(OUT/'independent_input_audit.json',report)
    print({k:v for k,v in report.items() if not k.endswith('_checks')})


def outputs():
    reports={}
    for packet in PACKETS:
        exp=ROOT/'experiments'/packet;scored=ROOT/'review'/packet/'scored'
        rows=read_jsonl(scored/'per_request.jsonl');targets={t['request_id']:t for t in read_jsonl(exp/'targets_private.jsonl')}
        byq=defaultdict(dict);numeric=[];controls=[]
        for r in rows:byq[r['question_id']][r['condition']]=r
        for condition in sorted({r['condition'] for r in rows}):
            selected=[r for r in rows if r['condition']==condition];errors=[];total=0
            for r in selected:
                t=targets[r['request_id']]
                for side in ([t['side']] if t['side'] else ['A','B']):
                    if condition=='sequence' or condition=='missing' and side=='B':continue
                    total+=1;k='distance' if t['side'] else 'distance_'+side;v=r['parsed'].get(k)
                    if type(v) in (int,float) and math.isfinite(v):errors.append(abs(v-t['states'][side]['distance']))
            numeric.append(dict(condition=condition,required_numeric_fields=total,valid_finite_fields=len(errors),conditional_MAE_A=float(np.mean(errors)) if errors else None,
                tolerance_fixed_denominator={str(t):dict(correct=sum(e<=t+1e-10 for e in errors),denominator=total) for t in [.25,.5,1.0]}))
        for qid,rr in byq.items():
            a=rr['paired']
            for c in ['swapped','se3']:
                if c not in rr:continue
                b=rr[c];valid=a['schema_valid'] and b['schema_valid'];matched=False
                if valid:
                    pa,pb=a['parsed'],b['parsed'];expected=dict(pa)
                    if c=='swapped':
                        for stem in ['distance','witness','answer']:
                            if stem+'_A' in pa:expected[stem+'_A'],expected[stem+'_B']=pa[stem+'_B'],pa[stem+'_A']
                        expected['change']={'increased':'decreased','decreased':'increased','gained':'lost','lost':'gained'}.get(pa['change'],pa['change'])
                    matched=all((abs(pb[k]-v)<=.5 if k.startswith('distance') and type(v) in (int,float) else pb[k]==v) for k,v in expected.items())
                controls.append(dict(question_id=qid,group=a['group'],condition=c,jointly_schema_valid=valid,valid_consistent=bool(valid and matched),jointly_correct=a['complete_answer_correct'] and b['complete_answer_correct']))
        report=dict(numeric=numeric,controls=controls,control_summary=[])
        for c in sorted({r['condition'] for r in controls}):
            rr=[r for r in controls if r['condition']==c];v=sum(r['jointly_schema_valid'] for r in rr);n=sum(r['valid_consistent'] for r in rr)
            report['control_summary'].append(dict(condition=c,n=len(rr),jointly_valid=v,consistent=n,conditional_consistency=n/v if v else None,jointly_correct=sum(r['jointly_correct'] for r in rr)))
        if packet==PACKETS[1]:
            qs=load(exp/'questions_private.json');groups=defaultdict(list)
            for q in qs:groups[q['group']].append(q['change']=='stable')
            report['constant_stable_baseline']=dict(micro_correct=sum(q['change']=='stable' for q in qs),n=len(qs),group_macro=float(np.mean([np.mean(v) for v in groups.values()])),fitted_on_test=False)
            report['natural_strata']={}
            for stratum in ['stable','changed']:
                ids={q['question_id'] for q in qs if q['selection_stratum']==stratum}
                report['natural_strata'][stratum]={c:dict(n=len(ids),change_correct=sum(r['change_correct'] is True for r in rows if r['condition']==c and r['question_id'] in ids),complete_correct=sum(r['complete_answer_correct'] for r in rows if r['condition']==c and r['question_id'] in ids)) for c in ['paired','facts','swapped','se3']}
        dump(scored/'descriptive_audit.json',report);reports[packet]=report
    dump(OUT/'output_audit.json',reports);print('OUTPUT_DIAGNOSTICS_COMPLETE')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['inputs','outputs']);a=p.parse_args();inputs() if a.mode=='inputs' else outputs()
