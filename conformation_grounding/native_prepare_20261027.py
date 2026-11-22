"""Deployable native requests and author-checkpoint manifest, without targets."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED
from Bio.PDB import PDBParser
from Bio.Data.PDBData import protein_letters_3to1
from .io import ROOT,dump,load,read_jsonl,sha256,stamp,write_jsonl
from .prompts import parse_payload
from .extension_runner_20261027 import verify

OUT=ROOT/'deliverables/native_evaluation_20261027'
SOURCE=ROOT/'experiments/native_extension_20261027'


def parsed(path, sequence):
    structure=PDBParser(QUIET=True).get_structure('input',str(path))
    if len(structure)!=1 or len(structure[0])!=1:raise ValueError('Must have one model and chain')
    chain=structure[0]['A']; residues=list(chain)
    if len(residues)!=len(sequence) or len(sequence)>512:raise ValueError('Sequence length mismatch')
    xyz={}
    for pos,r in enumerate(residues,1):
        if r.id!=(' ',pos,' ') or protein_letters_3to1.get(r.resname)!=sequence[pos-1]:raise ValueError('Native mapping mismatch')
        if set(a.id for a in r)!=set(('N','CA','C','O')):raise ValueError('Missing or extra exported atoms')
        for atom in r:
            if atom.is_disordered() or atom.occupancy!=1 or not all(math.isfinite(float(x)) for x in atom.coord):raise ValueError('Ambiguous exported atom')
        xyz[f'chain_1:{pos}:CA']=list(map(float,r['CA'].coord))
    return xyz


def main():
    if OUT.exists():raise ValueError('Immutable packet exists')
    lock=load(SOURCE/'extension.lock.json')
    for name,digest in lock['files'].items():
        if sha256(SOURCE/name)!=digest:raise ValueError('Native plan changed')
    rows=read_jsonl(SOURCE/'requests.jsonl')
    oldlock=load(ROOT/'experiments/prot2chat_native_v1/request_set.lock.json')
    oldpath=ROOT/oldlock['requests_path']
    if sha256(oldpath)!=oldlock['sha256']:raise ValueError('Legacy developer set changed')
    # Two old developer questions fixed by identifier, never by model outcomes.
    old=[r for r in read_jsonl(oldpath) if r['question_id'] in ('pair_0030_q01','pair_0030_q02')]
    old=[{**r,'condition':r['variant'],'pool':'legacy_development'} for r in old]
    rows=old+rows
    parsed_cache={}; compare_count=0; max_difference=0.; full=read_jsonl(ROOT/'experiments/paper_core_v2_20261026/contact_requests.jsonl')
    originals={(r['question_id'],r['state']):r for r in full if r['condition']=='coordinates'}
    for r in rows:
        if not r.get('transport'):continue
        tr=r['transport']; path=ROOT/tr['pdb_path']
        if sha256(path)!=tr['pdb_sha256']:raise ValueError('Native transport hash changed')
        payload=parse_payload(r['prompt'])
        if tr['pdb_sha256'] not in parsed_cache:parsed_cache[tr['pdb_sha256']]=parsed(path,payload['sequence'])
        if r['pool']=='main_heldout':
            state=('B' if r['state']=='A' else 'A') if r['condition']=='native_replaced' else r['state']
            original=parse_payload(originals[(r['question_id'],state)]['prompt'])
            coords=parsed_cache[tr['pdb_sha256']]; a,b=payload['query_atoms']
            distance=lambda c:math.dist(c[a],c[b])
            # PDB columns encode 3 decimals; the released mmCIF sometimes has 5.
            # Per-atom rounding <=sqrt(3)*0.0005 A bounds a distance error by
            # 0.001733 A, plus the independent parser's float32 rounding.
            delta=abs(distance(coords)-distance(original['coordinates']))
            max_difference=max(max_difference,delta)
            if delta>0.002:raise ValueError('Native geometry exceeds PDB rounding bound')
            if (distance(coords)<payload['contact_cutoff_angstrom']) != (distance(original['coordinates'])<payload['contact_cutoff_angstrom']):
                raise ValueError('PDB quantization changes contact truth; cannot admit this request')
            compare_count+=1
    OUT.mkdir(parents=True)
    write_jsonl(OUT/'requests.jsonl',rows)
    shutil.copyfile(ROOT/'deliverables/prot2chat_assets_20261027.manifest.json',OUT/'native_assets_expected.json')
    for rel in {r['transport']['pdb_path'] for r in rows if r.get('transport')}:
        target=OUT/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,target)
    (OUT/'conformation_grounding').mkdir()
    for name in ('__init__.py','native_run_20261027.py','prot2chat_backend_20261027.py','stage_prot2chat_local.py',
                 'extension_runner_20261027.py','device_audit_20261029.py','week3.py','run.py','io.py','baselines.py','prompts.py','tool_backend.py'):
        shutil.copyfile(ROOT/'conformation_grounding'/name,OUT/'conformation_grounding'/name)
    def run(pool,conditions,cohort):return {'pool':pool,'conditions':conditions,'cohort':cohort,
        'request_ids':[r['request_id'] for r in rows if r['pool']==pool and r['condition'] in conditions]}
    spec={'schema':'native_portable_extension_v1','created_at_utc':stamp(),'source_plan_sha256':lock['source_plan_sha256'],
        'native_plan_sha256':sha256(SOURCE/'extension.lock.json'),'evaluator_labels_in_packet':False,
        'max_input_tokens':4096,'max_new_tokens':512,'runs':{
            'prot2chat_legacy_development_smoke':run('legacy_development',['native_structure','sequence_only'],'two_predeclared_questions'),
            'prot2chat_heldout_native':run('main_heldout',['native_structure'],'full_native_eligible'),
            'prot2chat_heldout_sequence':run('main_heldout',['sequence_only'],'full_native_eligible'),
            'prot2chat_heldout_controls':run('main_heldout',['native_replaced','native_se3'],'full_native_eligible')},
        'resource_policy':{'paid_API_cap_USD':0,'total_GPU_cap_hours':13.98,
            'submission_requires_remaining_allocation_audit':True,'heldout_requires_completed_development_preflight':True},
        'files':{p.relative_to(OUT).as_posix():sha256(p) for p in OUT.rglob('*') if p.is_file()}}
    dump(OUT/'packet.lock.json',spec);verify(OUT)
    archive=OUT.with_suffix('.zip')
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(OUT).as_posix())
    report={'archive_sha256':sha256(archive),'bytes':archive.stat().st_size,'packet_lock_sha256':sha256(OUT/'packet.lock.json'),
        'native_geometry_comparisons':compare_count,'independent_parser':'Bio.PDB.PDBParser; CA distances compared to frozen model-visible coordinates',
        'geometry_max_allowed_difference_angstrom':0.002,'geometry_max_observed_difference_angstrom':max_difference,
        'contact_truth_preserved':True,'PDB_coordinate_decimals':3,
        'quantization_rationale':'Two atoms rounded to 3 decimals imply <=sqrt(3)*0.001 A distance change, with float32 parser allowance.',
        'input_structure_files':len(parsed_cache),
        'run_request_counts':{k:len(v['request_ids']) for k,v in spec['runs'].items()},'inference_completed':False}
    dump(archive.with_suffix('.manifest.json'),report);print(json.dumps(report))


if __name__=='__main__':main()
