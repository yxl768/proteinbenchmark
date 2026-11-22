"""Additional fixed whole-artifact verification, without changing frozen labels."""
from __future__ import annotations
import argparse
import math
from pathlib import Path
from .io import ROOT,load,dump,read_jsonl,write_jsonl,sha256,stamp
from .task_expansion_interface import classify

BASE=ROOT/'review/release_completion_20261025/task_expansion'


def transform(x):
    # Exact proper 90-degree rotation around z, followed by one common translation.
    return [-x[1]+101.25,x[0]-73.5,x[2]+34.125]


def interface_distance(witnesses,transformed=False):
    coords=[w['independent_assembly_xyz'] for w in witnesses]
    if transformed:coords=[transform(x) for x in coords]
    return min(math.dist(coords[0],coords[1]),math.dist(coords[2],coords[3]))


def run(out=BASE/'verification'):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'results.lock.json').exists():raise ValueError('completed_output_immutable')
    locks=[];checks=[];inputs={}
    for name in ('interface','gates_v2','additional_markers'):
        folder=BASE/name;lock=load(folder/'results.lock.json')
        for rel,h in lock['files'].items():
            if sha256(folder/rel)!=h:raise ValueError('frozen_artifact_changed:'+name+'/'+rel)
        inputs[(folder/'results.lock.json').relative_to(ROOT).as_posix()]=sha256(folder/'results.lock.json')
        protected=load(folder/'inputs.sha256.json')
        for rel,h in protected.items():
            if sha256(ROOT/rel)!=h:raise ValueError('frozen_dependency_changed:'+rel)
            inputs[rel]=h
        locks.append({'artifact':name,'frozen_outputs_verified':len(lock['files']),'dependencies_verified':len(protected)})
    for row in read_jsonl(BASE/'interface/labels_evaluator_only.jsonl'):
        witness=row['atom_witnesses']
        baseline=[interface_distance(witness[s]) for s in ('A','B')]
        transformed=[interface_distance(witness[s],True) for s in ('A','B')]
        error=max(abs(x-y) for x,y in zip(baseline,transformed))
        label=classify(*transformed)
        controls={
            'proper_global_SE3':error<1e-9 and label==row['label'],
            'witnesses_reproduce_label':classify(*baseline)==row['label'],
            'independent_distance_matches_export':max(abs(x-y) for x,y in zip(baseline,row['distances_angstrom']))<1e-4}
        if not all(controls.values()):raise ValueError('interface_export_control_failed:'+row['question_id'])
        checks.append({'question_id':row['question_id'],'checks':controls,'max_rigid_transform_error_angstrom':error})
    markers=read_jsonl(BASE/'additional_markers/labels_evaluator_only.jsonl')
    crosscheck={'created_at_utc':stamp(),'marker_questions':len(markers),
        'MBP_state_naming_conflict':{'source_doi':'10.7554/eLife.37248',
            'source_claim':'Figure1 and Video1 call1N3X bound and1N3W apo; source qualitative statement is top decreases and bottom increases with binding.',
            'measured_orientation':'The frozen dataset order is1N3X to1N3W. Raw coordinate top decreases and bottom increases in that order.',
            'disposition':'Retain only coordinate-truth literature-marker tier. Do not use source apo/holo names to provide biological change truth or claim a matched experimental FRET construct.'},
        'MglB_external_numeric_reference':{'source_doi':'10.3390/molecules23123105',
            'source_table1_CA_distances_angstrom':[50,45],
            'raw_coordinate_CA_distances_angstrom':next(r['distances_angstrom'] for r in markers if r['protein']=='MglB_GBP'),
            'disposition':'Direction agrees; absolute raw distances differ from coarse source values by more than nearest-integer rounding. No claim of exact literature numeric replication. Raw double-parser truth retained, no values overwritten.'},
        'claim_limits':'Gate-site proxies, domain closures and FRET-site CA markers are separate. Named proteins do not establish independent remote-homology families or cross-family model performance.'}
    dump(out/'source_crosscheck.json',crosscheck)
    write_jsonl(out/'interface_extra_controls.jsonl',checks)
    dump(out/'inputs.sha256.json',inputs)
    summary={'created_at_utc':stamp(),'artifact_integrity_checks':locks,'interface_selected_questions_checked':len(checks),
        'interface_extra_checks':len(checks)*3,'all_extra_checks_pass':all(all(r['checks'].values()) for r in checks),
        'max_rigid_transform_error_angstrom':max([r['max_rigid_transform_error_angstrom'] for r in checks]+[0]),
        'source_crosscheck_findings':2,'source_conflicts_not_silently_resolved':True,'model_calls':0,'human_approvals':0}
    dump(out/'summary.json',summary)
    dump(out/'results.lock.json',{'created_at_utc':stamp(),'script_path':Path(__file__).relative_to(ROOT).as_posix(),
        'script_sha256':sha256(Path(__file__)),'files':{p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='results.lock.json'}})
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=BASE/'verification');run(parser.parse_args().out)
