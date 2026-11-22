"""Measure Prot2Chat encoder feature changes on all native-eligible heldout structures."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import random
from statistics import median
import time

import numpy as np

from baselines.prot2chat_encoder_audit import ASSETS, cpu_preprocessor
from conformation_grounding.extension_native_20261027 import backbone, pdb_text, RELEASE
from conformation_grounding.extension_runner_20261027 import verify
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl, stamp
from evaluation.offline_representation import freeze_files, require, verify_files


PACKET = ROOT/'deliverables/native_evaluation_20261027'
DEFAULT = ROOT/'experiments/local_followup_20261107/prot2chat_features'


def run(output):
    import torch
    spec, requests = verify(PACKET)
    assets = load(PACKET/'native_assets_expected.json')['files']
    used = {k:v['sha256'] for k,v in assets.items() if ('/ProteinMPNN/' in k and k.endswith(('.pt','.py'))) or k.endswith('prot2chat/preprocess.py')}
    require(used and all(sha256(ASSETS/k) == v for k,v in used.items()), 'Changed encoder code or weights')
    groups = defaultdict(dict)
    manifest={p['pair_id']:p for p in read_jsonl(RELEASE/'contact/manifest.jsonl')}
    qids = set()
    for r in requests.values():
        if r['pool']=='main_heldout' and r['condition'] in ('native_structure','native_se3'):
            qids.add(r['question_id'])
            g = groups[r['pair_id']]
            key = (r['condition'],r['state'])
            require(g.setdefault(key,r['transport']) == r['transport'], 'Inconsistent structure routing')
    protocol = dict(packet_sha256=sha256(PACKET/'packet.lock.json'), source_plan=spec['source_plan_sha256'], assets=used,
        torch=str(torch.__version__), device='CPU', dtype='float32', feature_seed=20261008, code_sha256=sha256(__file__),
        cpu_binding_sha256=sha256(ROOT/'baselines/prot2chat_encoder_audit.py'),
        source_exporter_sha256=sha256(ROOT/'conformation_grounding/extension_native_20261027.py'),
        PDB_validation='Re-export original and SE(3) independently from unrounded mmCIF using the frozen exporter; require exact SHA-256 matches for both. Count any discrepancies when a rigid motion is applied after PDB decimal formatting.',
        comparisons='All original A/B states, their actual frozen SE(3) PDBs, opposite original conformation, and uncached same-input repeats. Relative Frobenius norm ||alternative-original||/||original|| over all sequence-aligned residues and 1152 channels. No pooling over questions, fitting, or language generation.')
    if (output/'protocol.json').exists():
        require(load(output/'protocol.json')['spec']==protocol,'Changed feature protocol')
    else:
        dump(output/'protocol.json',dict(spec=protocol,frozen_at_utc=stamp()))
    if (output/'results.lock.json').exists():
        verify_files(output)
        return
    torch.set_num_threads(4)
    encode, models = cpu_preprocessor(ASSETS,torch)
    counted = Counter()
    def hook(number):
        def count(_module,_args):
            counted[number] += 1
        return count
    hooks = [model.register_forward_pre_hook(hook(i)) for i,model in enumerate(models)]
    start = time.perf_counter()
    measurements, sources = [], []
    def feature(ref):
        path = PACKET/ref['pdb_path']
        require(sha256(path)==ref['pdb_sha256'], 'Frozen PDB changed')
        random.seed(20261008)
        np.random.seed(20261008)
        torch.manual_seed(20261008)
        with torch.inference_mode():
            x=encode(str(path)).detach().cpu().numpy()
        require(x.shape==(ref['sequence_length'],1152) and x.dtype==np.float32 and np.isfinite(x).all(), 'Invalid encoder features')
        return x
    for n,(pid,states) in enumerate(sorted(groups.items()),1):
        baseline = {s:feature(states['native_structure',s]) for s in ('A','B')}
        for s,original in baseline.items():
            move = feature(states['native_se3',s])
            again = feature(states['native_structure',s])
            opposite = baseline['B' if s=='A' else 'A']
            refs = [states['native_structure',s],states['native_se3',s]]
            raw=manifest[pid]['raw_states'][s]
            source=RELEASE/raw['path']
            require(sha256(source)==raw['sha256'],'Changed source mmCIF')
            original_atoms, audit=backbone(source,raw['label_chain'],manifest[pid]['sequence'])
            require(audit['eligible'],'Native admission differs')
            for moved, ref in zip((False,True),refs):
                exact=hashlib.sha256(pdb_text(original_atoms,se3=moved).encode('ascii')).hexdigest()
                require(exact==ref['pdb_sha256'],'PDB differs from exact mmCIF export')
            # Verify the actual positions and atom identities in each content-addressed PDB.
            atoms = [[(l[12:26], [float(l[a:b]) for a,b in ((30,38),(38,46),(46,54))]) for l in (PACKET/ref['pdb_path']).read_text().splitlines() if l.startswith('ATOM')] for ref in refs]
            require([a[0] for a in atoms[0]]==[a[0] for a in atoms[1]],'Moved structure identity mismatch')
            xyz, moved_xyz = (np.array([a[1] for a in atomlist]) for atomlist in atoms)
            expected = np.column_stack((xyz[:,2]+31.,-xyz[:,0]-17.,-xyz[:,1]+8.))
            rounding=np.abs(expected-moved_xyz)
            x0 = original.astype(float)
            norm2=float(np.square(x0).sum())
            require(norm2>0,'Zero reference tensor')
            for mode, alt in [('uncached_repeat',again),('rigid_motion',move),('other_conformation',opposite)]:
                diff = alt.astype(float)-x0
                normdiff = float(np.square(diff).sum())
                measurements.append(dict(pair_id=pid,state=s,comparison=mode,elements=x0.size,reference_squared_norm=norm2,
                    difference_squared_norm=normdiff,relative_frobenius=(normdiff/norm2)**.5,rms=(normdiff/x0.size)**.5,
                    max_abs=float(np.abs(diff).max()),bitwise_equal=original.tobytes()==alt.tobytes()))
            sources.append(dict(pair_id=pid,state=s,residues=len(original),original_pdb=refs[0]['pdb_sha256'],moved_pdb=refs[1]['pdb_sha256'],
                exact_exports_from_source=2,printed_coordinate_components_differing=int((rounding>1e-8).sum()),max_printed_rounding_angstrom=float(rounding.max()),
                original_CPU_tensor=hashlib.sha256(original.tobytes()).hexdigest(),moved_CPU_tensor=hashlib.sha256(move.tobytes()).hexdigest()))
        print(f'Native encoders {n}/{len(groups)} pairs', flush=True)
    for h in hooks:
        h.remove()
    calls=len(groups)*6
    require(len(counted)==9 and all(v==calls for v in counted.values()), 'Missing encoder invocation')
    summary = {}
    for mode in ('uncached_repeat','rigid_motion','other_conformation'):
        items=[m for m in measurements if m['comparison']==mode]
        norms=[m['relative_frobenius'] for m in items]
        summary[mode] = dict(directed_states=len(items),exact_repeats=sum(m['bitwise_equal'] for m in items),
              median_relative_frobenius=median(norms),min_relative_frobenius=min(norms),max_relative_frobenius=max(norms))
    write_jsonl(output/'state_norms.jsonl',measurements)
    write_jsonl(output/'sources.jsonl',sources)
    dump(output/'summary.json',dict(protein_pairs=len(groups),questions_sharing_these_structures=len(qids),distinct_structures=len({r[k] for r in sources for k in ('original_pdb','moved_pdb')}),
         uncached_feature_calls=calls,proteinMPNN_submodel_forwards=sum(counted.values()),by_comparison=summary,
         exact_PDB_exports=sum(r['exact_exports_from_source'] for r in sources),printed_coordinate_components_differing=sum(r['printed_coordinate_components_differing'] for r in sources),
         max_printed_rounding_angstrom=max(r['max_printed_rounding_angstrom'] for r in sources),
         CPU_wall_seconds=time.perf_counter()-start,GPU_hours=0,upload_bytes=0,paid_API_calls=0,language_model_calls=0))
    freeze_files(output,[p.name for p in output.iterdir() if p.is_file()],'results.lock.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    run(parser.parse_args().output)
