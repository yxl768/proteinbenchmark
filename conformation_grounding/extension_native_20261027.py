"""Strict, outcome-blind native eligibility for the frozen paper-core cohort."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.Data.PDBData import protein_letters_3to1
from .geometry import column
from .io import ROOT, dump, read_jsonl, sha256, stamp, write_jsonl
from .paper_protocol import verify_plan
from .prompts import parse_payload

PLAN = ROOT / 'experiments/paper_core_v2_20261026'
RELEASE = ROOT / 'review/release_completion_20261025/public_exports/filtered_final/payload'
OUT = ROOT / 'experiments/native_extension_20261027'
ATOMS = ('N', 'CA', 'C', 'O')


def backbone(path, chain, sequence):
    doc = MMCIF2Dict(str(path)); size = len(column(doc, '_atom_site.id'))
    names = ('label_asym_id', 'label_seq_id', 'label_atom_id', 'label_comp_id',
             'label_alt_id', 'pdbx_PDB_model_num', 'occupancy', 'Cartn_x', 'Cartn_y', 'Cartn_z')
    atoms, issues = {}, Counter()
    if len(sequence) > 512: issues['sequence_longer_than_512'] += 1
    for c, pos, atom, residue, alt, model, occ, x, y, z in zip(*(column(doc, '_atom_site.'+k, size) for k in names)):
        if c != chain or model != '1' or atom not in ATOMS or not pos.isdigit(): continue
        key = (int(pos), atom)
        if key in atoms: issues['duplicate_backbone_atom'] += 1
        if alt not in ('.', '?'): issues['alternate_conformer'] += 1
        if float(occ) != 1: issues['partial_occupancy'] += 1
        xyz = tuple(map(float, (x, y, z)))
        if not all(math.isfinite(v) for v in xyz): issues['nonfinite_coordinate'] += 1
        if not 1 <= key[0] <= len(sequence): issues['unexpected_sequence_position'] += 1
        elif protein_letters_3to1.get(residue) != sequence[key[0]-1]: issues['residue_sequence_mismatch'] += 1
        atoms[key] = (residue, xyz)
    expected = {(i, a) for i in range(1, len(sequence)+1) for a in ATOMS}
    missing = sorted(expected - atoms.keys())
    if missing: issues['missing_backbone_atom'] += len(missing)
    return atoms, {'eligible': not issues, 'reasons': dict(issues), 'missing_atom_count': len(missing),
                   'missing_atoms': missing, 'observed_backbone_atoms': len(atoms)}


def pdb_text(atoms, se3=False):
    lines = []
    for serial, ((pos, atom), (residue, xyz)) in enumerate(sorted(atoms.items()), 1):
        x, y, z = xyz
        if se3: x, y, z = z+31, -x-17, -y+8
        lines.append(f'ATOM  {serial:5d} {atom:>4s} {residue:3s} A{pos:4d}    '
                     f'{x:8.3f}{y:8.3f}{z:8.3f}{1:6.2f}{0:6.2f}          {atom[0]:>2s}\n')
    return ''.join(lines) + 'TER\nEND\n'


def main():
    verify_plan(PLAN)
    if OUT.exists(): raise ValueError('Immutable output exists')
    admissions = read_jsonl(PLAN/'admission_index.jsonl')
    pair_pool = {r['pair_id']: r['pool'] for r in admissions if r['task'] == 'contact' and r['pool'] in ('main_development', 'main_heldout')}
    manifest = {r['pair_id']: r for r in read_jsonl(RELEASE/'contact/manifest.jsonl')}
    OUT.mkdir(parents=True)
    audits, exports = [], {}
    for pair_id, pool in sorted(pair_pool.items()):
        m = manifest[pair_id]; seq = m['sequence']; state_atoms = {}; states = {}
        for state in ('A', 'B'):
            raw = m['raw_states'][state]; path = RELEASE/raw['path']
            if sha256(path) != raw['sha256']: raise ValueError('Raw structure checksum mismatch')
            state_atoms[state], states[state] = backbone(path, raw['label_chain'], seq)
            states[state]['source_sha256'] = raw['sha256']
        eligible = all(s['eligible'] for s in states.values())
        audits.append({'pair_id': pair_id, 'pool': pool, 'sequence_length': len(seq), 'eligible': eligible, 'states': states})
        if not eligible: continue
        for state in ('A', 'B'):
            for variant in ('native_structure', 'native_se3'):
                text = pdb_text(state_atoms[state], variant == 'native_se3')
                # Opaque content-addressed filenames contain no state, PDB identifier or target.
                digest = hashlib.sha256(text.encode('ascii')).hexdigest()
                path = ROOT/'model_inputs/prot2chat'/('extension_'+digest+'.pdb')
                if path.exists() and path.read_text() != text: raise ValueError('Native export collision')
                path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text, encoding='ascii', newline='\n')
                exports[(pair_id, state, variant)] = {'pdb_path': path.relative_to(ROOT).as_posix(),
                    'pdb_sha256': sha256(path), 'sequence_length': len(seq), 'native_chain': 'A', 'query_chain_alias': 'chain_1'}
    write_jsonl(OUT/'eligibility_audit.jsonl', audits)
    source = [r for r in read_jsonl(PLAN/'contact_requests.jsonl') if r['condition'] in ('coordinates', 'sequence_only')]
    rows = []
    for row in source:
        if (row['pair_id'], row['state'], 'native_structure') not in exports: continue
        variants = ('native_structure', 'native_se3', 'native_replaced') if row['condition'] == 'coordinates' else ('sequence_only',)
        for variant in variants:
            payload = parse_payload(row['prompt']); payload.pop('coordinates', None)
            intro = row['prompt'].split('\nInput:\n')[0]
            if variant != 'sequence_only':
                intro += (' The full protein backbone is supplied through the learned structure encoder. '
                          'PDB chain A maps to chain_1; residue numbers equal full sequence positions. '
                          'Use that structure; absence of printed coordinates alone is not missing evidence.')
            prompt = intro+'\nInput:\n'+json.dumps(payload, separators=(',', ':'))
            state = ('B' if row['state'] == 'A' else 'A') if variant == 'native_replaced' else row['state']
            export_variant = 'native_se3' if variant == 'native_se3' else 'native_structure'
            rid = hashlib.sha256(('native_extension_20261027/'+row['request_id']+'/'+variant).encode()).hexdigest()[:32]
            rows.append({**row, 'request_id': rid, 'origin_request_id': row['request_id'], 'condition': variant,
                         'prompt': prompt, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                         'transport': None if variant == 'sequence_only' else exports[(row['pair_id'], state, export_variant)]})
    write_jsonl(OUT/'requests.jsonl', rows)
    report = {'created_at_utc': stamp(), 'selection': 'all admitted pairs; eligibility fixed without model outcomes',
              'audited_pairs_by_pool': dict(Counter(a['pool'] for a in audits)),
              'eligible_pairs_by_pool': dict(Counter(a['pool'] for a in audits if a['eligible'])),
              'questions_by_pool': dict(Counter(r['pool'] for r in rows if r['condition'] == 'native_structure' and r['state'] == 'A')),
              'reason_pair_counts': dict(Counter(reason for a in audits for reason in set(k for s in a['states'].values() for k in s['reasons']))),
              'requests': len(rows), 'model_inference_completed': False,
              'limitations': ['Native input includes full backbone, unlike local CA text; do not interpret unmatched scores as representation-only effects.',
                             'Subset eligibility can change task/family distribution; report both coverage and common-subset results.',
                             'Pocket remains not evaluated, accuracy null.']}
    dump(OUT/'summary.json', report)
    dump(OUT/'extension.lock.json', {'schema': 'native_extension_v1', 'source_plan_sha256': sha256(PLAN/'experiment.lock.json'),
         'files': {p.name: sha256(p) for p in OUT.iterdir() if p.is_file()},
         'native_exports': {r['pdb_path']: r['pdb_sha256'] for r in exports.values()},
         'preparation_code_sha256': sha256(Path(__file__)), 'human_signatures': 0})
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__': main()
