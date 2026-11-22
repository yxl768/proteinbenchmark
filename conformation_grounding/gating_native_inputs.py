"""Audit strict full-backbone native Prot2Chat eligibility on gate development only."""
import hashlib
import json
from collections import Counter
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from .geometry import column
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl
from .gating import DIRECTORY, SINGLE, payload_of, verified_lock
from .probe_controls import validate_split

OUT = ROOT/'experiments/gating_native_dev_v1'

def main():
    if OUT.exists():
        raise SystemExit('Native development input is immutable; choose a new version')
    verified_lock(DIRECTORY, 'dataset.lock.json')
    split = {(r['dataset_root'], r['pair_id']): r for r in validate_split()}
    definitions = load(ROOT/'configs/gating_sites_v1.json')['pairs']
    exports, audits = {}, []
    for item in definitions:
        dataset, pair_id = item['dataset_root'], item['pair_id']
        assert split[(dataset, pair_id)]['split'] == 'development'
        entry = next(r for r in read_jsonl(ROOT/dataset/'data_manifest/pilot_manifest.jsonl') if r['pair_id'] == pair_id)
        pair_key = dataset+':'+pair_id
        audit = {'pair_id': pair_key, 'sequence_length': entry['sequence_length'], 'states': {}, 'eligible': True}
        state_lines = {}
        for state in ('A','B'):
            path = ROOT/dataset/entry['raw_'+state]
            assert sha256(path) == entry['raw_sha256_'+state]
            doc = MMCIF2Dict(str(path)); size = len(column(doc, '_atom_site.id'))
            names = ('label_asym_id','label_seq_id','label_atom_id','label_comp_id','label_alt_id','pdbx_PDB_model_num','occupancy','Cartn_x','Cartn_y','Cartn_z','B_iso_or_equiv','type_symbol')
            rows = zip(*(column(doc, '_atom_site.'+k, size) for k in names))
            atoms = {}; rejected = []
            for chain, pos, atom, residue, alt, model, occ, x, y, z, bfactor, element in rows:
                if chain != entry['metadata_'+state]['label_chain'] or model != '1' or atom not in ('N','CA','C','O') or not pos.isdigit():
                    continue
                key = (int(pos), atom)
                if alt not in ('.','?') or float(occ) != 1 or key in atoms:
                    rejected.append([*key, alt, occ]); continue
                atoms[key] = (residue, float(x), float(y), float(z), float(occ), float(bfactor), element)
            expected = {(i, atom) for i in range(1, entry['sequence_length']+1) for atom in ('N','CA','C','O')}
            missing = sorted(expected-set(atoms))
            valid = not missing and not rejected and not set(atoms)-expected and entry['sequence_length'] <= 512
            audit['states'][state] = {'eligible': valid, 'missing_backbone_atoms': missing,
                                      'ambiguous_or_partial_atoms': rejected, 'raw_sha256': sha256(path)}
            audit['eligible'] &= valid
            lines = []
            if valid:
                for serial, ((pos, atom), values) in enumerate(sorted(atoms.items()), 1):
                    residue, x, y, z, occ, bfactor, element = values
                    lines.append(f'ATOM  {serial:5d} {atom:>4s} {residue:3s} A{pos:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bfactor:6.2f}          {element:>2s}\n')
                state_lines[state] = ''.join(lines)+'TER\nEND\n'
        if audit['eligible']:
            for state, content in state_lines.items():
                path = ROOT/'model_inputs/prot2chat'/('gate_'+hashlib.sha256(pair_key.encode()).hexdigest()[:12]+'_'+state+'.pdb')
                if path.exists():
                    assert path.read_text() == content
                else:
                    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(content, encoding='ascii')
                exports[(pair_key, state)] = {'pdb_path': path.relative_to(ROOT).as_posix(), 'pdb_sha256': sha256(path),
                                             'sequence_length': entry['sequence_length'], 'native_chain': 'A', 'query_chain_alias': 'chain_1'}
        audits.append(audit)
    targets_old = {r['request_id']: r for r in read_jsonl(DIRECTORY/'targets_private.jsonl')}
    requests, targets = [], []
    for row in read_jsonl(DIRECTORY/'requests.jsonl'):
        if (row['pair_id'], row['state']) not in exports or row['variant'] not in ('coordinates','sequence_only'):
            continue
        native = row['variant'] == 'coordinates'
        payload = payload_of(row['prompt']); payload.pop('coordinates', None)
        instruction = SINGLE
        if native:
            instruction = instruction.replace('Use only supplied coordinates or distance facts. If any required atom or fact is missing, abstain.',
                                              'Use the protein structure supplied through the native learned structure encoder. PDB chain A maps to chain_1 and PDB residue numbers equal full sequence positions. Do not abstain merely because coordinates are not printed as text.')
        prompt = instruction+json.dumps(payload, separators=(',',':'))
        rid = hashlib.sha256(('gating_native_dev_v1/'+row['request_id']).encode()).hexdigest()[:24]
        variant = 'native_structure' if native else 'sequence_only'
        requests.append({**row, 'request_id': rid, 'variant': variant, 'prompt': prompt,
                         'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                         'transport': exports[(row['pair_id'],row['state'])] if native else None})
        targets.append({**targets_old[row['request_id']], 'request_id': rid, 'variant': variant})
    OUT.mkdir(parents=True)
    write_jsonl(OUT/'eligibility_audit.jsonl', audits)
    write_jsonl(OUT/'requests.jsonl', requests); write_jsonl(OUT/'targets_private.jsonl', targets)
    summary = {'created_at_utc': stamp(), 'development_pairs_audited': len(audits),
               'eligible_pairs': [a['pair_id'] for a in audits if a['eligible']], 'requests': len(requests),
               'native_questions_by_tier': dict(Counter(r['tier'] for r in requests if r['variant'] == 'native_structure' and r['state'] == 'A')),
               'limitation': 'Full native N/CA/C/O <=512 without missing or ambiguous atoms; not visibility-matched to query-local CA text. No completed native inference implied.',
               'test_candidate_used': 0}
    dump(OUT/'summary.json', summary)
    dump(OUT/'request_set.lock.json', {'scope': 'development_only', 'evaluation_authorized': True,
         'requests_path': (OUT/'requests.jsonl').relative_to(ROOT).as_posix(), 'sha256': sha256(OUT/'requests.jsonl'),
         'targets_path': (OUT/'targets_private.jsonl').relative_to(ROOT).as_posix(), 'targets_sha256': sha256(OUT/'targets_private.jsonl'),
         'source_gate_lock_sha256': sha256(DIRECTORY/'dataset.lock.json')})
    dump(OUT/'dataset.lock.json', {'files': {p.name: sha256(p) for p in OUT.iterdir() if p.is_file()}})
    print(summary)

if __name__ == '__main__':
    main()
