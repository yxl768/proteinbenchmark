"""Independent CIF-column/CCD audit of newly measured pocket inputs, no Gemmi parser."""
from collections import defaultdict
import math
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256

BASE = ROOT / 'review/remaining_tasks_20261113'


def atoms(path):
    d = MMCIF2Dict(str(path))
    names = ['label_asym_id', 'auth_asym_id', 'label_seq_id', 'auth_seq_id', 'label_comp_id',
             'label_atom_id', 'type_symbol', 'label_alt_id', 'occupancy', 'Cartn_x', 'Cartn_y', 'Cartn_z']
    rows = []
    for values in zip(*(d['_atom_site.' + n] for n in names)):
        r = dict(zip(names, values))
        if r['type_symbol'] in ('H', 'D'): continue
        r['xyz'] = [float(r['Cartn_' + axis]) for axis in 'xyz']
        rows.append(r)
    return rows


def main():
    specs = {r['apo']: r for r in load(ROOT / 'resources/remaining_tasks_20261110/pocket_source_metadata.json')}
    records = []
    for folder in ('pocket_extension', 'multiligand_pockets'):
        for row in read_jsonl(BASE / folder / 'cases.jsonl'):
            if 'aperture' not in row: continue
            spec = specs[row['id']]; ligand = {'1TVQ': 'CHD', '1KX9': 'BDD'}.get(row['id'], spec['ligand'])
            all_atoms = {s: atoms(ROOT / p['path']) for s, p in row['provenance'].items()}
            reference = all_atoms['R']; chain = row['provenance']['R']['label_chain']
            polymer = [a for a in reference if a['label_asym_id'] == chain and a['label_seq_id'].isdigit()]
            instances = defaultdict(list)
            for atom in reference:
                if atom['label_comp_id'] == ligand and atom['label_seq_id'] in ('.', '?'):
                    instances[(atom['label_asym_id'], atom['auth_seq_id'])].append(atom)
            selected = {key: aa for key, aa in instances.items()
                        if min(math.dist(x['xyz'], y['xyz']) for x in aa for y in polymer) <= 4}
            ccd_path = ROOT / 'resources/remaining_tasks_20261113/ccd' / (ligand + '.cif')
            ccd = MMCIF2Dict(str(ccd_path))
            expected = {name for name, element in zip(ccd['_chem_comp_atom.atom_id'], ccd['_chem_comp_atom.type_symbol']) if element not in ('H', 'D')}
            ligand_checks = []
            for key, aa in selected.items():
                observed = [x['label_atom_id'] for x in aa]
                ligand_checks.append(dict(instance=list(key), heavy_atoms=len(aa),
                    missing=sorted(expected - set(observed)), unexpected=sorted(set(observed) - expected),
                    duplicates=len(observed) != len(set(observed)),
                    unambiguous=all(x['label_alt_id'] in ('.', '?') and float(x['occupancy']) == 1 for x in aa)))
            expected_count = {'1TVQ': 2, '1KX9': 3}.get(row['id'], 1)
            complete = len(selected) == expected_count and all(not x['missing'] and not x['unexpected'] and not x['duplicates'] and x['unambiguous'] for x in ligand_checks)
            flat = [a['xyz'] for aa in selected.values() for a in aa]
            center = [sum(a[k] for a in flat) / len(flat) for k in range(3)]
            assert len(flat) == row['ligand_atom_count'] and math.dist(center, row['center']) < 1e-8
            apertures = {}
            for side, aa in all_atoms.items():
                label = row['provenance'][side]['label_chain']; ca = defaultdict(list)
                for a in aa:
                    if a['label_asym_id'] == label and a['label_atom_id'] == 'CA' and a['label_seq_id'].isdigit():
                        ca[int(a['label_seq_id'])].append(a)
                patches = []
                for positions in row['aperture_patches']:
                    assert all(len(ca[p]) == 1 for p in positions)
                    xyz = [ca[p][0]['xyz'] for p in positions]
                    patches.append([sum(a[k] for a in xyz) / len(xyz) for k in range(3)])
                apertures[side] = math.dist(*patches)
                assert abs(apertures[side] - row['aperture'][side]) < 1e-8
            records.append(dict(id=row['id'], screen=folder, classification=row['classification'],
                independent_parser='Bio.PDB.MMCIF2Dict, Python arithmetic; generator uses Gemmi/Numpy',
                center_and_apertures_agree=True, apertures=apertures, ligand_complete=complete,
                ligand_instances=ligand_checks, ccd_sha256=sha256(ccd_path), original_case_sha256=sha256(BASE / folder / 'cases.jsonl')))
            if row['classification'] != 'evidence_insufficient': assert complete
    dump(BASE / 'pocket_atom_audit.json', dict(records=records, passed=True,
        strict_relative_cases=[r['id'] for r in records if r['classification'] != 'evidence_insufficient'],
        warning='A protocol-valid relative geometric opening is not a universal absolute open/closed label.'))
    print([(r['id'], r['ligand_complete'], r['center_and_apertures_agree']) for r in records])


if __name__ == '__main__': main()
