"""Reconstruct new functional and assembly query coordinates from archived mmCIF."""
from collections import defaultdict
from hashlib import sha256
from io import StringIO
from pathlib import Path
from zipfile import ZipFile
import argparse
import json
import math

import gemmi
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

BASE = Path(__file__).resolve().parents[1]
AA = dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(), 'ARNDCQEGHILKMFPSTWYV'))


def verify_sources():
    source = json.loads((BASE / 'data_manifest/family_extension_20261209.json').read_text(encoding='utf-8'))
    path = BASE / source['archive']['path']
    assert sha256(path.read_bytes()).hexdigest() == source['archive']['sha256']
    data, structures = {}, {}
    parser_error = 0.; atoms = 0
    with ZipFile(path) as z:
        manifest = json.loads(z.read('ARCHIVE_MANIFEST.json'))
        for name, spec in manifest.items():
            b = z.read(name)
            assert len(b) == spec['bytes'] and sha256(b).hexdigest() == spec['sha256'], name
            if not (name.startswith('raw_structures/') and name.endswith('.cif')): continue
            text = b.decode('utf-8'); block = gemmi.cif.read_string(text).sole_block()
            bd = MMCIF2Dict(StringIO(text)); pdb = Path(name).stem
            for key in ('_atom_site.label_asym_id', '_atom_site.label_seq_id', '_atom_site.label_atom_id', '_entity_poly_seq.mon_id'):
                values = [gemmi.cif.as_string(v) if v.startswith(('"', "'")) else v for v in block.find_values(key)]
                assert values == bd[key], (pdb, key)
            gd = np.array([[float(x) for x in block.find_values('_atom_site.Cartn_' + a)] for a in 'xyz']).T
            bc = np.array([[float(x) for x in bd['_atom_site.Cartn_' + a]] for a in 'xyz']).T
            parser_error = max(parser_error, float(np.max(np.abs(gd-bc))))
            assert parser_error < 1e-10
            atoms += len(gd); data[pdb] = bd; structures[pdb] = gemmi.make_structure_from_block(block)
        def read(name): return json.loads(z.read(name))
        def jsonl(name): return [json.loads(s) for s in z.read(name).decode('utf-8-sig').splitlines() if s.strip()]
        def ca(pdb, chain, pos, author=False):
            d = data[pdb]; prefix = 'auth' if author else 'label'
            columns = [d['_atom_site.' + k] for k in (prefix+'_asym_id', prefix+'_seq_id', 'label_atom_id', 'label_alt_id', 'occupancy', 'pdbx_PDB_model_num')]
            keep = [i for i, row in enumerate(zip(*columns)) if row[0] == chain and row[1] == str(pos) and row[2] == 'CA' and row[3] in ('.', '?') and abs(float(row[4])-1) < 1e-8 and row[5] == '1']
            assert len(keep) == 1, (pdb, chain, pos, author, keep)
            i, = keep
            return [float(d['_atom_site.Cartn_' + a][i]) for a in 'xyz']
        functional = []
        for intake in ('independent_families_20261209', 'independent_functional_t4_20261209'):
            functional += read('experiments/' + intake + '/functional_questions_private.json')
        distance_errors = []; queried = 0
        for q in functional:
            for side, src in q['source_states'].items():
                pdb = src['pdb_id']; d = data[pdb]
                entities = dict(zip(d['_struct_asym.id'], d['_struct_asym.entity_id']))
                ent = entities[src['label_chain']]
                seq = ''.join(AA[mon] for eid, mon in zip(d['_entity_poly_seq.entity_id'], d['_entity_poly_seq.mon_id']) if eid == ent)
                assert seq == q['sequence'], q['question_id']
                means = []
                for patch in q['positions']:
                    points = [ca(pdb, src['author_chain'], pos, author=True) for pos in patch]
                    queried += len(points)
                    means.append([math.fsum(p[j] for p in points)/len(points) for j in range(3)])
                value = math.dist(*means)
                error = abs(value - q['distances'][side]); distance_errors.append(error)
                assert error < 1e-3, (q['question_id'], side, error)
        composition_atoms = 0; assembly_error = 0.; composition_questions = 0
        for intake in ('independent_interface_composition_20261209', 'independent_interface_matched_20261209'):
            questions = jsonl('experiments/' + intake + '/questions_private.jsonl')
            composition_questions += len(questions)
            for q in questions:
                for side, provenance in q['atom_provenance'].items():
                    for atom, src in provenance.items():
                        pdb = Path(src['source_path']).stem.upper()
                        point = ca(pdb, src['label_chain'], src['label_seq_id'])
                        assembly, = [a for a in structures[pdb].assemblies if a.name == src['assembly_id']]
                        ops = [op for g in assembly.generators if src['label_chain'] in g.subchains for op in g.operators if op.name == src['operation_id']]
                        assert ops
                        p = ops[0].transform.apply(gemmi.Position(*point))
                        value = [p.x, p.y, p.z]
                        error = max(abs(a-b) for a, b in zip(value, q['coordinates'][side][atom]))
                        assembly_error = max(assembly_error, error); composition_atoms += 1
                        assert error < 1e-6, (q['question_id'], side, atom, error)
    result = dict(passed=True, archive_sha256=source['archive']['sha256'],
        raw_cif_files=len(data), parsed_atoms=atoms, dual_parser_max_coordinate_error=parser_error,
        functional_questions=len(functional), functional_state_distances=len(distance_errors), functional_CA_lookups=queried,
        functional_max_distance_error=max(distance_errors), composition_questions=composition_questions,
        assembly_CA_lookups=composition_atoms, assembly_max_coordinate_error=assembly_error)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=Path('family_source_verification.json'))
    args = cli.parse_args()
    result = verify_sources()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
