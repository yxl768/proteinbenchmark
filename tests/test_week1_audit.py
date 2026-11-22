import copy
import unittest

from conformation_grounding.week1_audit import detailed_mapping


def fixture():
    doc = {
        '_pdbx_poly_seq_scheme.asym_id': ['A', 'A'],
        '_pdbx_poly_seq_scheme.seq_id': ['1', '2'],
        '_pdbx_poly_seq_scheme.mon_id': ['GLY', 'ALA'],
        '_pdbx_poly_seq_scheme.auth_seq_num': ['10', '?'],
        '_pdbx_poly_seq_scheme.pdb_seq_num': ['10', '11'],
        '_pdbx_poly_seq_scheme.pdb_ins_code': ['A', '.'],
    }
    row = dict(id='1', label_asym_id='A', label_seq_id='1', label_comp_id='GLY',
               label_atom_id='CA', auth_asym_id='X', auth_seq_id='10', auth_atom_id='CA',
               pdbx_PDB_ins_code='A', label_alt_id='.', pdbx_PDB_model_num='1',
               occupancy='1', type_symbol='C', Cartn_x='1', Cartn_y='2', Cartn_z='3')
    doc.update({'_atom_site.' + k: [v] for k, v in row.items()})
    parsed = {'metadata': {'label_chain': 'A', 'auth_chain': 'X'},
              'chemical_sequence': ['GLY', 'ALA'], 'sequence': 'GA', 'coords': {1: [1, 2, 3]}}
    return doc, parsed


class Week1MappingTests(unittest.TestCase):
    def test_missing_coordinates_keep_sequence_and_author_scheme(self):
        doc, parsed = fixture()
        result = detailed_mapping(doc, parsed)
        self.assertEqual(len(result['positions']), 2)
        self.assertEqual(result['positions'][1]['coordinate_status'], 'no_deposited_atoms')
        self.assertEqual(result['positions'][1]['author_scheme'][0]['pdb_seq_num'], '11')
        self.assertFalse(result['positions'][0]['heavy_atoms_complete_unambiguous'])
        self.assertEqual(result['atom_site_to_sequence']['1']['sequence_position'], 1)
        self.assertEqual(result['observed_author_residue_to_sequence']['["X", "10", "A"]'], 1)

    def test_alternative_atoms_are_preserved_not_silently_selected(self):
        doc, parsed = fixture()
        for k in list(doc):
            if k.startswith('_atom_site.'):
                doc[k] *= 2
        doc['_atom_site.id'] = ['1', '2']
        doc['_atom_site.label_alt_id'] = ['A', 'B']
        doc['_atom_site.occupancy'] = ['0.5', '0.5']
        result = detailed_mapping(doc, parsed)
        self.assertEqual(len(result['positions'][0]['atoms']), 2)
        self.assertTrue(result['positions'][0]['heavy_atom_ambiguous_or_partial'])
        self.assertFalse(result['positions'][0]['heavy_atoms_complete_unambiguous'])

    def test_sequence_atom_disagreement_is_rejected(self):
        doc, parsed = fixture()
        doc['_atom_site.label_comp_id'] = ['ALA']
        with self.assertRaisesRegex(ValueError, 'atom/sequence'):
            detailed_mapping(doc, parsed)

    def test_duplicate_atom_site_id_is_rejected(self):
        doc, parsed = fixture()
        for k in list(doc):
            if k.startswith('_atom_site.'):
                doc[k] *= 2
        with self.assertRaisesRegex(ValueError, 'ambiguous atom identity'):
            detailed_mapping(doc, parsed)


if __name__ == '__main__':
    unittest.main()
