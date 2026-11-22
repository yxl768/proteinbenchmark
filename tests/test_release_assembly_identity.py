import tempfile
from pathlib import Path
import unittest
from conformation_grounding.release_assembly_identity import chemical_chain


class AssemblyIdentityTests(unittest.TestCase):
    def read_sequence(self,rows):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            self.assertTrue(Path(folder).resolve().is_relative_to(Path(__file__).resolve().parent))
            path=Path(folder)/'example.cif'
            path.write_text('data_example\nloop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\nB 2\n#\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n'+rows+'\n#\n',encoding='ascii')
            return chemical_chain(path,'A')

    def test_full_deposited_sequence_uses_exact_entity_and_numeric_order(self):
        self.assertEqual(self.read_sequence('1 10 GLY\n2 1 MSE\n1 2 ALA\n1 1 MET'),['MET','ALA','GLY'])

    def test_microheterogeneous_residue_cannot_be_silently_collapsed(self):
        with self.assertRaises(ValueError):self.read_sequence('1 1 MET\n1 2 ALA\n1 2 GLY')


if __name__=='__main__':unittest.main()
