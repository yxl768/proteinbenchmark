import copy
import tempfile
import unittest
from pathlib import Path
from conformation_grounding.release_task_recompute import (
    atom,author_groups,contact_label,compare_numeric,safe_path,transformed)


class PublicTaskRecomputeTests(unittest.TestCase):
    def fixture(self):
        a={'atom_site_id':'1','auth_seq_id':'42','insertion_code':'?','residue_name':'GLN','altloc':'.','occupancy':1.,'xyz':[1.,2.,3.]}
        b={**a,'atom_site_id':'2','auth_seq_id':'137','residue_name':'LYS','xyz':[10.,2.,3.]}
        return {'sequences':{'A':['GLN','LYS']},'chains':{'A':{1:{'CA':[a]},2:{'CA':[b]}}}}

    def test_public_replay_uses_author_mapping_not_array_index(self):
        groups=author_groups(self.fixture(),'A',{'groups':[[42],[137]],'expected':{'42':'GLN','137':'LYS'}})
        self.assertEqual(groups,[[1],[2]])

    def test_partial_and_duplicate_atoms_do_not_become_truth(self):
        s=self.fixture();s['chains']['A'][1]['CA'][0]['occupancy']=.8
        with self.assertRaisesRegex(ValueError,'occupancy'):atom(s,'A',1,'CA')
        s=self.fixture();s['chains']['A'][1]['CA']*=2
        with self.assertRaisesRegex(ValueError,'ambiguous'):atom(s,'A',1,'CA')

    def test_raw_assembly_operation_is_required(self):
        d={'_pdbx_struct_assembly_gen.assembly_id':['1'],'_pdbx_struct_assembly_gen.oper_expression':['1,2'],
           '_pdbx_struct_assembly_gen.asym_id_list':['A'],'_pdbx_struct_oper_list.id':['1','2']}
        for i in range(3):
            for j in range(3):d[f'_pdbx_struct_oper_list.matrix[{i+1}][{j+1}]']=[str(int(i==j)),str(-int(i==j) if i<2 else int(i==j))]
            d[f'_pdbx_struct_oper_list.vector[{i+1}]']=['0',str([10,20,30][i])]
        self.assertEqual(transformed({'doc':d},{'operation_id':'2','label_chain':'A'},[1,2,3],'1'),[9,18,33])
        with self.assertRaisesRegex(ValueError,'not_in_declared'):
            transformed({'doc':d},{'operation_id':'2','label_chain':'A'},[1,2,3],'9')

    def test_threshold_guard_and_contact_semantics(self):
        self.assertEqual(contact_label(7.5,8.5,'CA'),'lost')
        self.assertEqual(contact_label(5.,4.,'heavy'),'gained')
        with self.assertRaisesRegex(ValueError,'buffer'):contact_label(7.9,10.,'CA')
        with self.assertRaisesRegex(ValueError,'stable'):contact_label(20.,20.,'CA')

    def test_nested_numeric_missing_or_tampered_evidence_fails(self):
        with self.assertRaisesRegex(ValueError,'missing_numeric'):compare_numeric({'A':1.},{'A':1.,'B':2.})
        with self.assertRaisesRegex(ValueError,'numeric_recomputation'):compare_numeric({'A':1.},{'A':2.})
        compare_numeric({'A':1.00000001},{'A':1.})

    def test_paths_cannot_escape_export(self):
        p=Path.cwd()/'test_path_boundary_without_creating_files'
        with self.assertRaisesRegex(ValueError,'outside'):safe_path(p,'../outside.cif')
        self.assertEqual(safe_path(p,'raw/test.cif'),p.resolve()/'raw/test.cif')


if __name__=='__main__':unittest.main()
