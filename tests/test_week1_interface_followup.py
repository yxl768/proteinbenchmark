import math
import unittest
import numpy as np
from conformation_grounding.week1_interface_followup import expand_expression, raw_transforms, match_partners, contact_questions
from conformation_grounding.week1_interface_expansion import homodimer_aware_questions


def chain(sequence='AAA', points=None):
    points=points or {1:[0.,0.,0.],2:[1.,0.,0.],3:[2.,0.,0.]}
    return {'sequence':sequence,'topology':[],'coords':{k:np.array(v) for k,v in points.items()},'independent':points}


class LocalInterfaceProtocolTests(unittest.TestCase):
    def test_operation_products_preserve_noncommutative_order(self):
        self.assertEqual(expand_expression('(1-2)(3,4)'),[('1','3'),('1','4'),('2','3'),('2','4')])
        doc={'_pdbx_struct_oper_list.id':['1','2'],'_pdbx_struct_assembly_gen.assembly_id':['1'],
             '_pdbx_struct_assembly_gen.oper_expression':['(1)(2)'],'_pdbx_struct_assembly_gen.asym_id_list':['A']}
        rot=[[0,-1,0],[1,0,0],[0,0,1]]
        for i in range(3):
            for j in range(3): doc[f'_pdbx_struct_oper_list.matrix[{i+1}][{j+1}]']=[str(rot[i][j]),str(int(i==j))]
            doc[f'_pdbx_struct_oper_list.vector[{i+1}]']=['0',str(int(i==0)*2)]
        _,matrix,vector=raw_transforms(doc,'1','A')[0]
        np.testing.assert_allclose(vector,[0,2,0]); np.testing.assert_allclose(matrix@np.array([1,0,0])+vector,[0,3,0])

    def test_unique_remaining_homodimer_partner_is_valid(self):
        a={'A1':chain(),'A2':chain()}; b={'B1':chain(),'B2':chain()}
        self.assertEqual(match_partners(a,b,'A1','B2'),[('A2','B1')])
        a['A3']=chain(); b['B3']=chain()
        with self.assertRaisesRegex(ValueError,'equivalent_partner'): match_partners(a,b,'A1','B2')

    def test_complete_sequence_and_topology_must_match(self):
        a={'A1':chain(),'B1':chain('GGG')}; b={'X1':chain(),'Y1':chain('GGA')}
        with self.assertRaisesRegex(ValueError,'partner_sequence'): match_partners(a,b,'A1','X1')
        b['Y1']=chain('GGG'); b['Y1']['topology']=[(1,3)]
        with self.assertRaisesRegex(ValueError,'topology'): match_partners(a,b,'A1','X1')

    def test_independent_distances_and_uncertainty_band(self):
        targets=[chain('A',{1:[0.,0.,0.]})]*2
        partners=[chain('G',{1:[6.,0.,0.]}),chain('G',{1:[9.,0.,0.]})]
        result=contact_questions(targets,partners)
        self.assertEqual(result['counts'],{'lost':1}); self.assertEqual(result['questions'][0]['distance_B_angstrom'],9.)
        partners[1]=chain('G',{1:[8.,0.,0.]})
        self.assertEqual(contact_questions(targets,partners)['questions'],[])

    def test_missing_local_CA_does_not_hide_low_coverage(self):
        targets=[chain('AAA',{1:[0.,0.,0.]}),chain('AAA',{1:[0.,0.,0.]})]
        with self.assertRaisesRegex(ValueError,'target_CA_coverage'): contact_questions(targets,[chain(),chain()])

    def test_independent_transform_disagreement_rejected(self):
        target=chain('A',{1:[0.,0.,0.]}); pa=chain('G',{1:[6.,0.,0.]}); pb=chain('G',{1:[9.,0.,0.]})
        pb['independent']={1:[10.,0.,0.]}
        with self.assertRaisesRegex(ValueError,'independent_distance'): contact_questions([target,target],[pa,pb])

    def test_homodimer_target_swap_cannot_fabricate_interface_change(self):
        a=chain('AA',{1:[0.,0.,0.],2:[0.,1.,0.]})
        b=chain('AA',{1:[6.,0.,0.],2:[9.,1.,0.]})
        directed=contact_questions([a,b],[b,a])
        self.assertEqual(directed['counts']['gained'],1); self.assertEqual(directed['counts']['lost'],1)
        result=homodimer_aware_questions([a,b],[b,a])
        self.assertEqual(result['counts'].get('gained',0)+result['counts'].get('lost',0),0)
        self.assertTrue(result['chain_swap_invariance_checked'])
        self.assertEqual(len(result['questions']),3)
        self.assertEqual({tuple(q['unordered_sequence_positions']) for q in result['questions']},{(1,1),(1,2),(2,2)})

    def test_mixed_repeated_target_is_quarantined(self):
        from conformation_grounding.week1_interface_curated import safe_match
        first={'A1':chain('A',{1:[0.,0.,0.]}),'A2':chain('A',{1:[10.,0.,0.]}),'B1':chain('G',{1:[16.,0.,0.]})}
        with self.assertRaisesRegex(ValueError,'ambiguous_repeated_target'):
            safe_match(first,first,'A1','A2')


if __name__=='__main__': unittest.main()
