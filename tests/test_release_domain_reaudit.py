import unittest
from conformation_grounding.release_domain_reaudit import canonical_h_group,components,version_conflicts


class DomainReauditTests(unittest.TestCase):
    def test_h_group_is_first_two_numeric_segments(self):
        self.assertEqual(canonical_h_group('2002.1.1.64'),'2002.1')
        self.assertEqual(canonical_h_group('1.1.1.3'),'1.1')
        self.assertEqual(canonical_h_group('1.1.7.10'),'1.1')
        self.assertEqual(canonical_h_group('11.1.4.0'),'11.1')

    def test_no_silent_unclassified_or_convenience_identifier(self):
        for invalid in ('301622','0.0.0.0','2002','2002.x.1.3','1.1.1.1.1'):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):canonical_h_group(invalid)

    def test_independent_graph_is_transitive_and_direction_free(self):
        self.assertEqual(components(['A','B','C','D'],[{'a':'B','b':'A'},{'a':'B','b':'C'}]),[['A','B','C'],['D']])

    def test_multidomain_bridge_is_not_relaxed(self):
        # P1 and P3 have different domains, but P2 bridges both. Conservative
        # partitioning must keep all three together, even when counts shrink.
        self.assertEqual(len(components(['P1','P2','P3'],[{'a':'P1','b':'P2'},{'a':'P2','b':'P3'}])),1)

    def test_cath_putative_version_not_equivalent(self):
        rows=[{'member_id':'dev','partition_exposed':True,'domain_keys':[['CATH','putative','3.1.1.1']]},
              {'member_id':'test','partition_exposed':False,'domain_keys':[['CATH','v4_3_0','3.1.1.1']]}]
        result=version_conflicts(rows)
        self.assertEqual(len(result),1);self.assertTrue(result[0]['touches_exposed'])

    def test_same_version_has_no_version_conflict(self):
        rows=[{'member_id':str(i),'partition_exposed':bool(i),'domain_keys':[['ECOD_OFFICIAL_H','v295.2','2002.1']]} for i in range(2)]
        self.assertEqual(version_conflicts(rows),[])


if __name__=='__main__':unittest.main()
