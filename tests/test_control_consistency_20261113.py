import copy
import unittest
from evaluation.control_consistency_20261113 import compare


def row(condition='paired'):
    return dict(question_id='q',group='g',task='heterointerface',condition=condition,
                parsed=dict(answer_A='contact',answer_B='no_contact',change='lost',distance_A=6.,distance_B=10.),
                schema_valid=True,labels_correct=True,change_correct=True,complete_answer_correct=True)


class ControlTests(unittest.TestCase):
    def test_constant_wrong_is_not_success(self):
        a=row();b=row('se3')
        for r in (a,b):r.update(labels_correct=False,change_correct=False,complete_answer_correct=False)
        result=compare(a,b)
        self.assertTrue(result['labels_consistent']);self.assertFalse(result['joint_labels_correct_and_consistent'])

    def test_swap_direction_and_state_mapping(self):
        a=row();b=row('swapped')
        b['parsed']=dict(answer_A='no_contact',answer_B='contact',change='gained',distance_A=10.,distance_B=6.)
        result=compare(a,b)
        self.assertTrue(result['joint_labels_correct_and_consistent']);self.assertTrue(result['distances_consistent'])
        b['parsed']['change']='lost'
        self.assertFalse(compare(a,b)['labels_consistent'])

    def test_invalid_pair_stays_in_denominator(self):
        a=row();b=row('renumber');b['schema_valid']=False
        self.assertFalse(compare(a,b)['labels_consistent']);self.assertFalse(compare(a,b)['distances_consistent'])

    def test_gate_swap_sign(self):
        a=row();b=row('swapped')
        for r in (a,b):r['task']='gate';r['labels_correct']=None
        a['parsed']=dict(change='increased',distance_A=6.,distance_B=10.)
        b['parsed']=dict(change='decreased',distance_A=10.,distance_B=6.)
        self.assertTrue(compare(a,b)['joint_labels_correct_and_consistent'])


if __name__=='__main__':unittest.main()
