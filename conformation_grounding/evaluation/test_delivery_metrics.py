import unittest
from delivery_metrics import resources, summarize_numeric, cost_summary, verify_batches


class DeliveryMetricsTests(unittest.TestCase):
    def test_zero_truth_and_unanswered_stay_in_denominator(self):
        common=dict(dataset='bsa_six_groups',model='test',condition='full_atoms',task='BSA',unit='angstrom^2',field='area_A')
        rows=[dict(common,request_id='1',expected_numeric=True,numeric_available=True,absolute_error=2.,relative_absolute_error=None,zero_truth=True),
              dict(common,request_id='2',expected_numeric=True,numeric_available=False,absolute_error=None,relative_absolute_error=None,zero_truth=False)]
        r=next(r for r in summarize_numeric(rows) if r['dataset']=='bsa_six_groups' and r['field']=='area_A')
        self.assertEqual((r['expected_numeric'],r['numeric_available'],r['zero_truth']),(2,1,1))
        self.assertEqual(r['MAE'],2.)
        self.assertIsNone(r['mean_relative_absolute_error'])

    def test_agent_includes_every_generation(self):
        response=dict(input_tokens=999,output_tokens=999,generations=[dict(input_tokens=10,output_tokens=2),dict(input_tokens=20,output_tokens=3)],tool_trace=[{}])
        r=resources(response)
        self.assertEqual((r['total_tokens'],r['model_calls'],r['tool_calls']),(35,2,1))

    def test_batch_time_is_counted_once(self):
        records=[dict(batch_request_ids=['a','b','c','d'],batch_seconds=40) for _ in range(4)]
        self.assertEqual(sum(resources(r)['seconds'] for r in records),40)
        self.assertIsNone(resources(dict(batch_seconds=40))['seconds'])

    def test_missing_batch_member_fails_verification(self):
        rows=[dict(model='test',response=dict(request_id='a',job='1',batch_request_ids=['a','b'],batch_seconds=10))]
        with self.assertRaises(AssertionError):verify_batches(dict(visual_contact=rows))

    def test_zero_success_cost_is_undefined_not_zero(self):
        rows=[dict(scorer='paired_labels',model='test',request=dict(condition='V'),
              score=dict(triplet_correct=False),response=dict(input_tokens=10,output_tokens=2))]
        r=cost_summary(dict(visual_contact=rows))[0]
        self.assertEqual(r['totals']['total_tokens'],12)
        self.assertIsNone(r['per_success']['total_tokens'])

    def test_missing_resource_is_not_a_partial_total(self):
        rows=[dict(scorer='paired_labels',model='test',request=dict(condition='V'),
              score=dict(triplet_correct=True),response=dict(input_tokens=10,output_tokens=2)),
              dict(scorer='paired_labels',model='test',request=dict(condition='V'),
              score=dict(triplet_correct=False),response=dict(output_tokens=2))]
        r=cost_summary(dict(visual_contact=rows))[0]
        self.assertEqual(r['coverage']['total_tokens'],1)
        self.assertIsNone(r['totals']['total_tokens'])


if __name__=='__main__':unittest.main()
