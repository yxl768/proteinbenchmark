import unittest
import numpy as np
from conformation_grounding.extension_geometry import fit_transform, roi_grid, roi_mc, sasa, interface_metrics, site_positions
from conformation_grounding.probe_controls import fit,predict,metrics,samples

class ExtensionTests(unittest.TestCase):
    def test_rigid_transform_is_proper(self):
        a=np.array([[0.,0,0],[1,0,0],[0,2,0],[0,0,3]])
        rotation=np.array([[0.,-1,0],[1,0,0],[0,0,1]]); b=a@rotation+[4,5,6]
        r,t=fit_transform(a,b)
        np.testing.assert_allclose(b@r+t,a,atol=1e-12); self.assertAlmostEqual(np.linalg.det(r),1.)
    def test_roi_no_obstacles_connected_and_monotonic(self):
        center=np.zeros(3); empty=roi_grid([],center,radius=3.)
        obstacle=roi_grid([(center,'C')],center,radius=3.)
        self.assertTrue(empty['center_connected_to_ROI_boundary']); self.assertFalse(obstacle['center_is_free'])
        self.assertLess(obstacle['free_volume_angstrom3'],empty['free_volume_angstrom3'])
    def test_roi_probes_and_sampling_reproducible(self):
        atoms=[(np.array([2.,0,0]),'C')]; a=roi_mc(atoms,np.zeros(3),n=2000)
        self.assertEqual(a,roi_mc(atoms,np.zeros(3),n=2000))
        small=roi_grid(atoms,np.zeros(3),probe=0.)['free_volume_angstrom3']
        large=roi_grid(atoms,np.zeros(3),probe=2.)['free_volume_angstrom3']
        self.assertGreaterEqual(small,large)
    def test_invalid_grid_denied(self):
        for args in ({'spacing':0},{'radius':-1},{'probe':-1}):
            with self.assertRaises(ValueError): roi_grid([],np.zeros(3),**args)
    def test_surface_single_atom_analytic(self):
        self.assertAlmostEqual(sasa([(np.zeros(3),'C')]),4*np.pi*(1.7+1.4)**2)
    def test_interface_joint_translation_invariant(self):
        a={(1,'CA'):(np.zeros(3),'C')}; b={(2,'CA'):(np.array([2.,0,0]),'C')}
        first=interface_metrics(a,b); offset=np.array([10.,-2,5])
        second=interface_metrics({k:(v+offset,e) for k,(v,e) in a.items()},{k:(v+offset,e) for k,(v,e) in b.items()})
        self.assertGreater(first['total_buried_area_angstrom2'],0)
        self.assertAlmostEqual(first['total_buried_area_angstrom2'],second['total_buried_area_angstrom2'])
        self.assertEqual(first['contacts'],[(1,2)])
    def test_source_site_swap_and_insertions(self):
        entry={'display_states_swapped':True,'source_candidate':{'upstream_site_A':['X_10','X_11A'], 'upstream_site_B':['Y_20','Y_21']}}
        mapping={'A':{'1':{'auth_chain':'Y','auth_seq_id':'20','insertion_code':'?'},'2':{'auth_chain':'Y','auth_seq_id':'21','insertion_code':'?'}},
                 'B':{'1':{'auth_chain':'X','auth_seq_id':'10','insertion_code':'?'},'2':{'auth_chain':'X','auth_seq_id':'11','insertion_code':'A'}}}
        self.assertEqual(site_positions(entry,mapping),[1,2])
    def test_sequence_identical_cannot_get_changed_pair(self):
        rows=[{'family_component_id':'f','question_id':'q','state':s,'change':'gained','target':int(s=='B')} for s in ('A','B')]
        self.assertEqual(metrics(rows,[1,1])['changed_pair_macro_family'],0)
    def test_probe_controls_never_extract_holdout(self):
        rows=samples(); self.assertEqual({r['split'] for r in rows},{'train','development'})
        lookup={}
        for row in rows:
            if row['question_id'] in lookup: self.assertEqual(row['sequence_control'],lookup[row['question_id']])
            lookup[row['question_id']]=row['sequence_control']
    def test_probe_can_fit_separable_cpu_control(self):
        x=np.array([[-2.],[-1.],[1.],[2.]]); y=np.array([0,0,1,1]); w=np.full(4,.25)
        for h in (0,4): np.testing.assert_array_equal(predict(x,fit(x,y,w,7,hidden=h)),y)
    def test_training_arms_have_identical_units_and_facts(self):
        from conformation_grounding.io import ROOT,read_jsonl
        directory=ROOT/'experiments/training_ablation_dev_v1'
        sets=[]
        for arm in ('single_state','paired','paired_invariance','paired_evidence'):
            rows=read_jsonl(directory/(arm+'_private.jsonl'))
            self.assertEqual(len(rows),244); self.assertTrue(all(r['split']=='train' for r in rows))
            self.assertTrue(all(r['independent_facts_per_unit']==2 for r in rows))
            sets.append({r['unit_id'] for r in rows})
        self.assertTrue(all(s==sets[0] for s in sets))
    def test_review_phase1_has_no_reference_answers(self):
        from conformation_grounding.io import ROOT,read_jsonl
        rows=read_jsonl(ROOT/'review/expert_packet_v2/phase1_pilot_queries.jsonl')
        self.assertEqual(len(rows),327)
        allowed={'review_id','question_id','residues','atom','contact_cutoff_angstrom'}
        self.assertTrue(all(set(r)==allowed for r in rows))
    def test_review_archive_contents_verified_and_model_blind(self):
        import zipfile,hashlib
        from conformation_grounding.io import ROOT,load
        directory=ROOT/'review/expert_packet_v2'; manifest=load(directory/'packet_manifest.json')
        with zipfile.ZipFile(ROOT/'deliverables/expert_review_v2.zip') as z:
            for name,metadata in manifest['files'].items():
                self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),metadata['sha256'])
            self.assertFalse(any('responses.jsonl' in name or 'metrics.json' in name or 'agent_visual' in name for name in z.namelist()))
        self.assertEqual(load(directory/'review_protocol.json')['status'],'prepared only, no invitations sent, no appointments booked, no human approvals')
    def test_paid_api_cap_zero(self):
        from conformation_grounding.io import ROOT,load
        r=load(ROOT/'configs/extension_resources_20261008.json')
        self.assertEqual(r['api_spend_cap_usd'],0); self.assertFalse(r['paid_api_calls_authorized'])
    def test_deferred_expert_review_does_not_unlock_test(self):
        from conformation_grounding.io import ROOT,load
        decision=load(ROOT/'review/expert_review_decision.json')
        self.assertFalse(decision['external_review_required_to_continue_development'])
        self.assertEqual(decision['human_approvals'],0)
        self.assertFalse(decision['formal_test_scoring_authorization_changed'])
        self.assertFalse(load(ROOT/'experiments/holdout_candidate_v2/request_set.lock.json')['evaluation_authorized'])
    def test_reconstruction_failures_remain_in_classification_denominator(self):
        from conformation_grounding.esm_reconstruction import summarize
        rows=[{'family_component_id':'f','change':'gained','single_accuracy':1.,'pair_correct':True,
               'change_correct':True,'distance_MAE':.2,'delta_error':.1,'error':None},
              {'family_component_id':'f','change':'lost','single_accuracy':0.,'pair_correct':False,
               'change_correct':False,'distance_MAE':None,'delta_error':None,'error':{'type':'failure'}}]
        result=summarize(rows)
        self.assertEqual(result['pair_accuracy_macro_family'],.5)
        self.assertEqual(result['technical_failure_questions'],1)
        self.assertEqual(result['numeric_valid_questions'],1)
        self.assertEqual(result['distance_MAE_macro_family_angstrom'],.2)
    def test_reconstruction_keeps_exact_full_positions_and_sources(self):
        from conformation_grounding.io import ROOT,load,read_jsonl,sha256
        directory=ROOT/'experiments/esm3_reconstruction_dev_v1'
        protocol=load(directory/'protocol.json')
        self.assertEqual(protocol['test_candidate_samples_used'],0)
        self.assertTrue(protocol['no_coordinate_imputation'])
        self.assertTrue(protocol['no_missing_position_collapse'])
        for name,digest in load(directory/'results.lock.json')['files'].items(): self.assertEqual(sha256(directory/name),digest)
        for path in directory.glob('*.npz'):
            with np.load(path) as archive:
                xyz=archive['backbone']; positions=archive['sequence_positions']
                np.testing.assert_array_equal(positions,np.arange(1,len(xyz)+1))
                self.assertEqual(xyz.shape,(len(positions),3,3))
    def test_interface_source_inventory_excludes_existing_holdout_accessions(self):
        from conformation_grounding.io import ROOT,load,read_jsonl
        selected=load(ROOT/'experiments/interface_source_inventory_v1/selection.json')['chosen']
        protected={p for r in read_jsonl(ROOT/'splits/family_holdout_v2/split_manifest.jsonl') if r['split']=='test_candidate' for p in r['pdb_ids']}
        self.assertTrue(all(not ({r['pdb_a'].upper(),r['pdb_b'].upper()}&protected) for r in selected))
    def test_ROI_sensitivity_never_keeps_incomplete_local_atoms(self):
        from conformation_grounding.io import ROOT,read_jsonl
        rows=read_jsonl(ROOT/'experiments/ROI_parameter_sensitivity_dev_v1/measurements.jsonl')
        self.assertEqual(len(rows),54)
        for row in rows:
            if row['status']=='computed':
                self.assertFalse(row['missing_local_residues'])
                for state in ('A','B'):
                    self.assertEqual(row['measurements'][state]['grid']['probe_radius_angstrom'],row['probe_radius_angstrom'])
            else:
                self.assertNotIn('deltas_B_minus_A',row)
    def test_DPLM_probe_sequence_features_identical_across_states(self):
        from conformation_grounding.io import ROOT,read_jsonl
        rows=read_jsonl(ROOT/'experiments/dplm2_native_probes_dev_v1/features_private.jsonl'); by_question={}
        self.assertEqual(len(rows),1946)
        for row in rows:
            self.assertIn(row['split'],('train','development'))
            if row['question_id'] in by_question: self.assertEqual(row['DPLM2_sequence'],by_question[row['question_id']])
            by_question[row['question_id']]=row['DPLM2_sequence']
    def test_DPLM_all_probe_runs_same_complete_routing(self):
        from collections import defaultdict
        from conformation_grounding.io import ROOT,read_jsonl
        rows=read_jsonl(ROOT/'experiments/dplm2_native_probes_dev_v1/scored.jsonl'); groups=defaultdict(list)
        for row in rows: groups[row['run']].append(row['sample_id'])
        self.assertEqual(len(groups),18)
        for values in groups.values(): self.assertEqual(len(values),1458); self.assertEqual(len(set(values)),1458)
        expected=set(next(iter(groups.values())))
        self.assertTrue(all(set(v)==expected for v in groups.values()))
    def test_DPLM_comparison_keeps_unsupported_in_full_denominator(self):
        from conformation_grounding.io import ROOT,load
        c=load(ROOT/'experiments/dplm2_matched_comparison_dev_v1.json')
        self.assertEqual(c['matched_train_examples'],488)
        self.assertEqual(c['common_development_questions'],729)
        self.assertEqual(c['full_development_questions'],734)
        for name,row in c['results'].items():
            if name.startswith('DPLM2/'):
                self.assertEqual(row['unsupported_examples_in_full_denominator_as_not_correct'],10)
                self.assertEqual(row['full_development_denominator']['paired_questions'],734)
            if 'DPLM2_sequence' in name: self.assertEqual(row['common_support']['changed_pair_macro_family'],0)

if __name__=='__main__': unittest.main()
