"""Check new exclusions from independent atom tables and reconcile like-for-like denominators."""
from collections import Counter
from itertools import combinations, zip_longest
from math import dist

from scipy.spatial import cKDTree
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation import audit_new_pocket_exclusions_20261121 as independent
from evaluation.report_scored_followup_20261120 import geometry_ids
from evaluation.strict_complete_sites_20261121 import PARENTS, NAME
from evaluation.audit_ligand_copy_grids_20261121 import run as check_grids
from evaluation import audit_ligand_copy_grids_20261121 as grid_audit
from unittest.mock import patch

OUT=ROOT/'review/guide_reaudit_20261121'
COHORTS=(*PARENTS,NAME,'strict_near_complete_20261121','strict_near_remainder_20261121',
         'strict_crop_constructs_20261121','strict_all_reference_states_20261121','strict_source_recovery_20261121',
         'strict_catalog_families_20261121','strict_associated_chemistry_20261121','strict_named_conformations_20261121',
         'strict_model_enzyme_census_20261121','strict_new_reference_siblings_20261121','strict_recent_deposits_20261121')
FORMAL_RECOVERIES=('strict_cath_released_20261121','strict_released_siblings_20261121','strict_cryptosite_curated_20261121','strict_green_metabolism_20261121',
                   'strict_ahoj_curated_20261121','strict_ahoj_remainder_20261121',
                   'strict_ahoj_enzyme_species_20261121','strict_enzyme_constructs_20261121','strict_pscdb_20261121',
                   'strict_pocketminer_cases_20261121')


def patch_witness(row):
    r=row['candidate'];ligand=r['ligand_instance'];ref,ca,_=independent.protein(r['holo'],r['holo_chain'])
    _,other,_=independent.protein(r['apo'],r['apo_chain'])
    coords=[a['xyz'] for a in independent.atom_table(r['holo']) if a['label_asym_id']==ligand['label_asym_id']
            and a['label_comp_id']==ligand['CCD'] and a['auth_asym_id']==ligand['auth_chain'] and a['auth_seq_id']==str(ligand['auth_seq_id'])]
    assert coords
    tree=cKDTree(coords)
    lining=sorted(i for i in ca if min(tree.query([a['xyz'] for a in ref[i]])[0])<=5)
    assert len(lining)>=4
    a,b=max(combinations(lining,2),key=lambda ij:(dist(ca[ij[0]],ca[ij[1]]),-ij[0],-ij[1]))
    first=[i for i in lining if dist(ca[i],ca[a])<=dist(ca[i],ca[b])]
    sizes=[len(first),len(lining)-len(first)]
    if row['reason'].endswith('insufficient_aperture_patch'):
        assert min(sizes)<2
        return dict(seed_positions=[a,b],lining=lining,patch_sizes=sizes)
    if row['reason'].endswith('insufficient_fixed_local_anchors'):
        anchors=sorted(i for i in ca.keys()&other.keys() if dist(ca[i],ca[a])<=8)
        assert len(anchors)<6
        return dict(seed_positions=[a,b],shared_anchors_within_8A=anchors)
    return None


def chemistry_witness(candidate):
    from evaluation.strict_pocket_audit_20261114 import chemical_sequence
    monomers=[]
    for state in ('holo','apo'):
        pdb,chain=candidate[state],candidate[state+'_chain']
        label,={a['label_asym_id'] for a in independent.atom_table(pdb) if a['auth_asym_id']==chain and a['label_seq_id'].isdigit()}
        monomers.append(chemical_sequence(independent.RAW/(pdb+'.cif'),label))
    differences=[(i,a,b) for i,(a,b) in enumerate(zip_longest(*monomers),1) if a!=b]
    assert differences
    return dict(poly_seq_lengths=list(map(len,monomers)),first_difference=list(differences[0]),differing_positions=len(differences))


def run():
    previous=ROOT/'review/remaining_units_20261120/latest_verified.json'
    base=load(previous)['strict_pockets']; keys=set();pairs=set();receipts={}
    for p,digest in base['inputs_sha256'].items():
        if not p.endswith('.jsonl') or p.endswith('/measurements.jsonl'):continue
        assert sha256(ROOT/p)==digest
        records=read_jsonl(ROOT/p)
        if not records or 'candidate' not in records[0]:continue
        k,v=geometry_ids(records);keys.update(k);pairs.update(v)
    assert (len(keys),len(pairs))==(base['cumulative_geometry_specs'],base['cumulative_unordered_PDB_pairs'])==(2060,599)
    detail={};witnesses=[];cons=set();new_keys=set();new_pairs=set();registered=set()
    reference_instances=set();directed_site_comparisons=set()
    for name in (*COHORTS,*FORMAL_RECOVERIES,'strict_food_lipases_20261122','strict_gate_carriers_20261122',
                 'strict_cazyme_pairs_20261122','strict_d3pm_archive_20261122','strict_sugar_siblings_20261122',
                 'strict_unexposed_complex_sites_20261122','strict_compatible_solutes_20261122',
                 'strict_homolog_apertures_20261122','strict_metabolic_aperture_homologs_20261122',
                 'strict_homolog_reference_states_20261122','strict_shared_ligand_homologs_20261122',
                 'strict_homolog_clean_siblings_20261122','strict_elife_matched_pairs_20261122',
                 'strict_moad_ligand_sites_20261122','strict_moad_site_siblings_20261122','strict_moad_metabolic_homologs_20261122'):
        folder=ROOT/'review'/name;exp=ROOT/'experiments'/name
        files=[folder/f for f in ('geometry_cases.jsonl','summary.json','measurements.jsonl','selection.json','family_summary.json')]
        files+=[exp/f for f in ('source_sample.json','selection_protocol.json','admitted_cases.json','raw_inputs.lock.json')]
        for p in files:receipts[p.relative_to(ROOT).as_posix()]=sha256(p)
        records=read_jsonl(files[0]);s=load(files[1]);admitted=load(exp/'admitted_cases.json')
        assert s['complete'] and s['strict_thresholds_unchanged'] and s['fixed_sites']==len(records) and len(admitted)==s['admitted_strict_sites']
        sample=load(exp/'source_sample.json')
        assert s['measurements']==len(read_jsonl(folder/'measurements.jsonl')) and s['selected_specs']==len(sample)
        registered.update((r['apo'],r['holo'],r['apo_chain'],r['holo_chain'],r['ligand']) for r in sample)
        grid_rows = [r for r in records if r.get('checks')]
        assert len(grid_rows) == s['complete_grid_sites']
        verified_grids = {}
        if grid_rows:
            with patch.multiple(grid_audit, NAME=name, OUT=folder):
                check_grids()
            grid_path = folder/'independent_grid_summary.json'
            grid = load(grid_path)
            assert grid['complete'] and grid['recomputed_aperture_sites'] == len(grid_rows)
            assert grid['parameter_comparisons'] == s['measurements']
            verified_grids = {r['site']: r for r in read_jsonl(folder/'independent_grid_sites.jsonl')}
            for p in (grid_path, folder/'independent_grid_sites.jsonl'):
                receipts[p.relative_to(ROOT).as_posix()] = sha256(p)
        k,v=geometry_ids(records)
        new_keys.update(k-keys);new_pairs.update(v-pairs);keys.update(k);pairs.update(v)
        reasons=Counter();checked=0
        for row in records:
            candidate=row['candidate'];ligand=candidate['ligand_instance']
            physical_reference=(candidate['holo'],ligand['label_asym_id'],ligand['auth_chain'],str(ligand['auth_seq_id']),
                                ligand.get('insertion_code',' ').strip(),ligand['CCD'])
            reference_instances.add(physical_reference)
            directed_site_comparisons.add((candidate['apo'],candidate['apo_chain'],candidate['holo_chain'],physical_reference))
            cons.add(candidate['conservative_family'])
            if row['classification']!='evidence_insufficient':continue
            reason=row.get('reason','unknown')
            if row.get('checks'):
                grid_site = verified_grids[row['candidate']['site_sampling_sha256']]
                assert not (grid_site['all_directions'] and grid_site['primary_volume'])
                reason='full_grid_failed_strict_joint_rule';w=grid_site
            else:
                w=independent.check(row)
            if w is None and reason.endswith(':deposited_chemical_sequences_differ'):w=chemistry_witness(row['candidate'])
            if w is None and reason.endswith(('insufficient_aperture_patch','insufficient_fixed_local_anchors')):w=patch_witness(row)
            reasons[reason]+=1
            if w is not None:
                checked+=1; witnesses.append(dict(cohort=name,site=row['candidate']['site_sampling_sha256'],reason=reason,witness=w))
        detail[name]=dict(selected=s['selected_specs'],qualified=s['qualified_parents'],measured_specs=len(k),
            measured_pairs=len(v),sites=len(records),checked_exclusions=checked,grids=s['complete_grid_sites'],
            measurements=s['measurements'],admitted=s['admitted_strict_sites'],reasons=dict(reasons))
    path=OUT/'strict_exclusion_witnesses.jsonl';write_jsonl(path,witnesses)
    out=dict(historical_report_sha256=sha256(previous),historical_specs=2060,historical_pairs=599,
        cohorts=detail,added_geometry_specs=len(new_keys),added_unordered_pairs=len(new_pairs),cumulative_geometry_specs=len(keys),
        cumulative_unordered_pairs=len(pairs),selected_spec_records=sum(x['selected'] for x in detail.values()),unique_selected_specs=len(registered),
        sites=sum(x['sites'] for x in detail.values()),total_admitted=sum(x['admitted'] for x in detail.values()),
        unique_deposited_reference_ligand_instances=len(reference_instances),
        unique_directed_site_comparisons=len(directed_site_comparisons),
        different_CATH_signatures_among_nominated_sites=len(cons),independently_confirmed_exclusions=len(witnesses),
        witnesses_sha256=sha256(path),source_files_sha256=receipts)
    dump(OUT/'strict_screen_summary.json',out)
    print({k:v for k,v in out.items() if not isinstance(v,dict) and 'sha256' not in k},flush=True)


if __name__=='__main__':run()
