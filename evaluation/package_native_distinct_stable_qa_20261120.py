"""Freeze the same original eleven conditions after auditing the diffraction records."""
from conformation_grounding.io import ROOT,load,sha256
from evaluation import package_native_stable_qa_20261120 as packet
from evaluation.native_all_copies_qa_20261120 import prepare

if __name__=='__main__':
    name='native_distinct_stable_qa_20261120'
    packet.NAME=name;packet.EXP=ROOT/'experiments'/name;packet.OUT=ROOT/'review'/name
    packet.SOURCE=ROOT/'review/native_stable_diffraction_20261120'
    verification=load(packet.SOURCE/'summary.json')
    assert verification['original_pair_excluded_from_natural_controls'] and len(verification['eligible_selected'])==1
    packet.build(job_name='pb_stable20_data',worker='native_distinct_stable_free_20261120.py',assembly_preparer=prepare,extra_plan=dict(
        diffraction_audit_sha256=sha256(packet.SOURCE/'diffraction_audit.jsonl'),diffraction_selection_sha256=sha256(packet.SOURCE/'summary.json'),
        primary_stable_pair=verification['eligible_selected'][0],excluded_from_primary=['4P4Q/5CIF'],
        scope='Six stable interface measurements in complete A2B2 biological assemblies. Matched deposited sequences. Independently measured diffraction. New to the five-family native panel; one CATH superfamily overlaps the wider historical benchmark. No new gain or loss.',
        data_provenance='Two independently supported diffraction datasets of the same deposited construct assessed on six stable local interface queries. Distinct experimental ligand conditions. Repeated deposition control is tracked separately.'))
