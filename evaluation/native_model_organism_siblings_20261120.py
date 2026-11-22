"""Test additional deposited states of the new complete, named partner assemblies."""
from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation import native_new_complexes_20261120 as original
from evaluation.pocket_family_blind_20261115 import freeze


def main():
    name='native_model_organism_siblings_20261120'
    parent='native_model_organism_assemblies_20261120'
    seeds={'9UV3':'K12_nucleotide_transhydrogenase','4UE3':'K12_hydrogenase_1','6D1Q':'K12_housekeeping_enzyme_complex',
           '6R0L':'rice_NFY_complex','4XIZ':'mitochondrial_UPS1_complex','5OJW':'yeast_ubiquitin_conjugating_complex'}
    source=ROOT/'review'/parent/'metadata_gate.jsonl'
    available={r['pdb'] for r in read_jsonl(source) if r['decision']=='candidate_construct'}
    assert set(seeds)<=available
    original.EXP,original.OUT,original.RES=(ROOT/d/name for d in ('experiments','review','resources'))
    freeze(original.EXP/'anchor_registration.json',dict(seeds=seeds,source_sha256=sha256(source),
        interaction_selection='Six named energy, metabolic, gene regulation, mitochondrial transport and conjugation systems in the fully modeled source panel. Search all other deposits co-indexed with the same two accessions. Earlier observed physical pairs are replay controls and are excluded from counts of new physical pairs. The previous aspartate carbamoyltransferase panel is already in the benchmark.',
        previous_pairs_sha256=sha256(ROOT/'experiments'/parent/'candidate_pairs.json'),
        inherited_qualification_sha256=sha256(original.__file__),source_code_sha256=sha256(__file__)))
    original.SEEDS=seeds;original.run()


if __name__=='__main__':main()
