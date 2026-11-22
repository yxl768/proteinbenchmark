"""Use the same two-partner native screen on additional cellular assembly anchors."""
import argparse
from conformation_grounding.io import ROOT,read_jsonl,sha256
from evaluation import native_new_complexes_20261120 as parent
from evaluation.pocket_family_blind_20261115 import freeze

SETS=[
    {'1S6V':'yeast_cytochrome_c_peroxidase','3CJK':'copper_delivery','3MCB':'nascent_polypeptide_complex','4NE3':'centromere_S_X','6ODD':'mitochondrial_acyl_carrier'},
    {'1UW4':'RNA_surveillance','2BKR':'NEDD8_processing','2D7C':'Rab11_trafficking','5WBX':'calmodulin_channel','6OCG':'tubulin_detyr_processing'},
    {'3FAP':'FKBP12_FRB','1C1Y':'RAP1_RAF','3HEI':'ephrin_receptor','5TAR':'KRAS_PDEdelta','3H8K':'ubiquitin_carrier_ligase'}]


def run(i):
    source=ROOT/'review/native_complete_deposits_20261120/metadata_gate.jsonl'
    eligible={r['pdb'] for r in read_jsonl(source) if r['decision']=='candidate_construct'}
    assert all(set(s)<=eligible for s in SETS)
    freeze(ROOT/'experiments/native_model_system_siblings_20261120/protocol.json',dict(source_sha256=sha256(source),
        selection='Fifteen source anchors from the whole-modeled cellular heteromer panel selected before examining alternate-structure coordinates or model outputs. Search deposited structures co-indexed to both protein partners without the originating scan resolution restriction. Three registered sets of five, identical full native QA eligibility and margin checks.',panels=SETS,
        screening_sha256=sha256(parent.__file__),code_sha256=sha256(__file__)))
    name='native_model_system_siblings_'+str(i)+'_20261120'
    parent.SEEDS=SETS[i];parent.NAME=name
    parent.EXP,parent.OUT,parent.RES=(ROOT/d/name for d in ('experiments','review','resources'))
    parent.run()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('set',type=int,choices=range(3));run(p.parse_args().set)
