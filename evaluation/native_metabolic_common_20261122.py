"""Audit common-coordinate interfaces that were previously checked only for fully present backbones."""
from collections import Counter
from unittest.mock import patch

from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation import native_digestive_observed_20261122 as measured
from evaluation.native_family_packet_20261115 import freeze as freeze_rows
from evaluation.pocket_family_blind_20261115 import freeze


NAME='native_metabolic_common_20261122'
EXP,OUT=(ROOT/d/NAME for d in ('experiments','review'))
SYSTEMS=('O23813_P27787','O28603_O28604','O66841_O66842','P00870_P00875','P00875_Q43832',
         'P0A6A8_P0A953','P0A6A8_P0AAI5','P0A6T9_P27248','P0AEJ6_P19636','P76077_P76079',
         'Q02293_Q04631','Q08602_Q08603','Q59109_Q59110','Q5SKW7_Q5SKW8','Q5SLR3_Q5SLR4',
         'Q8U194_Q8U195','Q9X1X4_Q9X1X5')


def run():
    src=ROOT/'review/native_model_partner_pairs_20261121'
    files=[src/'pairs.jsonl',src/'states.jsonl',ROOT/'experiments/native_model_partner_pairs_20261121/protocol.json']
    earlier=['native_partial_geometry_20261121','native_digestive_observed_20261122','native_amino_acid_observed_20261122','native_nutrient_observed_20261122']
    past=[ROOT/'review'/n/'pair_geometry.jsonl' for n in earlier]
    seen={tuple(sorted((r['A'],r['B']))) for f in past for r in read_jsonl(f)}
    freeze(EXP/'selection.json',dict(code=sha256(EXP/'selection_implementation.py'),geometry=sha256(measured.__file__),systems=list(SYSTEMS),
        sources={p.relative_to(ROOT).as_posix():sha256(p) for p in files+past},
        selection='Reopen all registered physical pairs of nutrient metabolism, sulfur metabolism, photosynthesis, prenyl transfer or respiratory electron-transfer complexes on this list. The older audit required a fully measured backbone and did not test common-coordinate geometry on rejected states. Keep the old physical identity and original classifications. Exclude any pair already adjudicated with the common-coordinate method. Use only biological assembly 1, unambiguous experimentally observed query atoms in both states, equal chemical constructs and the unchanged 7/9 A criterion. Review crosslinks, both partner families and crystal independence before considering native QA.'))
    pairs=[dict(A=r['A'],B=r['B'],system=r['group'],changed=r['passed']) for r in read_jsonl(files[0])
           if r['group'].removeprefix('native_') in SYSTEMS and tuple(sorted((r['A'],r['B']))) not in seen]
    ids={r[k] for r in pairs for k in ('A','B')}
    states=[dict(pdb=r['pdb'],path=r['filename'],sha256=r['sha256'],passed=r['passed']) for r in read_jsonl(files[1]) if r['pdb'] in ids]
    assert {s['pdb'] for s in states}==ids and len(states)==len(ids)
    freeze_rows(EXP/'states.jsonl',states,True);freeze_rows(EXP/'pair_audit.jsonl',pairs,True)
    def register(path,value):
        if path==EXP/'protocol.json':
            value=dict(value,execution_code=sha256(__file__),selection_sha256=sha256(EXP/'selection.json'),scope='Prior full-backbone exclusions retested under the separately registered common-coordinate contract for every eligible natural metabolic pair.')
        freeze(path,value)
    with patch.object(measured.source,'OUT',EXP),patch.multiple(measured,NAME=NAME,EXP=EXP,OUT=OUT,freeze=register):
        measured.run()
    print('SYSTEMS',Counter(r['system'] for r in read_jsonl(OUT/'pair_geometry.jsonl') if r['changed']),flush=True)


if __name__=='__main__':run()
