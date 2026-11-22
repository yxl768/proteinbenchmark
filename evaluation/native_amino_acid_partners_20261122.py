"""Search natural nutrient-biosynthesis heteromers for independent interchain rearrangements."""
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT,sha256
from evaluation import native_digestive_partners_20261122 as census
from evaluation import native_digestive_observed_20261122 as measured


NAME='native_amino_acid_partners_20261122'
OBS='native_amino_acid_observed_20261122'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
TERMS=('tryptophan synthase','imidazole glycerol phosphate synthase','imidazole glycerol phosphate cyclase',
       'anthranilate synthase','aminodeoxychorismate synthase','carbamoyl phosphate synthase',
       'glutamate synthase','acetolactate synthase','acetohydroxyacid synthase','acetylglutamate kinase')
TAXA={4932,559292,3702,39947,4530,4565,4577,4081,3847,224308,83333,511145,1423,
      243274,2336,186497,2261,44689,300852,274,2287,69014,2190,273057,444157,1422}
NAMES=re.compile(r'tryptophan synthase|indole.{0,18}glycerol|imidazole.{0,12}glycerol|histidine biosynth|glutaminase|amidotransferase|anthranilate synthase|aminodeoxychorismate|carbamo.y?l.phosphate|carbamoyl phosphate|glutamate synthase|acetolactate synthase|acetohydroxyacid synthase|acetylglutamate kinase|nitrogen regulatory protein p.?ii|nitrogen regulatory protein gln',re.I)


def run():
    original_search=census.base.search
    freezer=census.freeze
    def public_search(_name,taxa,terms):
        return original_search('amino_acid_biosynthesis',taxa,terms)
    def register(path,value):
        if path==EXP/'protocol.json':
            value=dict(value,implementation=sha256(__file__),source_enumerator=sha256(census.__file__),
                selection='Search experimental two-protein complexes of named amino-acid and nitrogen-assimilation pathways in the listed plants, yeast and standard microbiological model taxa. Require both protein annotations, distinct accessions, matching deposited constructs and sequences in two different X-ray entries <=2.5 A. Exclude previous native Pfam families including IDH3. Screen all new exact-construct pairs. Check biological assembly 1, common resolved atoms, two algorithms for a 7/9 A contact change, then independent crystal data and domain family isolation. No model-predicted assemblies or coordinates.')
        freezer(path,value)
    with patch.multiple(census,NAME=NAME,EXP=EXP,OUT=OUT,RES=RES,TAXA=TAXA,TERMS=TERMS,PROTEINS=NAMES,freeze=register),patch.object(census.base,'search',public_search):
        census.run()
    target=ROOT/'experiments'/OBS
    def register_geometry(path,value):
        if path==target/'protocol.json':
            value=dict(value,implementation=sha256(__file__),measurement_code=sha256(measured.__file__),
                       scope='Every newly registered amino-acid biosynthesis pair, all common C-alpha positions in its deposited assembly, >=80% common visibility, independent distance measurements and unchanged gain/loss boundaries. Separately test eligibility with every backbone row observed.')
        freezer(path,value)
    with patch.object(census,'OUT',OUT),patch.multiple(measured,NAME=OBS,EXP=target,OUT=ROOT/'review'/OBS,freeze=register_geometry):
        measured.run()


if __name__=='__main__':run()
