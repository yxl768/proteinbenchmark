"""Recheck nutrient-processing enzymes whose public pair was outside the initial species/name list."""
from unittest.mock import patch

from conformation_grounding.io import ROOT, sha256
from evaluation import strict_food_lipases_20261122 as screen


NAME='strict_sugar_siblings_20261122'
EXP,OUT,RES=(ROOT/f/NAME for f in ('experiments','review','resources'))
SEEDS={'1QW8':'Q9XBQ3','3GNP':'Q8L7J2','3VSU':'A2ICH1','4O8O':'Q76BV4',
       '4WVB':'Q5SJN0','5IFT':'A2QAN3','3T2D':'B1YAL1'}
SOURCE='Natural carbohydrate hydrolases and a central carbon-metabolism enzyme identified in the two published pair audits'


def run():
    register=screen.census.register
    def nominate(folder,origin,settings):
        parents=['strict_cazyme_pairs_20261122','strict_d3pm_archive_20261122']
        settings=dict(settings,implementation=sha256(__file__),enumeration_code=sha256(screen.__file__),
            authors_lists={p:sha256(ROOT/'review'/p/'author_pairs.jsonl') for p in parents},
            selection='Use all sibling deposits of the seven named carbohydrate-processing enzymes. This separate nomination expands the former organism/annotation list and includes rice beta-glucosidase and Thermus GH63 hydrolase identified by the original deposited structure titles. Keep all previously unregistered author-chain/CCD combinations, equal full deposited constructs, all project-wide family exclusions and frozen local completeness, assembly, aperture, volume and sensitivity criteria. Source annotations only establish which enzymes to check.')
        return register(folder,origin,settings)
    with patch.multiple(screen,NAME=NAME,EXP=EXP,OUT=OUT,RES=RES,SEEDS=SEEDS,SOURCE=SOURCE),patch.object(screen.census,'register',nominate):
        screen.run()


if __name__=='__main__':run()
