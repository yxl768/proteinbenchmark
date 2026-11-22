"""Experimentally documented compatible-solute and trehalose carriers under the frozen assay."""
from unittest.mock import patch

from conformation_grounding.io import ROOT,load,sha256
from evaluation import strict_food_lipases_20261122 as base


NAME='strict_compatible_solutes_20261122'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
SEEDS={'3GYY':'E1VBK1','3L6H':'Q7DAU8','3PPO':'O32243','1EU8':'Q7LYW7',
       '1SW1':'O29280','2B4L':'P46922','3R6U':'Q45462','2Q88':'Q92WC8'}


def run():
    source='Published compatible-solute or trehalose carriers in food, soil, halophilic and thermophilic model organisms'
    register=base.census.register
    def preregister(folder,name,settings):
        return register(folder,name,dict(settings,cohort=sha256(__file__),enumerator=sha256(base.__file__),
            seed_depositions={k:'https://www.rcsb.org/structure/'+k for k in SEEDS},
            sources=['https://doi.org/10.1073/pnas.1112534108','https://doi.org/10.1371/journal.pone.0010361',
                     'https://doi.org/10.1074/jbc.M403540200','https://doi.org/10.1016/j.jmb.2007.09.071'],
            prospective_scope='Use every sibling deposit for the full set of eight nominated proteins, including previously unexamined taxa. Accept only the exact source and full construct of the nominated natural protein. Keep all the inherited protein family, atom, population and geometric thresholds. Author-designated open/closed and unliganded states only nominate inputs.'))
    with patch.multiple(base,NAME=NAME,EXP=EXP,OUT=OUT,RES=RES,SEEDS=SEEDS,SOURCE=source),patch.object(base.census,'register',preregister):base.run()
    print('COMPATIBLE_SOLUTE',load(OUT/'selection.json'),load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
