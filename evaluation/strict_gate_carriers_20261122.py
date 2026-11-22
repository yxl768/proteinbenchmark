"""Apply the frozen sibling screen to documented natural carrier and substrate-gate systems."""
from unittest.mock import patch

from conformation_grounding.io import ROOT, sha256
from evaluation import strict_food_lipases_20261122 as screen


NAME='strict_gate_carriers_20261122'
EXP, OUT, RES = (ROOT/d/NAME for d in ('experiments','review','resources'))
SEEDS={'1FK0':'P19656','1RZL':'Q0IQK9','1TUK':'P82900','1MID':'P07597','1BWO':'P24296',
       '2FLH':'A0A1S3THR8','2HKA':'P79345','1OOH':'O02372','3KDH':'O80992','3K3K':'O49686',
       '1ZHX':'P35844','2BLG':'P02754','1CTS':'P00889','2ONG':'Q40322','1N1B':'O81192','3G4D':'Q39761','3P5R':'Q41594'}
SOURCE='Natural plant, dietary and yeast ligand carriers, plant fragrance-biosynthetic enzymes and mammalian citrate synthase with deposited ligands or gate conformations'


def run():
    register=screen.census.register
    def preregister(folder,origin,settings):
        details=dict(settings,enumeration_implementation=sha256(screen.__file__),cohort_implementation=sha256(__file__),
            selection='For every registered plant carrier or biosynthetic enzyme, natural mammalian metabolite protein, Drosophila odorant carrier and yeast sterol carrier, enumerate all current structures containing its UniProt accession. Use the previously registered complete single-target chemical construct, matching source organism, <=2.5 A diffraction, all chain and ligand positions, ECOD H/CATH/Pfam and MMseqs isolation, deposited atom completeness and geometric rules. Include every previously unregistered directed chain/CCD combination, retaining complete exclusion records. Literature and functional annotations only nominate accessions. A source pair, an unliganded structure, or a historical family alone cannot count as a new positive.')
        return register(folder,origin,details)
    with patch.multiple(screen,NAME=NAME,EXP=EXP,OUT=OUT,RES=RES,SEEDS=SEEDS,SOURCE=SOURCE),patch.object(screen.census,'register',preregister):
        screen.run()


if __name__=='__main__':run()
