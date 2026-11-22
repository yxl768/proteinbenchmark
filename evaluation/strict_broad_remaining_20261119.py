"""Finish the remaining accession stratum of the broader strict-pocket source."""
import argparse
from conformation_grounding.io import ROOT
from evaluation import strict_broad_taxa_20261119 as run

NAME='strict_broad_remaining_20261119'
run.EXP,run.OUT,run.RES=[ROOT/d/NAME for d in ['experiments','review','resources']]
run.ADDITIONAL_PRIOR=[ROOT/'experiments/strict_broad_taxa_20261119/source_sample.json']
run.MAX_ACCESSIONS=256

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['select','prepare','screen']);a=p.parse_args()
    {'select':run.select,'prepare':run.prepare,'screen':run.screen}[a.step]()
