"""Replay the high-resolution whole-assembly screen in additional model animals."""
from conformation_grounding.io import ROOT, load, sha256
from evaluation import native_complete_deposits_20261120 as screen
from evaluation.pocket_family_blind_20261115 import freeze

NAME = 'native_reference_animals_20261121'
TAXA = {10090:'Mus musculus', 10116:'Rattus norvegicus', 9823:'Sus scrofa',
        9031:'Gallus gallus', 7955:'Danio rerio', 9986:'Oryctolagus cuniculus',
        7227:'Drosophila melanogaster', 6239:'Caenorhabditis elegans'}


def run():
    original = screen.EXP / 'protocol.json'
    previous = load(original)
    assert sha256(screen.__file__) == previous['implementation_sha256']
    screen.EXP, screen.OUT, screen.RES = (ROOT / d / NAME for d in ('experiments','review','resources'))
    freeze(screen.EXP/'source_registration.json', dict(taxa={str(k):v for k,v in TAXA.items()},
        previous_protocol_sha256=sha256(original), implementation_sha256=sha256(__file__),
        selection='Extend the original 2.0 A census of fully modeled two-protein deposits to eight common animal model species. Query all eight names and verify every partner taxon by exact NCBI ID. Preserve exact canonical and chemical constructs in both partners, full biological assembly, original 7/9 A margin and official input-size checks. The source stratum and original 12-deposit hash cap precede geometry. Deduplicate physical pairs across all earlier native screens. Review both partners against the previous native panels, including subsequent yeast four-chain cases, before accepting a new family.'))
    screen.TAXA = set(TAXA)
    screen.ORGANISMS = list(TAXA.values())
    screen.run()


if __name__ == '__main__':
    run()
