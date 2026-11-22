"""Evaluate author-nominated sites in previously unsearched enzyme source species."""
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT, dump, load, sha256
from evaluation import strict_ahoj_curated_20261121 as ahoj
from evaluation.pocket_family_blind_20261115 import freeze

NAME = 'strict_ahoj_enzyme_species_20261121'
EXP, OUT, RES = (ROOT / folder / NAME for folder in ('experiments', 'review', 'resources'))
ORGANISMS = (
    'Kluyveromyces lactis', 'Kluyveromyces marxianus', 'Schizosaccharomyces pombe',
    'Komagataella phaffii', 'Komagataella pastoris', 'Lactococcus lactis',
    'Streptococcus thermophilus', 'Lactobacillus helveticus', 'Lactiplantibacillus plantarum',
    'Moesziomyces antarcticus', 'Pseudozyma antarctica', 'Candida antarctica',
    'Thermomyces lanuginosus', 'Rhizomucor miehei', 'Geotrichum candidum',
    'Thermococcus kodakarensis', 'Thermococcus litoralis', 'Thermotoga neapolitana',
    'Thermotoga maritima', 'Thermus thermophilus', 'Pyrococcus furiosus',
    'Pyrococcus abyssi', 'Pyrococcus horikoshii', 'Saccharolobus solfataricus',
    'Sulfolobus solfataricus', 'Sulfolobus acidocaldarius', 'Archaeoglobus fulgidus',
    'Haloferax volcanii', 'Halobacterium salinarum', 'Phaeodactylum tricornutum',
)
ANNOTATION = ahoj.plants.METABOLISM + r'|lipase|esterase|transferase|aldolase|kinase|amylase|cellulase|xylanase|binding protein|phosphatase'


def run():
    pl = ahoj.pl
    prior_taxa = (pl.census.idx.parent.motion.TAXA | set(ahoj.plants.crop.CROPS)
                  | set(map(int, load(ahoj.plants.EXP/'source_taxa_and_entries.json')['taxa'])))
    freeze(EXP/'discovery_protocol.json', dict(organism_names=list(ORGANISMS), excluded_prior_taxa=sorted(prior_taxa),
        allowed_annotation=ANNOTATION, excluded_annotation=ahoj.plants.EXCLUDE,
        implementation_sha256=sha256(__file__), inherited_pipeline_sha256=sha256(ahoj.__file__),
        public_index_sha256=sha256(ahoj.INDEX), experimental_witness='https://www.rcsb.org/structure/5A71',
        predecessor_selections={n:sha256(ROOT/'experiments'/n/'source_sample.json') for n in (ahoj.NAME,'strict_ahoj_remainder_20261121')},
        scope='Restrict the published AHoJ-DB full-pocket list to separately nominated metabolic enzymes and substrate-binding proteins from named food, environmental or laboratory species and strain descendants. Exclude previously tested NCBI taxa. Check original coordinates, chemistry, site and domains with the previously frozen criteria. Retain every eligible reference and all admissible publicly mapped partner chains. No selection using model answers.'))
    taxa = {}
    entries = set()
    for row in pl.batches(pl.METADATA, ['entry_pdb_id','entry_source_taxonomy_ids','entry_source_organism_names']):
        ids = row['entry_source_taxonomy_ids'] or []
        names = row['entry_source_organism_names'] or []
        if len(ids) != 1 or len(names) != 1 or ids[0] in prior_taxa:
            continue
        if not any(re.match(re.escape(s) + r'(?:\b|$)', names[0], re.I) for s in ORGANISMS):
            continue
        taxa.setdefault(ids[0], set()).add(names[0])
        entries.add(row['entry_pdb_id'].upper())
    freeze(EXP/'source_taxa.json', dict(taxa={str(k):sorted(v) for k,v in sorted(taxa.items())}, entries=sorted(entries)))
    print('ENZYME_ARCHIVE', len(taxa), len(entries), flush=True)
    normal = pl.batches
    def batches(table, columns):
        return (r for r in normal(table, columns) if r['entry_pdb_id'].upper() in entries)
    with patch.multiple(ahoj, NAME=NAME, EXP=EXP, OUT=OUT, RES=RES, REGISTERED=__file__,
            CAP_REFERENCES=10**9, CAP_PER_ROLE=10**9,
            ORIGIN='AHoJ-DB full-pocket enzyme nominations from additional model and environmental species'), \
            patch.object(pl, 'batches', batches), patch.object(ahoj.plants,'METABOLISM',ANNOTATION), \
            patch.object(pl.census.idx.parent.motion,'TAXA',set(taxa)):
        ahoj.run()
    selected = load(OUT/'selection.json')
    assert selected['unselected_references'] == 0
    dump(OUT/'scope_summary.json', dict(taxa=len(taxa), archive_entries=len(entries), eligible_references=selected['selected_references'],
        preregistration_sha256=sha256(EXP/'discovery_protocol.json'), source_sha256=sha256(EXP/'source_taxa.json')))


if __name__ == '__main__':
    run()
