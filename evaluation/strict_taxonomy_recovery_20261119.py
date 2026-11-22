"""Recover a metadata serialization error without changing frozen source selection."""
import inspect
import json
from conformation_grounding.io import ROOT,load,dump,sha256
from evaluation import strict_broad_taxa_20261119 as original
from evaluation import strict_unselected_final_20261119 as final
from evaluation.md_reaudit_pockets_20261114 import digest
from evaluation.pocket_family_blind_20261115 import freeze


def main():
    text=inspect.getsource(original.prepare)
    before="t={v['ncbi_taxonomy_id'] for v in e.get('rcsb_entity_source_organism') or []}"
    after="t={v['ncbi_taxonomy_id'] for v in e.get('rcsb_entity_source_organism') or [] if isinstance(v.get('ncbi_taxonomy_id'),int)}"
    assert text.count(before)==1
    amended=text.replace(before,after)
    entries=load(final.EXP/'original_entries.json')
    unknown=[dict(pdb=pdb,entity=e['rcsb_polymer_entity_container_identifiers']['entity_id'])
        for pdb,entry in entries.items() for e in entry.get('polymer_entities') or []
        if any(v.get('ncbi_taxonomy_id') is None for v in e.get('rcsb_entity_source_organism') or [])]
    freeze(final.EXP/'taxonomy_serialization_amendment.json',dict(
        reason="Original preparer stopped while sorting a set of int and None taxonomy identifiers; no candidate file or geometry labels had been generated for this cohort.",
        scope='Only discard null/noninteger identifiers from the taxonomy evidence set. Retain a candidate only when each queried protein still has at least one valid integer source taxonomy identifier and the same accession. Unknown taxonomy is not inferred or used as independence evidence. Whole sequence, family and all geometry guards are unchanged.',
        source_selection_sha256=sha256(final.EXP/'source_sample.json'),original_metadata_sha256=sha256(final.EXP/'original_entries.json'),
        original_prepare_source_sha256=digest(text),amended_prepare_source_sha256=digest(amended),
        implementation_sha256=sha256(__file__),affected_entity_records=unknown,original_error="TypeError: '<' not supported between instances of 'int' and 'NoneType'"))
    freeze(final.EXP/'taxonomy_amended_prepare_source.json',dict(source=amended))
    namespace=dict(original.__dict__,EXP=final.EXP,OUT=final.OUT,RES=final.RES)
    exec(compile(amended,'<explicit-null-taxonomy preparation recovery>','exec'),namespace)
    namespace['prepare']()
    dump(final.OUT/'taxonomy_recovery.json',dict(complete=True,affected_entity_records=len(unknown),geometry_thresholds_unchanged=True,
        original_selection_unchanged=sha256(final.EXP/'source_sample.json')==load(final.EXP/'taxonomy_serialization_amendment.json')['source_selection_sha256']))


if __name__=='__main__':main()
