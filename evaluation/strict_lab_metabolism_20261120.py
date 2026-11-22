"""Extend the frozen all-atom pocket screen to laboratory-strain metabolic proteins."""
import ast
from collections import Counter
import csv
import inspect
from io import StringIO
from pathlib import Path
import re
from unittest.mock import patch

import requests
from conformation_grounding.io import ROOT, load, dump, read_jsonl, sha256
from evaluation import strict_motion_source_reader_20261120 as reader
from evaluation import strict_reference_proteomes_20261120 as previous
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_lab_metabolism_20261120'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
TAXA=(83333,511145,224308)
NAMES=r'glucose|glucosid|glucos(e|a)mine|glucokinase|gluconate|galactos|fructos|maltos|maltodextrin|arabinose|xylose|xylulose|mannose|mannitol|trehalose|sucrose|lactose|ribose|ribulose|glycerol|glycerate|pyruvate|citrate|fumarate|malate|succinate|aspartate|asparagine|glutamate|glutamine|leucine|isoleucine|valine|threonine|serine|tryptophan|phenylalanine|tyrosine|methionine|lysine|arginine|histidine|alanine|proline|cysteine|glycine|shikimate|chorismate'
EXCLUDE=r'toxin|virulence|viral|virus|antibiotic|resistance|bacteriocin|secretion system|pathogenic'
COHORTS=('strict_family_search_20261120','strict_promise_20261120','strict_motion_search_20261120','strict_motion_remainder_20261120',
         'strict_cryptobench_full_20261120','strict_published_reference_siblings_20261120','strict_reference_proteomes_20261120',
         'strict_reference_proteomes_remainder_20261120')


def metabolic_accessions():
    admitted=set(); counts={}
    for tax in TAXA:
        path=RES/'taxonomy'/f'{tax}.tsv'
        provenance=path.with_suffix('.source.json')
        if not path.exists():
            url='https://rest.uniprot.org/uniprotkb/stream'
            params={'query':f'(organism_id:{tax}) AND (reviewed:true)','format':'tsv','fields':'accession,organism_id,protein_name'}
            last=None
            for i in range(4):
                try:
                    with requests.Session() as session:
                        session.trust_env=i%2==0
                        r=session.get(url,params=params,timeout=(10,70))
                        r.raise_for_status(); content=r.content
                        assert content.startswith(b'Entry\tOrganism (ID)\tProtein names')
                    break
                except (requests.RequestException,AssertionError) as e:last=e
            else: raise RuntimeError(f'Incomplete UniProt export for {tax}') from last
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(content)
            freeze(provenance,dict(url=url,parameters=params,sha256=sha256(path),release=r.headers.get('X-UniProt-Release')))
        assert sha256(path)==load(provenance)['sha256']
        records=list(csv.DictReader(StringIO(path.read_text(encoding='utf8')),delimiter='\t'))
        selected={r['Entry'] for r in records if re.search(NAMES,r['Protein names'],re.I) and not re.search(EXCLUDE,r['Protein names'],re.I)}
        assert records and all(int(r['Organism (ID)'])==tax for r in records)
        admitted.update(selected)
        counts[str(tax)]=dict(reviewed=len(records),eligible_by_name=len(selected),sha256=sha256(path))
    return admitted,counts


def eligible_source(allowed,seen,registry):
    # Execute the exact prior row, ligand, resolution, sequence and ECOD filters.
    original=inspect.getsource(previous.run)
    body=original[original.index('    exposure=set(reg'):original.index('    ordered=sorted(families')]
    program='def select(uids,seen,reg):\n'+body+'    return n,int(mask.sum()),len(specs),families,exclusions\n'
    ns=dict(previous.__dict__,EXP=EXP)
    exec(compile(program,'<previous CryptoBank eligibility function>','exec'),ns)
    bank=previous.base.bank
    tree=ast.parse(Path(reader.__file__).read_text(encoding='utf8'))
    definition,=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='read_long_sequence_text']
    local=dict(bank=bank,parse_layout=bank.source.run,Counter=Counter,freeze=freeze,sha256=sha256,
               study=__import__(__name__,fromlist=['EXP']),protocol=EXP/'selection_protocol.json',__file__=reader.__file__)
    exec(compile(ast.Module(body=[definition],type_ignores=[]),reader.__file__,'exec'),local)
    with patch.object(bank.source,'run',local['read_long_sequence_text']):
        return ns['select'](allowed,seen,registry)


def run():
    previous_protocol=previous.PREVIOUS/'selection_protocol.json'
    parent=load(previous_protocol)
    already=[ROOT/'experiments'/c/'source_sample.json' for c in COHORTS]
    freeze(EXP/'selection_protocol.json',dict(parent,source=load(previous.base.bank.source.RES/'data_receipt.json'),
        source_protocol_sha256=sha256(previous_protocol),source_filter_sha256=sha256(previous.__file__),reader_sha256=sha256(reader.__file__),
        laboratory_taxa=list(TAXA),reviewed_name_include=NAMES,reviewed_name_exclude=EXCLUDE,
        source_pair_exclusions={p.relative_to(ROOT).as_posix():sha256(p) for p in already},
        selection='Reviewed proteins of E. coli K-12, its MG1655 derivative, and B. subtilis 168 restricted to named central carbon and amino acid metabolism. Retain the registered 0.5–20 A local motion range, both resolutions <=2.5 A, equal full sequence and exact accession. Use one source specification per physical pair, selected by source motion then SHA. Process all eligible ECOD-isolated pairs. Preserve strict chemistry, full local atoms, gate/volume/reachability and family criteria.',
        discovery_code_sha256=sha256(__file__)))
    for n in ('exclusion_registry.json','excluded_sequences.fasta','excluded_ECOD_H.json'):
        p=EXP/n
        if p.exists(): assert sha256(p)==sha256(previous.PREVIOUS/n)
        else: p.write_bytes((previous.PREVIOUS/n).read_bytes())
    if not (EXP/'source_sample.json').exists():
        uids,taxonomy=metabolic_accessions()
        seen=set()
        for p,h in parent['geometry_exclusions'].items():
            assert sha256(ROOT/p)==h
            for r in read_jsonl(ROOT/p):
                seen.add(tuple(sorted(r['candidate'][s] for s in ('apo','holo'))))
        for p in already:
            for r in load(p): seen.add(tuple(sorted(r[s] for s in ('apo','holo'))))
        n,matched,nspec,families,excluded=eligible_source(uids,seen,load(EXP/'exclusion_registry.json'))
        sample=[dict(r,cohort='lab_metabolism_CryptoBank') for group in sorted(families) for r in families[group]]
        assert len(sample)==len({tuple(sorted((r['apo'],r['holo']))) for r in sample})
        freeze(EXP/'source_sample.json',sample)
        dump(OUT/'selection.json',dict(source_rows=n,reviewed_accessions_admitted=len(uids),matched_rows=matched,unused_source_specs=nspec,
            eligible_unused_physical_pairs=len(sample),selected_specs=len(sample),distinct_ECOD_sets=len(families),
            previously_examined_pairs_excluded=len(seen),exclusions=dict(excluded),taxonomy=taxonomy,unsampled_after_selection=0))
    print('LAB_SOURCE',load(OUT/'selection.json'),flush=True)
    base=previous.base
    previous.parent.EXP=base.EXP=EXP;previous.parent.OUT=base.OUT=OUT;previous.parent.RES=base.RES=RES
    base.fetch_entries=lambda batch:previous.api.entries(RES/'metadata',batch)
    previous.parent.metadata()
    base.qualify_and_measure()
    print('LAB_GEOMETRY',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
