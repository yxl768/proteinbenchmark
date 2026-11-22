"""Exhaust the previously unsampled, ECOD-isolated reference-proteome pool."""
from collections import Counter
import ast
import inspect
from pathlib import Path
from unittest.mock import patch
from conformation_grounding.io import ROOT,load,dump,sha256
from evaluation import strict_reference_proteomes_20261120 as first
from evaluation import strict_motion_source_reader_20261120 as reader
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_reference_proteomes_remainder_20261120'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))


def main():
    src=inspect.getsource(first.run)
    body=src[src.index('    uids=accessions()'):src.index("    freeze(EXP/'source_sample.json',selected)")]
    namespace=dict(first.__dict__,plan=load(first.PREVIOUS/'selection_protocol.json'))
    code='def replay():\n'+body+'    return families,ordered,selected\n'
    exec(compile(code,'<unchanged eligible-pool and sampling code>','exec'),namespace)
    bank=first.base.bank
    original_protocol=first.EXP/'selection_protocol.json'
    assert load(original_protocol)['discovery_script_sha256']==sha256(first.__file__)
    helper,=[n for n in ast.walk(ast.parse(Path(reader.__file__).read_text())) if isinstance(n,ast.FunctionDef) and n.name=='read_long_sequence_text']
    ns=dict(bank=bank,parse_layout=bank.source.run,Counter=Counter,freeze=freeze,sha256=sha256,study=first,protocol=original_protocol,__file__=reader.__file__)
    exec(compile(ast.Module(body=[helper],type_ignores=[]),reader.__file__,'exec'),ns)
    with patch.object(bank.source,'run',ns['read_long_sequence_text']):families,order,selected=namespace['replay']()
    assert selected==load(first.EXP/'source_sample.json')
    used={r['physical_sampling_sha256'] for r in selected};sample=[r for g in order for r in families[g] if r['physical_sampling_sha256'] not in used]
    count=load(first.OUT/'selection.json')['eligible_unused_physical_pairs']
    assert len(sample)+len(used)==count and len({tuple(sorted((r['apo'],r['holo']))) for r in sample})==len(sample)
    freeze(EXP/'selection_protocol.json',dict(load(original_protocol),selection='Replay the unchanged full source/ECOD pool against the stored source hashes. Process all remaining unseen physical pairs from all eligible reviewed-proteome families after exact replay of the first sample. Same fixed thresholds; zero selection by geometric or model results.',
        source_protocol_sha256=sha256(original_protocol),previous_sample_sha256=sha256(first.EXP/'source_sample.json'),remaining_code_sha256=sha256(__file__)))
    for n in ('exclusion_registry.json','excluded_sequences.fasta','excluded_ECOD_H.json'):
        dst=EXP/n
        if dst.exists():assert sha256(dst)==sha256(first.EXP/n)
        else:dst.write_bytes((first.EXP/n).read_bytes())
    freeze(EXP/'source_sample.json',sample)
    dump(OUT/'selection.json',dict(previous=len(selected),all_eligible_pairs=count,all_unseen_pairs=len(sample),unsampled_after_remainder=0,
        source_ECOD_sets=len(families),remaining_accessions=len({r['uniprot_id'] for r in sample})))
    print('REMAINDER',len(sample),flush=True)
    first.parent.EXP=first.base.EXP=EXP;first.parent.OUT=first.base.OUT=OUT;first.parent.RES=first.base.RES=RES
    first.base.fetch_entries=lambda batch:first.api.entries(RES/'metadata',batch)
    first.parent.metadata();first.base.qualify_and_measure()
    print(load(OUT/'summary.json'))


if __name__=='__main__':main()
