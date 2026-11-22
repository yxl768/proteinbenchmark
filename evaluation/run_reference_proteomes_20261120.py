"""Replay the previously validated lossless CryptoBank string reader for this cohort."""
import ast
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from conformation_grounding.io import load,sha256
from evaluation import strict_reference_proteomes_20261120 as study
from evaluation import strict_motion_source_reader_20261120 as reader
from evaluation.pocket_family_blind_20261115 import freeze


def main():
    protocol=study.EXP/'selection_protocol.json'
    assert load(protocol)['discovery_script_sha256']==sha256(study.__file__)
    tree=ast.parse(Path(reader.__file__).read_text())
    function,=[f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef) and f.name=='read_long_sequence_text']
    bank=study.base.bank
    ns=dict(bank=bank,parse_layout=bank.source.run,Counter=Counter,freeze=freeze,sha256=sha256,study=study,
        protocol=protocol,__file__=reader.__file__)
    exec(compile(ast.Module(body=[function],type_ignores=[]),reader.__file__,'exec'),ns)
    freeze(study.EXP/'source_reader_amendment.json',dict(change='Use the existing checked UTF-8 category reader. All scientific filters and ordering retain their frozen implementation.',
        original_reader_sha256=sha256(reader.__file__),selector_sha256=sha256(study.__file__),implementation_sha256=sha256(__file__)))
    with patch.object(bank.source,'run',ns['read_long_sequence_text']):study.run()


if __name__=='__main__':main()
