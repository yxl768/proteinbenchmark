"""Decode the two long-text categories in the pinned source before frozen selection."""
from collections import Counter
from unittest.mock import patch

from conformation_grounding.io import sha256
from evaluation import strict_motion_search_20261120 as study
from evaluation.pocket_family_blind_20261115 import freeze


def main():
    bank = study.base.bank
    parse_layout = bank.source.run
    protocol = study.EXP / 'selection_protocol.json'
    assert sha256(study.__file__) == study.load(protocol)['selection_code_sha256']
    freeze(study.EXP / 'source_reader_amendment.json', {
        'scope': 'Decode buffer-backed Unicode categories for sequence and sequence_apo, using the bytes at the recorded offsets. All codes, row order, filters, ranking and geometric criteria use the frozen implementation.',
        'selection_protocol_sha256': sha256(protocol),
        'frozen_selector_sha256': sha256(study.__file__),
        'source_parser_sha256': sha256(bank.source.__file__),
        'column_reader_sha256': sha256(bank.__file__),
        'adapter_sha256': sha256(__file__),
    })

    def read_long_sequence_text():
        path, blocks, axes = parse_layout()
        columns = axes[0].args[1]['data'].state[4]
        decoded = Counter()
        seen = set()
        with path.open('rb') as stream:
            for block in blocks:
                data, placement = block.args[:2]
                indices = range(*placement.args) if placement.kind == 'builtins.slice' else bank.numeric(placement, path)
                targets = {columns[i] for i in indices} & {'sequence', 'sequence_apo'}
                if not targets:
                    continue
                assert len(targets) == 1 and data.kind.endswith('NDArrayBacked')
                column, = targets
                seen.add(column)
                categories = data.state[0].state['categories'].args[1]['data']
                if categories.kind.endswith('NDArrayBacked'):
                    categories = categories.state[1]
                levels = categories.state[4]
                for i, value in enumerate(levels):
                    if isinstance(value, str):
                        continue
                    assert isinstance(value, bank.source.Buffer) and value.size > 144
                    stream.seek(value.offset)
                    raw = stream.read(value.size)
                    assert len(raw) == value.size
                    levels[i] = raw.decode('utf8')
                    decoded[column] += 1
        assert seen == {'sequence', 'sequence_apo'} and sum(decoded.values()) > 0
        freeze(study.EXP / 'source_reader_receipt.json', {
            'unicode_categories_decoded': dict(decoded),
            'source_archive_sha256': study.load(protocol)['source']['sha256'],
            'reader_sha256': sha256(__file__),
        })
        return path, blocks, axes

    with patch.object(bank.source, 'run', read_long_sequence_text):
        study.select()


if __name__ == '__main__':
    main()
