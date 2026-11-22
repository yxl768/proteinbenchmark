"""Verify functional entrypoints without requiring historical cleanup records."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path


def verify(root):
    directory = root / 'docs/organization'
    layout = json.loads((directory / 'layout.json').read_text(encoding='utf-8'))
    errors = []
    for link in layout['links']:
        entry, target = root / link['entry'], root / link['target']
        if not entry.is_dir() or entry.resolve() != target.resolve():
            errors.append('Incorrect directory link: ' + link['entry'])
    for entry in layout['cli_wrappers']:
        if not (root / (entry + '.py')).is_file():
            errors.append('Missing CLI entrypoint: ' + entry)
    for relative in layout.get('hidden_support_paths', []):
        path = root / relative
        if not path.exists() or not path.resolve().is_relative_to(root.resolve()):
            errors.append('Missing or external support storage: ' + relative)
        elif os.name == 'nt' and not (path.stat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN):
            errors.append('Support storage is not hidden: ' + relative)
    return {
        'passed': not errors,
        'links_checked': len(layout['links']),
        'cli_entrypoints_checked': len(layout['cli_wrappers']),
        'support_paths_checked': len(layout.get('hidden_support_paths', [])),
        'errors': errors,
    }


if __name__ == '__main__':
    result = verify(Path(__file__).resolve().parents[2])
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
