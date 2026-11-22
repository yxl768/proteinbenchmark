"""Four additional literature-linked benign pocket candidates; unchanged strict criteria."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from conformation_grounding.io import ROOT, dump, load, fetch, sha256, write_jsonl
from evaluation.crossfamily_pockets_20261110 import examine, RAW

PANEL = ['1TVQ', '1KX9', '6YPK', '3FVJ']
EXP = ROOT / 'experiments/remaining_tasks_20261113'
OUT = ROOT / 'review/remaining_tasks_20261113/pocket_extension'


def main():
    protocol = dict(date='2026-11-13', panel=PANEL,
        source='Existing PocketMiner author table, commit 187062df3c94127e991669768009141a08fd5d8b; added chicken FABP, moth CSP, human CK2 and pig pancreatic PLA2.',
        primary_sources=['https://www.rcsb.org/structure/' + i for i in PANEL],
        old_protocol_sha256=sha256(ROOT / 'experiments/remaining_tasks_20261110/crossfamily_pocket_protocol.json'),
        scope='Candidate extension before geometry or model answers. Same exact chemical sequence, unique ligand, local completeness, ROI, aperture, volume, endpoint, assembly and sensitivity rules as Nov10. No relaxed threshold and no generic apo/closed assumption.',
        interpretation='CK2 and pig PLA2 candidate entries also contain ligands; the source table apo key denotes a paired reference, not guaranteed ligand absence. All nonpolymer atoms are removed for both geometric readouts.',
        expected='All candidates retained with explicit pass/fail reasons; no requirement that a positive example must emerge.')
    path = EXP / 'pocket_extension_protocol.json'
    if path.exists(): assert load(path) == protocol
    else: dump(path, protocol)
    specs = [r for r in load(ROOT / 'resources/remaining_tasks_20261110/pocket_source_metadata.json') if r['apo'] in PANEL]
    assert len(specs) == 4
    ids = sorted({r[k] for r in specs for k in ('apo', 'holo')})
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: fetch('https://files.rcsb.org/download/' + i + '.cif', RAW / (i + '.cif')), ids))
    rng = np.random.default_rng(20261110); points = rng.uniform(-6, 6, (70000, 3))
    mc = points[(points * points).sum(1) <= 36][:32768]
    rows = []; measures = []
    for spec in specs:
        row, values = examine(spec, mc); rows.append(row); measures.extend(values)
        write_jsonl(OUT / 'cases.jsonl', rows); write_jsonl(OUT / 'sensitivity.jsonl', measures)
        print(spec['apo'], row['classification'], row.get('reason'), row.get('checks'), flush=True)
    summary = dict(candidates=len(rows), strict_labels=sum(r['classification'] != 'evidence_insufficient' for r in rows),
        conditions=len(measures), reasons=dict(Counter(r.get('reason', 'measured') for r in rows)),
        protocol_sha256=sha256(path), old_panel_unchanged=True)
    dump(OUT / 'summary.json', summary); print(summary, flush=True)


if __name__ == '__main__': main()
