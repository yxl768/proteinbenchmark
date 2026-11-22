"""Explicitly reviewed joint-ligand sites, separate from unsupported shorthand entries."""
from collections import Counter
import numpy as np
from conformation_grounding.io import ROOT, dump, load, sha256, write_jsonl
from evaluation.crossfamily_pockets_20261110 import examine

EXP = ROOT / 'experiments/remaining_tasks_20261113'
OUT = ROOT / 'review/remaining_tasks_20261113/multiligand_pockets'


def main():
    sites = [dict(apo='1TVQ', ligand='CHD,CHD', count=2, source='https://doi.org/10.1021/bi0489661',
                  rationale='The primary paper places two cholates together in the interior cavity of chicken Lb-FABP.'),
             dict(apo='1KX9', ligand='BDD,BDD,BDD', count=3, source='https://doi.org/10.1073/pnas.0836654100',
                  rationale='The primary paper describes one enlarged moth CSP cavity occupied by three bromo-dodecanol molecules.')]
    protocol = dict(date='2026-11-13', sites=sites,
        prior_unresolved_annotations=['2xCHD', '3xBDD'],
        review='Project AI literature/site review authorized by user; zero project-human signatures. Both multiplicities fixed from the original papers before measuring this joint-site geometry.',
        rule='Retain every full-occupancy ligand instance of the specified chemical component whose nearest heavy atom to the pre-existing author-table target chain is <=4 A. Require exactly the literature multiplicity, all unique atom identities and all complete ligand heavy atoms. Union of all such instances defines the reference center and endpoints; do not choose an individual ligand or protein copy after measurements.',
        fixed_original_protocol_sha256=sha256(ROOT / 'experiments/remaining_tasks_20261110/crossfamily_pocket_protocol.json'),
        scope='Only compound site annotation is resolved. Sequence, local completeness, geometric aperture, 6 A ROI, probe/grid/assembly/alignment sensitivity and every strict threshold are unchanged. Results remain a separate extension; no overwrite of the first screen.')
    path = EXP / 'multiligand_pocket_protocol.json'
    if path.exists(): assert load(path) == protocol
    else: dump(path, protocol)
    specs = {r['apo']: r for r in load(ROOT / 'resources/remaining_tasks_20261110/pocket_source_metadata.json')}
    rng = np.random.default_rng(20261110); points = rng.uniform(-6, 6, (70000, 3))
    mc = points[(points * points).sum(1) <= 36][:32768]
    rows = []; measures = []
    for site in sites:
        spec = dict(specs[site['apo']], ligand=site['ligand'])
        row, values = examine(spec, mc)
        row['joint_site_review'] = site; row['project_human_signatures'] = 0
        rows.append(row); measures.extend(values)
        write_jsonl(OUT / 'cases.jsonl', rows); write_jsonl(OUT / 'sensitivity.jsonl', measures)
        print(spec['apo'], row['classification'], row.get('reason'), row.get('checks'), flush=True)
    summary = dict(candidates=len(rows), strict_labels=sum(r['classification'] != 'evidence_insufficient' for r in rows),
        conditions=len(measures), reasons=dict(Counter(r.get('reason', 'measured') for r in rows)), protocol_sha256=sha256(path))
    dump(OUT / 'summary.json', summary); print(summary, flush=True)


if __name__ == '__main__': main()
