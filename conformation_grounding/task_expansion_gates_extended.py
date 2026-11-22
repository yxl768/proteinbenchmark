"""Transparent second literature panel, frozen before additional geometry.

The first panel and its all-stable CYP3A4 results remain archived. This extends
coverage with every structure in the 2006 primary crystallographic study, using
the current 2V0M replacement for obsolete 2J0C. No existing result is dropped.
"""
import argparse
import copy
from pathlib import Path
from . import task_expansion_gates as gate
from .io import ROOT,dump,sha256,stamp

OUT=ROOT/'review/release_completion_20261025/task_expansion/gates_v2'


def run(out=OUT):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'results.lock.json').exists():raise ValueError('completed_output_immutable')
    sources=copy.deepcopy(gate.SOURCES)
    cyp=next(s for s in sources if s['protein']=='CYP3A4')
    cyp['pdbs']=['1TQN','1W0E','1W0F','1W0G','2J0D','2V0M']
    cyp['additional_structure_citation_doi']='10.1073/pnas.0603236103'
    cyp['additional_primary_urls']=['https://www.rcsb.org/structure/2J0D','https://www.rcsb.org/structure/2V0M']
    cyp['structure_panel_basis']='Original 2014 starting structure and all current structures from Science2004 plus PNAS2006; all15 unordered combinations. 2V0M supersedes2J0C, never count both.'
    cyp['panel_amendment']={'created_at_utc':stamp(),'builder_path':Path(__file__).relative_to(ROOT).as_posix(),
        'builder_sha256':sha256(Path(__file__)),
        'reason':'The first2004 panel yielded only stable CA gate proxies; add the complete2006 literature panel with reported distinct conformations. This is transparent exploratory dataset construction, not an unseen confirmatory selection.',
        'retention':'All prior stable and excluded candidates retained in expanded panel; no selection based on model scores.'}
    dump(out/'amendment.json',cyp['panel_amendment'])
    gate.SOURCES=sources
    gate.run(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);run(parser.parse_args().out)
