"""Preserved-v1 numerical correction: exact sphere membership on its integer lattice."""
import argparse
import inspect
import hashlib
from evaluation import fixed_roi_tool_20261120 as base

NAME = 'fixed_roi_tool_20261120_v2'
PARENT = base.OUT
base.EXP = base.ROOT / 'experiments' / NAME
base.OUT = base.ROOT / 'review' / NAME


def corrected_grid():
    source = inspect.getsource(base.grid_metrics)
    old = 'inside[start:stop] = np.square(points - center).sum(axis=1) <= radius ** 2'
    new = 'inside[start:stop] = np.square(indices + lower).sum(axis=1) <= int(round(radius / spacing)) ** 2'
    assert source.count(old) == 1
    source = source.replace(old, new)
    namespace = dict(base.__dict__)
    exec(compile(source, '<exact integer-lattice sphere membership>', 'exec'), namespace)
    return namespace['grid_metrics'], hashlib.sha256(source.encode()).hexdigest()


def main(step):
    function, source_sha = corrected_grid()
    amendment = dict(
        wrapper_sha256=base.sha(__file__), derived_grid_sha256=source_sha,
        parent_protocol_sha256=base.sha(base.ROOT / 'experiments/fixed_roi_tool_20261120/protocol.json'),
        parent_answers_sha256=base.sha(PARENT / 'answers.jsonl'),
        parent_score_sha256=base.sha(PARENT / 'scored_summary.json'),
        correction='Evaluate sphere membership as integer squared lattice offsets<=144. With0.5Aspacing and6Aradius this is algebraically identical to the stated Euclidean sphere, and avoids world-coordinate cancellation at exact boundary voxels. Atom obstacles, alignment, query rounding, input strings, cases and scoring criteria are unchanged.',
        trigger='V1passed36/36within the frozen numeric tolerances, but only1/6full-atom SE3pairs were numerically exact. Maximum absolute volume discrepancy against the original gold was1A3. Both the v1answers and the failed exact invariance audit remain preserved.',
        timing='Technical correction declared after v1scoring and its numerical audit, before any v2answer. No sample exclusion, response selection or LLM rerun.')
    if step == 'freeze':
        protocol = base.load(base.ROOT / 'experiments/fixed_roi_tool_20261120/protocol.json')
        protocol['numerical_amendment'] = amendment
        protocol['freeze_timing'] = amendment['timing']
        base.save(base.EXP / 'protocol.json', protocol, immutable=True)
        print('INTEGER_LATTICE_AMENDMENT_FROZEN', flush=True)
        return
    protocol = base.verify()
    assert protocol['numerical_amendment'] == amendment
    base.grid_metrics = function
    if step == 'run':
        base.run()
        runtime = base.load(base.OUT / 'runtime.json')
        runtime['numerical_amendment'] = amendment
        base.save(base.OUT / 'runtime.json', runtime)
    else:
        base.score()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['freeze', 'run', 'score'])
    main(parser.parse_args().step)
