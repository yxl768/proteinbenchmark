"""Verify the internal fixed-tool capsule and optionally recompute in a new directory."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--recompute', action='store_true')
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    root = args.bundle_root.resolve()
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))['files']
    for name, record in manifest.items():
        pp = PurePosixPath(name)
        assert not pp.is_absolute() and '..' not in pp.parts
        path = root / name
        assert path.resolve().is_relative_to(root)
        assert path.stat().st_size == record['bytes'] and sha(path) == record['sha256'], name
    receipt = dict(files_verified=len(manifest), hashes_passed=True, recomputed=False)
    if args.recompute:
        # Keep the newly created replay directory for inspection; never delete user data.
        stage = Path(tempfile.mkdtemp(prefix='pb_fixed_roi_replay_20261120_')).resolve()
        assert stage.parent == Path(tempfile.gettempdir()).resolve()
        for name in manifest:
            if name.startswith('review/fixed_roi_tool_20261120_v2/'):
                continue
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, target)
        entry = "from evaluation.fixed_roi_tool_20261120_v2 import main; main('run')"
        completed = subprocess.run([sys.executable, '-u', '-c', entry],
            cwd=stage, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
        (stage / 'replay_run.log').write_text(completed.stdout, encoding='utf-8')
        print(completed.stdout, end='', flush=True)
        def answers(base):
            return {r['request_id']: r for r in map(json.loads, (base / 'review/fixed_roi_tool_20261120_v2/answers.jsonl').read_text(encoding='utf-8').splitlines())}
        expected, actual = answers(root), answers(stage)
        assert actual.keys() == expected.keys() and len(actual) == 36
        semantic = all(json.loads(actual[k]['raw_response']) == json.loads(expected[k]['raw_response']) for k in actual)
        # Grade in memory through the hash-verified, unchanged criterion API.
        # Do not depend on a second interpreter's summary-file side effect.
        sys.path.insert(0, str(stage))
        scorer = importlib.import_module('evaluation.fixed_roi_tool_20261120')
        assert Path(scorer.__file__).resolve().is_relative_to(stage)
        protocol = json.loads((stage / 'experiments/fixed_roi_tool_20261120_v2/protocol.json').read_text(encoding='utf-8'))
        gold_path = stage / 'experiments/fixed_roi_blind_qa_20261119/targets_private.jsonl'
        assert sha(gold_path) == protocol['private_gold_sha256']
        grade, criterion_sha = scorer.frozen_criterion(protocol)
        gold = {r['request_id']: r['expected'] for r in map(json.loads, gold_path.read_text(encoding='utf-8').splitlines())}
        assert actual.keys() == gold.keys()
        graded = {rid: grade(row['raw_response'], gold[rid]) for rid, row in actual.items()}
        assert semantic and sum(row['complete_correct'] for row in graded.values()) == 36
        (stage / 'replayed_scores.json').write_text(json.dumps(graded, indent=2) + '\n', encoding='utf-8')
        receipt.update(recomputed=True, complete_correct=36, exact_numeric_answers_replayed=36,
                       requests=36, independent_families=6, stage=str(stage), language_model_calls=0,
                       frozen_criterion_AST_sha256=criterion_sha)
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
