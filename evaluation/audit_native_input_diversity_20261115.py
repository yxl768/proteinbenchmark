"""Audit prompt/input repetition without changing frozen requests or scores."""
import argparse
import json
from pathlib import Path

from conformation_grounding.io import ROOT, dump, read_jsonl, sha256
from evaluation.score_new_experiments_20261115 import read_archive


def main(archive, expected_sha, output):
    exp = ROOT / 'experiments/evolllama_native_20261115'
    req = read_jsonl(exp / 'requests.jsonl')
    lock = json.loads((exp / 'packet.lock.json').read_text())
    assert sha256(exp / 'requests.jsonl') == lock['files']['requests.jsonl']
    data = read_archive(archive, expected_sha)
    raw = [r for n, r in data.items()
           if n.startswith('native_evolllama_20261115/qa_results_v2/') and '/responses/' in n]
    assert len(raw) == len(req) == 72
    assert {r['request_id'] for r in raw} == {r['request_id'] for r in req}
    checks = {}
    for condition in dict.fromkeys(r['condition'] for r in req):
        qs = [r for r in req if r['condition'] == condition]
        rs = [r for r in raw if r['condition'] == condition]
        checks[condition] = dict(actual_generations=len(rs),
            unique_prompt_sha256=len({r['prompt_sha256'] for r in qs}),
            unique_input_embedding_sha256=len({r['input_embeddings_sha256'] for r in rs}),
            unique_raw_text=len({r['raw_response'] for r in rs}))
    sequence = next(r for r in req if r['condition'] == 'sequence')
    payload = json.loads(sequence['prompt'].split('Data: ', 1)[1])
    assert checks['sequence']['unique_prompt_sha256'] == checks['sequence']['unique_input_embedding_sha256'] == 1
    assert set(payload) == {'sequences'}
    assert all(v['unique_prompt_sha256'] == 9 for k, v in checks.items() if k != 'sequence')
    result = dict(requests_sha256=sha256(exp / 'requests.jsonl'), archive_sha256=expected_sha,
        script_sha256=sha256(__file__), actual_generations=72, conditions=checks,
        sequence_data_fields=list(payload), sequence_query_groups_present=False,
        interpretation='The nine sequence-control executions are real, but have one identical prompt/input embedding and omit per-question query residue groups. They are repeated insufficient-evidence controls, not nine matched question-specific sequence ablations. Preserve frozen scores; a separately frozen matched-query sequence control remains outstanding. Other seven conditions have nine distinct prompts each; repeated model text does not imply identical inputs.')
    dump(output, result)
    print(json.dumps(dict(actual_generations=72, sequence_unique_prompts=1,
                         matched_query_sequence_ablation_complete=False)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('archive', type=Path)
    p.add_argument('--sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    main(a.archive, a.sha256, a.output)
