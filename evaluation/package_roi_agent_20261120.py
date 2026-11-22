"""Freeze a same-question agent comparison with a prompt-only, one-state geometry tool."""
import hashlib
import inspect
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation import fixed_roi_tool_20261120 as original
from evaluation.fixed_roi_tool_20261120_v2 import corrected_grid

NAME='roi_agent_20261120'
EXP,OUT=ROOT/'experiments'/NAME,ROOT/'review'/NAME
SOURCE=ROOT/'experiments/fixed_roi_blind_qa_20261119'


def main():
    requests=read_jsonl(SOURCE/'requests.jsonl')
    prior=load(SOURCE/'protocol.json')
    tool_plan=load(ROOT/'experiments/fixed_roi_tool_20261120_v2/protocol.json')
    score_plan=load(SOURCE/'scoring_plan.json')
    assert len(requests)==36 and len({r['group'] for r in requests})==6
    assert all(hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256'] for r in requests)
    grid=inspect.getsource(original.grid_metrics)
    old='inside[start:stop] = np.square(points - center).sum(axis=1) <= radius ** 2'
    corrected='inside[start:stop] = np.square(indices + lower).sum(axis=1) <= int(round(radius / spacing)) ** 2'
    grid=grid.replace(old,corrected)
    assert hashlib.sha256(grid.encode()).hexdigest()==corrected_grid()[1]==tool_plan['numerical_amendment']['derived_grid_sha256']
    kernel=EXP/'geometry_kernel.py'
    EXP.mkdir(exist_ok=True,parents=True)
    body='import json\nimport math\nRADII = '+repr(original.RADII)+'\n\n'+inspect.getsource(original.parse_atoms)+'\n'+grid
    if kernel.is_file():assert kernel.read_text('utf8')==body
    else:kernel.write_text(body,encoding='utf8',newline='\n')
    fixed=ROOT/'cluster/roi_single_state_tool_20261120.py'
    plan=dict(model=prior['model'],base_revision=prior['base_revision'],conditions=prior['conditions'],max_input_tokens=prior['max_input_tokens'],
        scientific_unit='Same six questions from six independent heldout families. All 36 original prompt strings, condition labels and IDs preserved. Added instruction enables model-initiated tools.',
        budget='Greedy CPU FP32, maximum256 new tokens per generation, 4 model turns/3 tool actions per request. Each accepted action names exactly one state. No tool routing from gold, silent answer repair or output-selected retries.',
        tool='Only the caller-selected state aperture, volume and reachable count are returned directly from its visible primary evidence. Identical original fixed-grid implementation, original missing-data handling. The model supplies its final answer, deltas and null decisions.',
        inference='Complete original atom tables are visible to the model on every turn. Do not crop, truncate or cache answers. Chunked prefill1024 and two numerical checks per family as in direct LLM.',
        scoring='Same locked eight-field criteria, six denominators, report tool selections, trajectories, input/output tokens, CPU time and malformed responses. Direct/fixed comparators already measured; follow-up designed after their results.',
        parent_requests_sha256=sha256(SOURCE/'requests.jsonl'),parent_protocol_sha256=sha256(SOURCE/'protocol.json'),
        scoring_plan_sha256=sha256(SOURCE/'scoring_plan.json'),tool_parent_sha256=sha256(ROOT/'experiments/fixed_roi_tool_20261120_v2/protocol.json'),
        scorer_sha256=score_plan['scorer_sha256'],private_gold_sha256=score_plan['private_gold_sha256'],
        tool_sha256=sha256(fixed),kernel_sha256=sha256(kernel),runner_sha256=sha256(ROOT/'cluster/roi_agent_worker_20261120.py'))
    freeze(EXP/'plan.json',plan)
    units=[dict(unit='family'+str(i),name='pb_roi20_f'+str(i),shard=i,runner='worker.py',
        python='proteinvlm_smoke/.venv/bin/python',cpus=32,memory='96G',wall='06:00:00') for i in range(6)]
    freeze(EXP/'units.json',units)
    files={'plan.json':EXP/'plan.json','units.json':EXP/'units.json','geometry_tool.py':fixed,'geometry_kernel.py':kernel,
        'worker.py':ROOT/'cluster/roi_agent_worker_20261120.py','parent.py':ROOT/'cluster/fixed_roi_blind_cpu_20261119.py',
        'dispatch.py':ROOT/'cluster/followup_dispatch_20261120.py','requests.jsonl':SOURCE/'requests.jsonl',
        'base.lock.json':ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json'}
    freeze(EXP/'packet.lock.json',dict(base_revision=prior['base_revision'],files={n:sha256(p) for n,p in files.items()},private_targets_in_packet=False))
    files['packet.lock.json']=EXP/'packet.lock.json'
    target=ROOT/'deliverables'/(NAME+'.zip')
    if not target.exists():
        with ZipFile(target,'x',ZIP_DEFLATED) as z:
            for n,p in files.items():z.write(p,n)
    with ZipFile(target) as z:
        assert z.testzip() is None and set(z.namelist())==set(files)
        for n,p in files.items():assert hashlib.sha256(z.read(n)).hexdigest()==sha256(p)
    receipt=dict(archive=target.relative_to(ROOT).as_posix(),bytes=target.stat().st_size,sha256=sha256(target),questions=6,requests=36,real_agent_outputs_verified=0)
    freeze(OUT/'packet_receipt.json',receipt)
    print(json.dumps(receipt))


if __name__=='__main__':main()
