"""Freeze a paired position-ID diagnostic with no test answers in the packet."""
import json
from zipfile import ZipFile,ZIP_DEFLATED
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation.md_reaudit_pockets_20261114 import digest

NAME='native_position_ablation_20261119'
EXP,OUT=[ROOT/d/NAME for d in ['experiments','review']]


def main():
    parent=ROOT/'review/native_positive_calibration_20261119/packet'
    old=read_jsonl(parent/'requests.jsonl');assert len(old)==24
    src=ROOT/'resources/native_multichain_20261115/evolllama/upstream'
    freeze(EXP/'protocol.json',dict(
        original_MD_sha256=sha256(ROOT/'同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md'),
        purpose='E5 language readout diagnostic, selected after previous native-prefix failures. Official preparation returns compressed rotary position IDs; official inference omits them. Compare that official default with explicitly using prepared IDs. This is an inference ablation, not a change to historical baseline scores, training or an additional independent geometry family.',
        hypothesis='The position policy may affect instruction readout. This is a hypothesis, not a claim that the official implementation is wrong or that the encoder has lost geometry.',
        provenance=dict(repository='https://github.com/sornkL/EvoLlama',commit='d76ecb4ec1fd20f2977c9c0921021d20febcaf79',
            source_sha256={n:sha256(src/n) for n in ['src/model/core.py','src/infer/infer.py','src/model/llm.py']}),
        paired_design='Same six synthetic prompts from the previous24row calibration. For each of sequence_pair, native_A, native_AB generate official_default and prepared_positions using identical prompt bytes, full protein input and weights. Include six text-only default replays. Fixed total42outputs. Compare the24official_default replays with prior raw token sequences and input embedding hashes before interpreting policy effects.',
        position_policy='Hook the existing Llama prepare_inputs_for_generation only to replace position_ids. First pass uses the complete official prepared IDs, preserving all inserted protein tokens. Later one-token steps use last prepared prompt position plus generated-token index. Keep attention masks and physical cache_position unchanged. Official-default hook is an identity. No forced logits, tokens, schema constraints or output repair.',
        verification='Locally and on the remote exact environment use a random tiny Llama: identity-hook tokens must equal unmodified generate; compressed-position cached generation must equal independent full-prefix uncached forward. Record actual positions/cache positions at every generated token. Verify all42inputs and outputs, full weights and prior input/sequence provenance.',
        input='Identical complete CDK2/cyclinA558residue two-chain complexes and sequences as the completed positive calibration. No atom, chain or sequence reconstruction/truncation; input files inherited by SHA.',
        generation=dict(seed=20261115,device='cpu',dtype='float32',threads=24,max_input_tokens=4096,max_new_tokens=256,do_sample=False,batch_size=1),
        scoring='Frozen previous strict JSON/type/exact-value/literal-copy scorer, fixed6denominator per modality/policy. No semantic extraction repairs. Diagnose default replay matching and position traces before attributing changes. This small synthetic study cannot establish protein geometry capability.',
        parent_packet_sha256=sha256(ROOT/'deliverables/native_positive_calibration_20261119.zip'),
        parent_score_sha256=sha256(ROOT/'review/native_positive_calibration_20261119/scored_summary.json'),
        gold_sha256=sha256(ROOT/'experiments/native_positive_calibration_20261119/gold.json'),
        implementation_sha256={n:sha256(ROOT/n) for n in ['evaluation/native_position_runner_20261119.py','evaluation/native_position_packet_20261119.py']},
        resource_limits=dict(partition='freecpuQ',account='free',cpus=24,memory='48G',wall_minutes=90,gpu_seconds=0),
        independent_prompts=6,terminal_requests=42,new_protein_questions=0,training_updates=0,historical_scores_unchanged=True))
    rows=[]
    for r in old:
        policies=['official_default'] if r['condition']=='text_only' else ['official_default','prepared_positions']
        for policy in policies:
            row=dict(r,parent_request_id=r['request_id'],position_policy=policy)
            row['request_id']=digest(r['request_id']+'|position_ablation|'+policy)[:24]
            rows.append(row)
    assert len(rows)==42 and len({r['request_id'] for r in rows})==42
    freeze(EXP/'requests.json',rows)
    packet=OUT/'packet';packet.mkdir(parents=True,exist_ok=True)
    for p in parent.rglob('*'):
        if not p.is_file() or p.name in ['requests.jsonl','protocol.json','packet.lock.json','runner.py']:continue
        dest=packet/p.relative_to(parent);dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert dest.read_bytes()==p.read_bytes()
        else:dest.write_bytes(p.read_bytes())
    write_jsonl(packet/'requests.jsonl',rows)
    (packet/'protocol.json').write_bytes((EXP/'protocol.json').read_bytes())
    (packet/'runner.py').write_bytes((ROOT/'evaluation/native_position_runner_20261119.py').read_bytes())
    freeze(packet/'packet.lock.json',dict(files={p.relative_to(packet).as_posix():sha256(p)
        for p in packet.rglob('*') if p.is_file() and p.name!='packet.lock.json'},private_gold_included=False))
    archive=ROOT/'deliverables/native_position_ablation_20261119.zip'
    if not archive.exists():
        with ZipFile(archive,'w',ZIP_DEFLATED) as z:
            for p in sorted(packet.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(packet).as_posix())
    with ZipFile(archive) as z:
        assert z.testzip() is None
        assert {n:z.read(n) for n in z.namelist()}=={p.relative_to(packet).as_posix():p.read_bytes() for p in packet.rglob('*') if p.is_file()}
    result=dict(packet=archive.relative_to(ROOT).as_posix(),bytes=archive.stat().st_size,sha256=sha256(archive),requests=42,private_gold_included=False)
    dump(OUT/'packet_receipt.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
