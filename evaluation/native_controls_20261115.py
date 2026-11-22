"""Freeze a new matched native control batch; never amend the historical 72 runs."""
import copy
import hashlib
import io
import json
import zipfile
from pathlib import Path

import gemmi

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.remaining_qa_packet_20261111 import compact, digest

EXP = ROOT / 'experiments/native_controls_20261115'
OLD = ROOT / 'experiments/evolllama_native_20261115'
CONDITIONS = ['paired', 'sequence', 'renumber', 'anonymous']


def rename_atom(value, condition):
    bits = value.split(':')
    if len(bits) == 3 and bits[0] in ['X1', 'X2', 'Y1', 'Y2'] and bits[1].isdigit():
        if condition == 'renumber':
            bits[1] = str(int(bits[1]) + 100)
        if condition == 'anonymous':
            bits[0] = dict(zip(['X1', 'X2', 'Y1', 'Y2'], ['C1', 'C2', 'C3', 'C4']))[bits[0]]
        return ':'.join(bits)
    return value


def transform(value, condition):
    if isinstance(value, str):
        return rename_atom(value, condition)
    if isinstance(value, list):
        return [transform(x, condition) for x in value]
    if isinstance(value, dict):
        return {rename_atom(k, condition): transform(v, condition) for k, v in value.items()}
    return value


def immutable(path, value, lines=False):
    if path.exists():
        assert (read_jsonl(path) if lines else load(path)) == value, str(path)
    elif lines:
        write_jsonl(path, value)
    else:
        dump(path, value)


def main():
    previous = read_jsonl(OLD / 'requests.jsonl')
    old_targets = {(r['question_id'], r['condition']): r for r in read_jsonl(OLD / 'targets_private.jsonl')}
    inputs = load(OLD / 'input_files_private.json')
    paired = [r for r in previous if r['condition'] == 'paired']
    assert len(paired) == 9
    requests, targets, mapping_audit = [], [], []
    for base in paired:
        for condition in CONDITIONS:
            r = copy.deepcopy(base)
            r.update(request_id=digest('native_matched_controls_20261115|' + base['question_id'] + '|' + condition)[:24], condition=condition)
            prefix, source_data = base['prompt'].split('Data: ', 1)
            prefix = prefix.split('The attached protein representations', 1)[0]
            data = transform(json.loads(source_data), condition)
            files = []
            for block, source in zip(data['structure_blocks_in_order'], base['pdb_files']):
                structure = gemmi.read_structure(str(ROOT / inputs[source['path']]['source']))
                original_xyz = [[a.pos.x, a.pos.y, a.pos.z] for ch in structure[0] for res in ch for a in res]
                chain_map = {}
                for index, (alias, meta) in enumerate(block['chain_map'].items()):
                    meta['pdb_residue_numbers'] = [101, meta['residues'] + 100] if condition == 'renumber' else [1, meta['residues']]
                    if condition == 'anonymous':
                        alias = 'C' + str(index + 1)
                        meta['pdb_chain'] = chr(75 + index)
                        structure[0][index].name = chr(75 + index)
                    if condition == 'renumber':
                        for residue in structure[0][index]:
                            residue.seqid = gemmi.SeqId(residue.seqid.num + 100, ' ')
                    chain_map[alias] = meta
                block['chain_map'] = chain_map
                raw = structure.make_pdb_string().encode()
                name = 'inputs/' + hashlib.sha256(raw).hexdigest()[:24] + '.pdb'
                path = EXP / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    assert path.read_bytes() == raw
                else:
                    path.write_bytes(raw)
                reloaded = gemmi.read_structure(str(path))
                assert original_xyz == [[a.pos.x, a.pos.y, a.pos.z] for ch in reloaded[0] for res in ch for a in res]
                files.append(dict(path=name, sha256=sha256(path)))
            data['structure_evidence_supplied'] = condition != 'sequence'
            instruction = ('The supplied protein blocks are ordered by state. Each block preserves all chains of one biological assembly. '
                'The chain map gives the PDB chain, inclusive PDB residue-number range, and inclusive embedding-row range; these numbers can differ. '
                'The two query_groups specify the exact two sets of atoms to compare. Use their exact identifiers in witnesses. '
                'When structure_evidence_supplied is false, only sequence representations are available and no structural distances can be inferred. '
                'No Cartesian coordinates or computed answers are supplied in this text. ')
            r['prompt'] = prefix + instruction + 'Data: ' + compact(data)
            r['prompt_sha256'] = digest(r['prompt'])
            r['pdb_files'] = [] if condition == 'sequence' else files
            r['projection_fusion'] = condition != 'sequence'
            target = transform(copy.deepcopy(old_targets[(base['question_id'], 'sequence' if condition == 'sequence' else 'paired')]), condition)
            for key in ('request_id', 'condition', 'shard'):
                target[key] = r[key]
            # Keep the scientific truth private; every condition retains exactly the same query specification.
            reference_groups = json.loads(source_data)['query_groups']
            assert data['query_groups'] == transform(reference_groups, condition)
            mapping_audit.append(dict(request_id=r['request_id'], question_id=r['question_id'], condition=condition,
                coordinates_unchanged=True, complete_chains=4, residues=574, question_groups_preserved=True))
            requests.append(r)
            targets.append(target)
    assert len(requests) == 36
    for condition in CONDITIONS:
        rr = [r for r in requests if r['condition'] == condition]
        assert len({r['prompt_sha256'] for r in rr}) == 9
    protocol = dict(date='2026-11-15', scope='New matched nine-question hemoglobin diagnostic controls; one family, not a family-blind test.',
        conditions=CONDITIONS, questions=9, requests=36, families=1, shards=3, requests_per_shard=12,
        comparison='Compare only within this new batch. Historical 72 results remain unchanged. Sequence prompts retain every question-specific atom group and complete chain mapping.',
        renumber='Uniform +100 PDB residue identifiers and every queried/witness atom identifier; coordinates and sequence rows unchanged.',
        anonymous='PDB chains A/B/C/D to K/L/M/N and query chain labels X1/X2/Y1/Y2 to C1/C2/C3/C4; order and coordinates unchanged.',
        scientific_scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),
        parent_requests_sha256=sha256(OLD/'requests.jsonl'), parent_protocol_sha256=sha256(OLD/'protocol.json'),
        model_manifest_sha256=sha256(OLD/'model_manifest.json'), official_source_revision='d76ecb4ec1fd20f2977c9c0921021d20febcaf79',
        seed=20261115, max_input_tokens=4096, max_new_tokens=256, device='cpu', dtype='float32', batch=1,
        do_sample=False, output_repair=False, geometry_thresholds_unchanged=True, evaluator_labels_uploaded=False,
        input_checks='All 574 rows, all four chain encodings, identical coordinates/sequence/residue-index tensors and native fused features within 0.002 after identifier transformations.')
    for name, value, lines in [('requests.jsonl',requests,True),('targets_private.jsonl',targets,True),('mapping_audit.json',mapping_audit,False),('protocol.json',protocol,False)]:
        immutable(EXP/name,value,lines)
    # The model loader is reused byte-for-byte from the completed historical run.
    payload = {EXP/'requests.jsonl':'requests.jsonl', EXP/'protocol.json':'protocol.json',
        ROOT/'cluster/native_controls_cpu_20261115.py':'runner.py', ROOT/'cluster/evolllama_native_cpu_v2_20261115.py':'shared_loader.py',
        OLD/'model_manifest.json':'model_manifest.json'}
    for r in requests:
        for f in r['pdb_files']:
            payload[EXP/f['path']] = f['path']
    lock = dict(files={name:sha256(path) for path,name in payload.items()})
    immutable(EXP/'packet.lock.json',lock)
    payload[EXP/'packet.lock.json']='packet.lock.json'
    archive=ROOT/'deliverables/native_controls_20261115.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path,name in payload.items(): z.write(path,name)
    import base64
    installer = ("import base64,hashlib,io,json,pathlib,subprocess,zipfile\n"
        + "b=base64.b64decode(" + repr(base64.b64encode(archive.read_bytes()).decode()) + ")\n"
        + "assert hashlib.sha256(b).hexdigest()=="+repr(sha256(archive))+"\n"
        + "p=pathlib.Path.home()/'native_controls_20261115';p.mkdir(exist_ok=True)\n"
        + "z=zipfile.ZipFile(io.BytesIO(b));assert set(z.namelist())=="+repr(set(payload.values()))+"\n"
        + "for n in z.namelist():\n q=p/n\n if q.exists(): assert q.read_bytes()==z.read(n),n\n else:\n  q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(z.read(n))\n"
        + "subprocess.check_call([str(pathlib.Path.home()/'native_evolllama_20261115/env/bin/python'),str(p/'runner.py'),'submit'])\n")
    (ROOT/'deliverables/nc.py').write_text(installer,encoding='utf8',newline='\n')
    print(dict(requests=len(requests),unique_sequence_prompts=9,archive_bytes=archive.stat().st_size,sha256=sha256(archive)))


if __name__ == '__main__':
    main()
