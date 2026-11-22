"""Replay the frozen Prot2Chat structure-encoder audit on CPU, without the LLM."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / 'deliverables/week3_native_20261029'
ASSETS = ROOT / 'resources/prot2chat'
LOCK_SHA = '7bad07f0b337efe3f2ea299bf2581bcc37eab7083f3051f941e978434f8638c9'


def cpu_preprocessor(assets, torch):
    """Retain the pinned author's parser and all nine forwards. Change device/path plumbing only."""
    source = assets / 'upstream/prot2chat/preprocess.py'
    weights = assets / 'checkpoint/zcw51699/prot2chat'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    paths = devices = loads = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'dir_path' for t in node.targets):
            node.value = ast.Constant(weights.as_posix() + '/')
            paths += 1
        if isinstance(node, ast.Constant) and node.value == 'cuda':
            node.value = 'cpu'
            devices += 1
        if isinstance(node, ast.Call) and ast.unparse(node.func) == 'torch.load':
            node.keywords.extend([ast.keyword(arg='map_location', value=ast.Constant('cpu')),
                                  ast.keyword(arg='weights_only', value=ast.Constant(True))])
            loads += 1
    if (paths, devices, loads) != (1, 3, 9):
        raise ValueError('Pinned preprocessing bindings changed')
    namespace = {'__name__': 'pinned_prot2chat_cpu_preprocess', '__file__': str(source)}
    sys.path.insert(0, str(weights))
    args = sys.argv
    try:
        sys.argv = [str(source)]
        exec(compile(ast.fix_missing_locations(tree), str(source), 'exec'), namespace)
    finally:
        sys.argv = args
        sys.path.remove(str(weights))
    models = [namespace[f'model_{n}'] for n in range(1, 10)]
    if any(m.training or any(p.device.type != 'cpu' or p.dtype != torch.float32 for p in m.parameters()) for m in models):
        raise ValueError('Expected nine evaluation-mode FP32 CPU encoders')
    return namespace['get_mpnn_emb'], models


def run(packet):
    # Run the original packet's parser contracts, hooks, content-keyed cache and shape checks.
    # Its io.ROOT must resolve to the disposable packet, as it would on the cluster.
    sys.path.insert(0, str(packet))
    import biotite
    import numpy
    import torch
    import transformers
    from conformation_grounding.io import ROOT as packet_root, load, sha256
    from conformation_grounding.week3_native_backend_20261029 import NativeBase
    from conformation_grounding.week3_native_20261029 import check_audit, preflight

    if packet_root != packet:
        raise RuntimeError('Invoke this file directly in a fresh Python process')
    torch.set_num_threads(4)
    checked = preflight(packet, ASSETS)
    print('Verified author assets and tokenized 20 native requests', flush=True)

    class EncoderOnly(NativeBase):
        def __init__(self):
            self.torch = torch
            self.device = torch.device('cpu')
            self.cache, self.input_tensor_cache = {}, {}
            self.current_inputs = []
            self.preprocess, models = cpu_preprocessor(ASSETS, torch)
            self.hooks = [model.register_forward_pre_hook(self._capture(i)) for i, model in enumerate(models, 1)]

    backend = EncoderOnly()
    inputs = packet / 'encoder_audit_inputs.json'
    audit = {'inputs_sha256': sha256(inputs), 'structures': [], 'completed': False}
    for item in load(inputs)['structures']:
        observations = {}
        for variant, transport in item['variants'].items():
            record = backend.audit_structure(transport)
            if record['cache_hit'] or not torch.isfinite(backend.cache[transport['pdb_sha256']]).all().item():
                raise ValueError('Unexpected cache hit or nonfinite encoder feature')
            observations[variant] = record
        observations['repeat'] = backend.audit_structure(item['transport'])
        audit['structures'].append({'input': item, 'observations': observations})
        check_audit(packet, audit)
        print('Real structures checked', len(audit['structures']), '/ 10', flush=True)
    audit['completed'] = True
    check_audit(packet, audit, require_complete=True)
    controlled = [r['observations']['original'] for r in audit['structures'] if 'se3' in r['observations']]
    if len(controlled) != 2 or controlled[0]['encoder_feature_sha256'] == controlled[1]['encoder_feature_sha256']:
        raise ValueError('Same-sequence replacement did not change the observed encoder feature')
    return {'schema': 'prot2chat_cpu_encoder_component_v1', 'scope': 'Nine real ProteinMPNN encoders on CPU. No adapter, language generation or GPU inference.',
            'packet_lock_sha256': LOCK_SHA, 'assets_manifest_sha256': checked['assets_manifest_sha256'],
            'verified_asset_files': len(checked['asset_stat_inventory']), 'development_requests_tokenized': len(checked['tokens']),
            'maximum_context_tokens': checked['max_observed'], 'truncated_inputs': 0, 'text_token_measurements': checked['tokens'],
            'script_sha256': sha256(__file__), 'torch': str(torch.__version__), 'biotite': biotite.__version__,
            'transformers': transformers.__version__, 'numpy': numpy.__version__, 'device': 'cpu', 'dtype': 'float32',
            'feature_seed': 20261008, 'cpu_threads': torch.get_num_threads(), 'QA_responses': 0, 'QA_accuracy': None,
            'uncached_encoder_forwards': len(backend.cache) * 9, 'audited_real_structures': len(audit['structures']), 'audit': audit}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New JSON path for component measurements')
    output = parser.parse_args().output.resolve()
    if output.exists():
        parser.error('Choose a new output file')
    if hashlib.sha256((PACKET / 'packet.lock.json').read_bytes()).hexdigest() != LOCK_SHA:
        raise ValueError('Unexpected native packet manifest')
    # Verify the executable packet files before importing them.
    manifest = json.loads((PACKET / 'packet.lock.json').read_text(encoding='utf-8'))
    with TemporaryDirectory(prefix='pb_native_encoder_') as tmp:
        packet = Path(tmp).resolve()
        for name, expected in manifest['files'].items():
            data = (PACKET / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError('Packet member changed: ' + name)
            path = packet / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        shutil.copyfile(PACKET / 'packet.lock.json', packet / 'packet.lock.json')
        result = run(packet)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        stream.write('\n')
    print(output)
