"""Create a local reproducibility capsule for the selected development resources."""
from collections import defaultdict
from importlib.metadata import version
from zipfile import ZipFile,ZIP_DEFLATED
import json
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation.pocket_family_blind_20261115 import freeze


def prepare():
    data=ROOT/'datasets/development100_20261119';index=read_jsonl(data/'members.jsonl')
    q=read_jsonl(data/'questions.jsonl');bindings=[];gold=[];manifests={};source_labels={}
    for m in index:
        ds=m['dataset_root'];pid=m['source_pair_id']
        if ds not in manifests:
            manifests[ds]={r['pair_id']:r for r in read_jsonl(ROOT/ds/'data_manifest/pilot_manifest.jsonl')}
            source_labels[ds]={r['question_id']:r for r in read_jsonl(ROOT/ds/'labels_private/pilot_labels.jsonl')}
        original=manifests[ds][pid]
        raw={s:dict(m['raw'][s],auth_chain=original['metadata_'+s]['auth_chain']) for s in 'AB'}
        bindings.append(dict(m,raw=raw))
        for question_id in m['question_ids']:
            r=source_labels[ds][question_id.split('::')[-1]]
            gold.append(dict(question_id=question_id,pair_id=m['pair_id'],group=m['group'],change=r['change'],
                             distances={s:r['distance_'+s+'_angstrom'] for s in 'AB'}))
    assert len(bindings)==100 and len(gold)==1024
    write_jsonl(data/'raw_bindings.jsonl',bindings);write_jsonl(data/'labels_private/selected_gold.jsonl',gold)
    (data/'requirements-verification.txt').write_text(''.join(k+'=='+version(k)+'\n' for k in ['numpy','biopython','gemmi']),encoding='ascii')
    freeze(data/'verification_inputs.lock.json',dict(files={n:sha256(data/n) for n in ['members.jsonl','questions.jsonl','raw_bindings.jsonl','labels_private/selected_gold.jsonl','requirements-verification.txt']},
        purpose='Local development labels are included for reproducible geometry, separate from heldout-test answers. No model weights or training update is included.',
        verifier_sha256=sha256(ROOT/'evaluation/verify_development100_20261119.py')))
    print('PREPARED100PAIR_REPLAY',flush=True)


def package():
    data=ROOT/'datasets/development100_20261119';replay=load(ROOT/'review/completion_20261119/development100_coordinate_replay.json');assert replay['passed']
    files={p for p in data.rglob('*') if p.is_file()}
    files|={ROOT/r['normalized'] for r in read_jsonl(data/'raw_bindings.jsonl')}
    files|={ROOT/f['path'] for r in read_jsonl(data/'raw_bindings.jsonl') for f in r['raw'].values()}
    files|={ROOT/n for n in ['conformation_grounding/io.py','conformation_grounding/geometry.py','evaluation/verify_development100_20261119.py',
        'review/completion_20261119/development100_coordinate_replay.json','review/completion_20261119/historical_development_quality_verification.json',
        'review/development_anchor_extension_20261119/admission_summary.json','review/development_anchor_extension_20261119/admission.lock.json']}
    files|={ROOT/n for n in ['conformation_grounding/__init__.py','evaluation/__init__.py'] if (ROOT/n).exists()}
    target=ROOT/'deliverables/development100_reproducibility_20261119.zip'
    manifest={p.relative_to(ROOT).as_posix():sha256(p) for p in sorted(files)}
    if not target.exists():
        with ZipFile(target,'w',ZIP_DEFLATED) as z:
            for p in sorted(files):z.write(p,p.relative_to(ROOT).as_posix())
            z.writestr('capsule.manifest.json',json.dumps(dict(files=manifest,pairs=100,questions=1024,groups=21,model_weights_included=False,heldout_answers_included=False),ensure_ascii=False,indent=2)+'\n')
    with ZipFile(target) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(manifest)|{'capsule.manifest.json'}
        import hashlib
        for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h,n
    receipt=dict(archive=target.relative_to(ROOT).as_posix(),bytes=target.stat().st_size,sha256=sha256(target),files=len(manifest),zip_crc_passed=True,
        pairs=100,questions=1024,conservative_groups=21,local_only=True,uploaded_to_cluster=False,training_performed=False,
        reproduction='Extract into an empty directory, install the pinned3verification dependencies, run python -m evaluation.verify_development100_20261119. Existing full project environment also works.')
    dump(ROOT/'review/completion_20261119/development100_capsule_receipt.json',receipt);print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    import sys
    {'prepare':prepare,'package':package}[sys.argv[1]]()
