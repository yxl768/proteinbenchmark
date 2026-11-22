"""Fix the execution wrapper's two fusion flags; preserve scientific inputs."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    old=ROOT/'cluster/evolllama_native_20261115.py'
    assert sha(old)=='4ca661e7cbf98d3953eaf3d98707da18dd8ef325004ef94f98e19b124dce7beb'
    code=old.read_text()
    for before,after in [("ROOT/'packet.lock.json'","ROOT/'native_cpu_v2.lock.json'"),
                         ("ROOT/'qa_results'","ROOT/'qa_results_v2'"),
                         ("ROOT/'qa_submission.json'","ROOT/'qa_v2_submission.json'"),
                         ("ROOT/'stage_submission.json'","ROOT/'stage4_verify_submission.json'")]:
        assert code.count(before)==(2 if before=="ROOT/'qa_results'" else 1);code=code.replace(before,after)
    before="        model.config.projection_fusion=r['projection_fusion']"
    assert code.count(before)==1
    code=code.replace(before,before+"\n        model.projection.fusion=r['projection_fusion']\n        assert model.projection.fusion==model.config.projection_fusion")
    code=code.replace('official_classes_unchanged=True,execution_port=',"official_classes_unchanged=True,operational_amendment_sha256=sha(ROOT/'native_cpu_v2_amendment.json'),execution_port=")
    code=code.replace("input_tokens=width,input_embeddings_sha256=embedding_sha,native_structure_blocks=len(files),job=job,runner_sha256=sha(__file__),", "input_tokens=width,input_embeddings_sha256=embedding_sha,native_structure_blocks=len(files),job=job,runner_sha256=sha(__file__),\n            projection_fusion_flags=[model.config.projection_fusion,model.projection.fusion],")
    compile(code,'native_cpu_v2.py','exec')
    dest=ROOT/'cluster/evolllama_native_cpu_v2_20261115.py';dest.write_text(code)
    exp=ROOT/'experiments/evolllama_native_cpu_v2_20261115';exp.mkdir(exist_ok=True)
    original_lock=json.loads((ROOT/'experiments/evolllama_native_20261115/packet.lock.json').read_text())
    amendment=dict(reason='The execution wrapper switched config.projection_fusion but left ProjectionLayer.fusion=True for facts/sequence controls, causing None.shape before generation.',
        evidence='review/native_multichain_20261115/evolllama/projection_switch_audit.json',
        evidence_sha256=sha(ROOT/'review/native_multichain_20261115/evolllama/projection_switch_audit.json'),
        change='Set both existing official fusion options to each frozen request value; preserve paired fusion. Separate output directory and submission receipt.',
        original_runner_sha256=sha(old),runner_sha256=sha(dest),official_classes_modified=False,new_training=False,
        unchanged=['requests.jsonl','protocol.json','model_manifest.json','scientific scorer','all model weights','geometry targets','generation and token settings'],
        before_actual_llm_responses=0)
    ap=exp/'native_cpu_v2_amendment.json';ap.write_text(json.dumps(amendment,indent=2)+'\n')
    lock=dict(original_lock);lock['files']=dict(original_lock['files']);lock['runner_sha256']=sha(dest)
    lock['files']['native_cpu_v2_amendment.json']=sha(ap)
    lp=exp/'native_cpu_v2.lock.json';lp.write_text(json.dumps(lock,indent=2)+'\n')
    archive=ROOT/'deliverables/evolllama_native_cpu_v2_20261115.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(dest,'native_cpu_v2.py');z.write(ap,ap.name);z.write(lp,lp.name)
    # Deploy only. Do not submit a second array or cancel the pending original here.
    script='''import base64,hashlib,io,zipfile
from pathlib import Path
raw=base64.b64decode(PAYLOAD);assert hashlib.sha256(raw).hexdigest()==DIGEST
root=Path.home()/'native_evolllama_20261115';assert root.is_dir()
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 assert z.testzip() is None
 for n in z.namelist():
  assert '/' not in n
  p=root/n;data=z.read(n)
  if p.exists():assert p.read_bytes()==data,n
  else:p.write_bytes(data)
print('NATIVE_CPU_V2_DEPLOYED; no QA submitted; original pending array preserved')
'''.replace('PAYLOAD',repr(base64.b64encode(archive.read_bytes()).decode())).replace('DIGEST',repr(sha(archive)))
    installer=ROOT/'deliverables/ev2.py';installer.write_text(script)
    receipt=dict(runner_sha256=sha(dest),archive_sha256=sha(archive),installer_sha256=sha(installer),installer_bytes=installer.stat().st_size)
    (exp/'package_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
