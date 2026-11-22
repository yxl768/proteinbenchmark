"""Install a hash-checked public-data inference packet; submission is a separate action."""
import hashlib,json
from pathlib import Path
from zipfile import ZipFile
source=Path(__file__).resolve().parent/'pocket_qa_20261114.zip'
expected='30b2f9d6c4c73abd32c921d61ba6ea3116ea3d5c145d29d25e128b70282fd5ff'
assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
target=Path.home()/'pocket_qa_20261114'
allowed={'runner.py','requests.jsonl','protocol.json','packet.lock.json','base.lock.json'}
assert not (target/'submission.json').exists(),'Already submitted'
with ZipFile(source) as z:
    assert len(z.namelist())==5 and set(z.namelist())==allowed
    target.mkdir(exist_ok=True)
    for name in sorted(allowed):
        p=target/name;data=z.read(name)
        if p.exists():assert p.read_bytes()==data,'Refuse to overwrite different files'
        else:p.write_bytes(data)
lock=json.loads((target/'packet.lock.json').read_text())
for name,key in [('runner.py','runner_sha256'),('requests.jsonl','requests_sha256'),('protocol.json','protocol_sha256')]:assert hashlib.sha256((target/name).read_bytes()).hexdigest()==lock[key]
print('INSTALLED',str(target),'requests=18','sha256='+expected,'NOT_SUBMITTED')
