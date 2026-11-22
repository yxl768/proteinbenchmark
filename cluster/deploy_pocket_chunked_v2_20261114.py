"""Install the frozen prefill retry in a separate directory; never overwrite old evidence."""
import hashlib,json
from pathlib import Path
from zipfile import ZipFile
source=Path(__file__).resolve().parent/'pocket_qa_chunked_v2_20261114.zip'
expected='2db6fae6150e69d6431cbf59997c8bde5fa14513004369fad85e77267149d056'
assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
target=Path.home()/'pocket_qa_chunked_v2_20261114'
allowed={'runner.py','requests.jsonl','protocol.json','packet.lock.json','base.lock.json','amendment.json'}
assert not (target/'submission.json').exists(),'Already submitted'
with ZipFile(source) as z:
    assert len(z.namelist())==6 and set(z.namelist())==allowed
    target.mkdir(exist_ok=True)
    for name in sorted(allowed):
        p=target/name;data=z.read(name)
        if p.exists():assert p.read_bytes()==data,'Refuse to overwrite different files'
        else:p.write_bytes(data)
lock=json.loads((target/'packet.lock.json').read_text());amendment=json.loads((target/'amendment.json').read_text())
for name,key in [('requests.jsonl','requests_sha256'),('protocol.json','protocol_sha256')]:assert hashlib.sha256((target/name).read_bytes()).hexdigest()==lock[key]==amendment[key]
assert hashlib.sha256((target/'runner.py').read_bytes()).hexdigest()==amendment['runner_sha256']
print('INSTALLED_CHUNKED_RETRY',str(target),'requests=18','sha256='+expected,'NOT_SUBMITTED')
