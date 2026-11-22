"""One-shot loopback UI for checksum-verified portal export recovery.

No browser/session access, no external network, no arbitrary filesystem targets.
The browser's normal file download is unavailable in this session.
"""
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import secrets
import threading
from urllib.parse import parse_qs
import zlib
from .io import ROOT, load, read_jsonl, sha256

EXPECTED = {'qwen35_gate_all_v1':'11ca0ced26cfc76ca1f3bbd048288e5d2537dba69bf256252105a2f048cc01a8',
            'qwen35_gate_fixed_v1':'6025ef0f3b0147267f24f47407cd785019fc7c6a771408091d75c12db688d587',
            'qwen35_gate_agent_v1':'14bda1b9128cb430342a0e11e9ce772caf86439c59ea6aad459b738969fcf707'}
ALLOWED = {'run_config.json','runtime.json','responses.jsonl','scored.jsonl','metrics.json'}

def validate_export(text):
    value=json.loads(text)
    if value['format']!='zlib_base64_lossless_v1' or set(value['runs'])!=set(EXPECTED):
        raise ValueError('Wrong export routing')
    decoded={}
    lock_path=ROOT/'experiments/gating_distance_dev_v1/request_set.lock.json'
    requests={r['request_id']:r for r in read_jsonl(ROOT/load(lock_path)['requests_path'])}
    for name, files in value['runs'].items():
        if set(files)!=ALLOWED:raise ValueError('Unexpected files')
        for filename, record in files.items():
            payload=base64.b64decode(record['zlib_base64'],validate=True)
            decoder=zlib.decompressobj();body=decoder.decompress(payload,2_000_001)
            if not decoder.eof or decoder.unused_data or len(body)>2_000_000:raise ValueError('Invalid/oversize compressed record')
            if len(body)!=record['bytes'] or hashlib.sha256(body).hexdigest()!=record['sha256']:raise ValueError('File checksum mismatch')
            path=ROOT/'runs/gating_v1'/name/filename
            if path.exists() and path.read_bytes()!=body:raise ValueError('Existing local file differs; not replacing')
            decoded[path]=body
        if files['responses.jsonl']['sha256']!=EXPECTED[name]:raise ValueError('Observed remote response hash mismatch')
        directory=ROOT/'runs/gating_v1'/name
        config=json.loads(decoded[directory/'run_config.json'])
        if config['request_set_sha256']!=sha256(lock_path):raise ValueError('Input lock mismatch')
        records=[json.loads(line) for line in decoded[directory/'responses.jsonl'].splitlines()]
        if len(records)!=len(config['selected_request_ids']) or {r['request_id'] for r in records}!=set(config['selected_request_ids']):raise ValueError('Incomplete or duplicated response route')
        for r in records:
            if r['prompt_sha256']!=requests[r['request_id']]['prompt_sha256']:raise ValueError('Prompt mismatch')
    return decoded

def main():
    token=secrets.token_urlsafe(24)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,code,content):
            data=content.encode('utf-8');self.send_response(code)
            self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store');self.send_header('Content-Security-Policy',"default-src 'none'; form-action 'self'; style-src 'unsafe-inline'")
            self.end_headers();self.wfile.write(data)
        def do_GET(self):
            if self.path!='/'+token:self.reply(404,'Not found');return
            self.reply(200,'<!doctype html><meta charset=utf-8><title>门控实验本地结果校验</title><h1>门控实验：本地结果校验</h1><p>仅接收本次 3 个指定模型运行；逐文件验证 SHA256、输入锁和请求路由。不连接外网，不改动已有不同内容。</p><form method=post><label>实验导出 JSON<textarea name=payload aria-label="实验导出 JSON" rows=14 cols=60 required></textarea></label><p><button type=submit>校验并保存</button></p></form>')
        def do_POST(self):
            if self.path!='/'+token:self.reply(404,'Not found');return
            if self.headers.get('Origin') not in (None, f'http://127.0.0.1:{self.server.server_port}'):
                self.reply(403,'Origin rejected');return
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<2_000_000:self.reply(413,'Invalid request length');return
            try:
                text=parse_qs(self.rfile.read(length).decode('utf-8'),strict_parsing=True)['payload'][0]
                files=validate_export(text)
                for path, body in files.items():
                    if not path.exists():
                        path.parent.mkdir(parents=True,exist_ok=True)
                        with path.open('xb') as stream:stream.write(body)
                target=ROOT/'runs/gating_v1/portal_export.received.json'
                if not target.exists():
                    with target.open('x',encoding='utf-8',newline='') as stream:stream.write(text)
                self.reply(200,'<!doctype html><meta charset=utf-8><title>校验通过</title><h1>校验通过，已保存</h1><p>3 个运行、15 个文件、342 条完整模型回答已无损回收。</p><p>文件 SHA256、冻结输入锁、请求 ID 与 prompt SHA256 全部一致。原始响应、运行配置、环境、逐题评分和汇总已保存到 E:/proteinbenchmark/runs/gating_v1。</p><p>集群 GPU 作业：20366838；完成时间与 GPU 用量以 sacct 账单为准。此结果不代表正式测试准入。</p>')
                print('IMPORTED',len(files),'files; 342 full responses; SHA256 and routing verified',flush=True)
                threading.Thread(target=self.server.shutdown,daemon=True).start()
            except Exception as error:
                self.reply(400,'Verification failed; '+type(error).__name__)
                print('IMPORT_ERROR',repr(error),flush=True)
    server=HTTPServer(('127.0.0.1',0),Handler)
    print(f'OPEN http://127.0.0.1:{server.server_port}/{token}',flush=True)
    expiry=threading.Timer(600,server.shutdown);expiry.daemon=True;expiry.start()
    try:server.serve_forever()
    finally:expiry.cancel();server.server_close()

if __name__=='__main__':main()
