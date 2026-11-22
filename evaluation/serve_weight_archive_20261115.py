"""Temporary, path-restricted transfer of the public pinned model archive."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'deliverables/evolllama_fixed_weights_20261115.zip'


def main(host, record_path=None):
    receipt = json.loads((ROOT / 'experiments/evolllama_recovery4_20261115/weights_package_receipt.json').read_text())
    size = receipt['archive_bytes']
    assert ARCHIVE.stat().st_size == size
    route = '/' + secrets.token_hex(24) + '/weights.zip'

    class Handler(BaseHTTPRequestHandler):
        def handle_file(self, head=False):
            if self.path != route:
                self.send_error(404)
                return
            start, end = 0, size - 1
            range_header = self.headers.get('Range')
            if range_header:
                match = re.fullmatch(r'bytes=(\d+)-(\d*)', range_header)
                if not match:
                    self.send_error(416)
                    return
                start = int(match[1])
                end = int(match[2]) if match[2] else size - 1
                if not 0 <= start <= end < size:
                    self.send_error(416)
                    return
            self.send_response(206 if range_header else 200)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Length', str(end - start + 1))
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('ETag', '"' + receipt['archive_sha256'] + '"')
            if range_header:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            if head:
                return
            try:
                with ARCHIVE.open('rb') as stream:
                    stream.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        block = stream.read(min(4 << 20, remaining))
                        assert block
                        self.wfile.write(block)
                        remaining -= len(block)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.log_message('transfer interrupted; original archive unchanged')

        def do_HEAD(self):
            self.handle_file(True)

        def do_GET(self):
            self.handle_file(False)

    server = ThreadingHTTPServer((host, 0), Handler)
    record = dict(host=host, port=server.server_port, route=route, started_epoch=time.time(),
                  auto_shutdown_seconds=3600, archive_bytes=size, archive_sha256=receipt['archive_sha256'],
                  scope='Only the public pinned weight archive is exposed; no directory listing, credentials, experiment answers, or write endpoint.')
    record_path = record_path or ROOT / 'experiments/evolllama_recovery5_20261115/local_transfer_server.json'
    record_path.parent.mkdir(parents=True, exist_ok=True)
    assert not record_path.exists(), 'Preserve previous transfer service evidence'
    record_path.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record), flush=True)
    timer = threading.Timer(3600, server.shutdown)
    timer.daemon = True
    timer.start()
    try:
        server.serve_forever()
    finally:
        timer.cancel()
        server.server_close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', required=True)
    parser.add_argument('--record', type=Path)
    args = parser.parse_args()
    main(args.host, args.record)
