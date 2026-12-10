"""Local-only tests for verified, resumable checkpoint downloads."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from download_checkpoint import download, verify


class DownloadTests(unittest.TestCase):
    payload = bytes(range(256)) * 1024

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='infen-download-test-')
        self.root = Path(self.temp.name)
        self.expected = {'path': 'test.safetensors', 'size': len(self.payload),
                         'sha256': hashlib.sha256(self.payload).hexdigest()}

    def tearDown(self):
        self.temp.cleanup()

    def test_verify_sha256_and_git_blob(self):
        path = self.root / self.expected['path']
        path.write_bytes(self.payload)
        self.assertEqual(verify(path, self.expected), self.expected['sha256'])
        git = hashlib.sha1(f'blob {len(self.payload)}\0'.encode() + self.payload).hexdigest()
        self.assertEqual(verify(path, {'size': len(self.payload), 'git_blob': git}), self.expected['sha256'])

    def test_existing_corrupt_file_is_preserved(self):
        path = self.root / self.expected['path']
        bad = b'x' * len(self.payload)
        path.write_bytes(bad)
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            download('http://unused.invalid', self.root, self.expected)
        self.assertEqual(path.read_bytes(), bad)

    def test_complete_partial_is_verified_and_renamed_without_network(self):
        partial = self.root / (self.expected['path'] + '.partial')
        partial.write_bytes(self.payload)
        download('http://unused.invalid', self.root, self.expected)
        self.assertEqual((self.root / self.expected['path']).read_bytes(), self.payload)
        self.assertFalse(partial.exists())

    def test_resume_uses_range_and_preserves_prefix(self):
        payload, ranges = self.payload, []
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                value = self.headers['Range']
                ranges.append(value)
                start, end = map(int, value.removeprefix('bytes=').split('-'))
                self.send_response(206)
                self.send_header('Content-Range', f'bytes {start}-{end}/{len(payload)}')
                self.send_header('Content-Length', str(end - start + 1))
                self.end_headers()
                self.wfile.write(payload[start:end + 1])
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            (self.root / (self.expected['path'] + '.partial')).write_bytes(payload[:4096])
            with patch('download_checkpoint.RANGE_BYTES', 32 * 1024):
                receipt = download(f'http://127.0.0.1:{server.server_port}', self.root, self.expected)
            self.assertEqual(ranges, [f'bytes={start}-{min(start + 32*1024 - 1, len(payload) - 1)}'
                                      for start in range(4096, len(payload), 32*1024)])
            self.assertEqual(receipt['sha256'], self.expected['sha256'])
            self.assertEqual((self.root / self.expected['path']).read_bytes(), payload)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_rejects_unsafe_filenames(self):
        for name in ('../escape', 'C:\\escape', 'sub/file', ''):
            with self.assertRaises(ValueError):
                download('http://unused.invalid', self.root, {**self.expected, 'path': name})


if __name__ == '__main__':
    unittest.main()
