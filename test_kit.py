"""Regression tests for port selection and benchmark server cleanup."""
import argparse
import json
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import kit
import compare


class PortTests(unittest.TestCase):
    """Exercise actual localhost TCP sockets."""

    def test_automatic_port(self):
        self.assertGreater(kit.select_port(0), 0)

    def test_active_listener_is_rejected(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            with self.assertRaises(RuntimeError):
                kit.select_port(listener.getsockname()[1])

    def test_reuse_after_connection(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
            listener.listen()
            with socket.create_connection(('127.0.0.1', port)) as client:
                connection, _ = listener.accept()
                connection.close()
                client.recv(1)
        self.assertEqual(kit.select_port(port), port)

    def test_stop_real_child(self):
        process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
        try:
            kit.stop_server(process)
            self.assertIsNotNone(process.returncode)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


class BenchmarkTests(unittest.TestCase):
    """Check that interruption saves metadata and reaps the child."""

    def test_interrupted_benchmark(self):
        args = argparse.Namespace(
            context=4096, repeats=1, port=0, profile='alder-lake-cpu',
            quant='Q2_K', model=None, startup_timeout=5,
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(kit, 'ROOT', Path(directory)), \
                    patch.object(kit, 'server_command', return_value=[
                        sys.executable, '-c', 'import time; time.sleep(60)'
                    ]), \
                    patch.object(kit, 'capture', return_value='test'), \
                    patch.object(kit, 'wait_ready', side_effect=KeyboardInterrupt), \
                    patch.object(kit, 'stop_server', wraps=kit.stop_server) as cleanup:
                with self.assertRaises(KeyboardInterrupt):
                    kit.benchmark(args)
                process = cleanup.call_args.args[0]
                self.assertIsNotNone(process.returncode)
                metadata_path = next(Path(directory).rglob('metadata.json'))
                metadata = json.loads(metadata_path.read_text())
                self.assertEqual(metadata['status'], 'interrupted')
                self.assertEqual(metadata['port'], args.port)
                self.assertTrue(metadata_path.with_name('summary.json').exists())


class ComparisonTests(unittest.TestCase):
    """Only completed runs should enter the comparison export."""

    def test_exclude_incomplete_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for status in ('complete', 'failed', 'interrupted', 'running'):
                folder = root / status
                folder.mkdir()
                metadata = {
                    'status': status, 'hostname': 'test',
                    'profile': 'alder-lake-cpu', 'quant': 'Q2_K',
                    'context': 4096, 'revision': 'test',
                    'command': ['llama-server'],
                }
                (folder / 'metadata.json').write_text(json.dumps(metadata))
                if status == 'complete':
                    summary = [{'workload': 'short', 'samples': 3,
                                'median_prefill_tok_s': 30,
                                'median_decode_tok_s': 6}]
                    (folder / 'summary.json').write_text(json.dumps(summary))
            rows = compare.collect([root])
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['run'], 'complete')


if __name__ == '__main__':
    unittest.main()
