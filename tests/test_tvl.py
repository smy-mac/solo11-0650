import io
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from unittest.mock import patch

from tensor_view_layouts import Bundle, Decoder, Error, Storage, View, encode
from tensor_view_layouts.core import decode_stream
from tensor_view_layouts.io import Stdin, atomic_output

GOLD = bytes.fromhex('54564c3101000200010000003a00000006000000000000000201000006000000010100000000000061030000000200000001010000040000007203000000feffffff0000000000000000060000002bfd41380102fffe1234f6c6fe2a')
ROOT = Path(__file__).resolve().parents[1]


def oracle(raw, width, offset, shape, strides, axes=None):
    if axes is None:
        axes = [(0, n, 1) for n in shape]
    result = bytearray()
    coordinates = []

    def walk(axis):
        if axis == len(shape):
            address = offset
            for i in range(len(shape)):
                address += coordinates[i] * strides[i]
            for byte in range(width):
                result.append(raw[address + byte])
            return
        for index in range(*axes[axis]):
            coordinates.append(index)
            walk(axis + 1)
            coordinates.pop()

    walk(0)
    return bytes(result)


def decode(raw):
    return decode_stream(io.BytesIO(raw))


def repaired(packet, start, patch):
    packet = bytearray(packet)
    packet[start:start + len(patch)] = patch
    packet[-4:] = struct.pack('<I', zlib.crc32(packet[:-4]))
    return packet


class ShortIO(io.BytesIO):
    def read(self, size=-1):
        assert 0 <= size <= 65536
        return super().read(min(17, size))

    def write(self, data):
        assert len(data) <= 65536
        return super().write(data[:19])


class CodecTests(unittest.TestCase):
    def test_golden(self):
        self.assertEqual(len(GOLD), 92)
        s = Storage(2, 1, bytes.fromhex('0102fffe1234'))
        package = Bundle([s], {'r': View(s, 4, (3,), (-2,)), 'a': View(s, 0, (3,), (2,))})
        self.assertEqual(encode(package), GOLD)
        output = ShortIO()
        encode(package, output)
        decoded = decode_stream(ShortIO(output.getvalue()))
        self.assertIs(decoded.view('a').storage, decoded.view('r').storage)
        self.assertEqual(decoded.view('r').at([1]), b'\xff\xfe')
        self.assertEqual(decoded.view('a').materialize().hex(), '0102fffe1234')
        self.assertEqual(decoded.view('r').materialize().hex(), '1234fffe0102')

    def test_all_feed_boundaries_and_terminal_reset(self):
        for cut in range(len(GOLD) + 1):
            a, b = Decoder(), Decoder()
            a.feed(GOLD[:cut])
            for byte in GOLD:
                b.feed(bytes([byte]))
            a.feed(GOLD[cut:])
            self.assertEqual(a.finish().view('a').at([0]), b'\x01\x02')
            self.assertEqual(b.finish().view('r').at([0]), b'\x12\x34')
            with self.assertRaisesRegex(Error, 'decoder-terminal'):
                a.feed(b'')
            if cut < len(GOLD):
                a.reset()
                a.feed(GOLD[:cut])
                with self.assertRaisesRegex(Error, f'truncated at {cut}$'):
                    a.finish()
                a.reset()
                self.assertIsNone(a.diagnostic)
                a.feed(GOLD)
                a.finish()

    def test_structural_mutations(self):
        big = Storage(1, 0, bytes(65537))
        directory = encode(Bundle([big], {}))
        empty_axes = encode(Bundle([big], {'v': View(big, 0, (2, 2), (0, 0))}))
        short_meta = struct.pack('<4sHHIIII', b'TVL1', 1, 1, 0, 17, 0, 0)
        short_meta += struct.pack('<BBHIBBHIc', 1, 0, 0, 0, 1, 1, 0, 0, b'v')
        short_meta += struct.pack('<I', zlib.crc32(short_meta))
        samples = [
            ('magic', repaired(GOLD, 0, b'BAD!')),
            ('trailing-data', GOLD + b'x'),
            ('block-crc', repaired(GOLD, 82, b'x')),
            ('package-crc', GOLD[:-1] + b'x'),
            ('dtype', repaired(GOLD, 24, b'\xff')),
            ('storage-reference', repaired(GOLD, 34, b'\x01')),
            ('bounds', repaired(GOLD, 45, struct.pack('<i', 6))),
            ('rank', repaired(GOLD, 33, b'\xff')),
            ('directory', repaired(directory, 52, bytes(4))),
            ('metadata-boundary', short_meta),
            ('elements', repaired(empty_axes, 41, struct.pack('<IiI', 1 << 20, 0, 5))),
            ('budget', repaired(GOLD, 12, struct.pack('<I', 65537))),
        ]
        for category, packet in samples:
            with self.subTest(category=category):
                d = Decoder()
                with self.assertRaisesRegex(Error, category):
                    d.feed(packet)
                    d.finish()
                with self.assertRaisesRegex(Error, 'decoder-terminal'):
                    d.finish()
                d.reset()
                d.feed(GOLD)
                d.finish()

    def test_independent_oracle_and_identity(self):
        for dtype, order, width, pattern in [
            (4, 0, 4, '0100c07f000000800000807f'), (4, 1, 4, '7fc00001800000007f800000'),
            (5, 0, 8, '010000000000f87f0000000000000080'), (5, 1, 8, '7ff80000000000018000000000000000'),
        ]:
            raw = (bytes.fromhex(pattern) * 20000)[:131080]
            s, twin = Storage(dtype, order, raw), Storage(dtype, order, raw)
            offset, shape, strides = 65536, (4, 3, 2), (width * 3, -width, 0)
            axes = [(3, -1, -2), (0, 3, 2), (1, -1, -1)]
            views = {'multi': View(s, offset, shape, strides), 'scalar': View(s, 65536, (), ()),
                     'empty': View(twin, len(raw), (0, 1 << 20), (-width, width))}
            result = decode(encode(Bundle([s, twin], views)))
            v = result.view('multi')
            self.assertIs(v.storage, result.view('scalar').storage)
            self.assertIsNot(v.storage, result.view('empty').storage)
            self.assertEqual(v.storage.data, raw)
            sliced = v.slice(axes)
            self.assertIs(sliced.storage, v.storage)
            self.assertEqual(sliced.materialize(), oracle(raw, width, offset, shape, strides, axes))
            self.assertEqual(v.materialize(), oracle(raw, width, offset, shape, strides))
            self.assertEqual(result.view('scalar').materialize(), oracle(raw, width, 65536, (), ()))
            self.assertEqual(result.view('empty').slice([(-1, -1, -1), (0, 1, 1)]).materialize(), b'')
        self.assertEqual(decode(encode(Bundle([], {}))).storages, ())

    def test_output_budgets_and_short_materialize(self):
        s = Storage(5, 0, b'12345678')
        large = View(s, 0, (1024, 4096), (0, 0))
        writer = ShortIO()
        with self.assertRaisesRegex(Error, 'materialize-size'):
            large.materialize(writer)
        self.assertEqual(writer.getvalue(), b'')
        View(s, 0, (8193,), (0,)).materialize(writer)
        self.assertEqual(writer.getvalue(), s.data * 8193)
        v = View(s, 0, (1,), (8,))
        with self.assertRaisesRegex(Error, 'layout'):
            v.slice([(0, 1, 1 << 31)])
        with self.assertRaisesRegex(Error, 'coordinate'):
            v.at([False])


class CommandTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.env = dict(os.environ, PYTHONPATH=str(ROOT))
        self.command = [sys.executable or str(Path(sys.base_prefix) / "bin" / "python3"), '-B', '-m', 'tensor_view_layouts']

    def cli(self, *args, data=None):
        return subprocess.run(self.command + list(args), cwd=self.directory,
                              env=self.env, input=data, capture_output=True, timeout=10)

    def test_cli_stdin_and_existing_output(self):
        target = self.directory / 'output'
        command = self.command + ['materialize', '-', 'r', '--slice', '[[0,3,2]]', '-o', 'output']
        with subprocess.Popen(command, cwd=self.directory, env=self.env, stdin=subprocess.PIPE,
                              stderr=subprocess.PIPE, bufsize=0) as child:
            try:
                for start in range(0, len(GOLD), 5):
                    child.stdin.write(GOLD[start:start + 5])
                child.stdin.close()
                self.assertEqual(child.wait(timeout=10), 0, child.stderr.read())
            finally:
                if child.poll() is None:
                    child.kill()
        self.assertEqual(target.read_bytes().hex(), '12340102')
        bad = self.cli('materialize', '-', 'r', '-o', 'output', data=GOLD + b'x')
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn(b'trailing-data at 92', bad.stderr)
        self.assertEqual(target.read_bytes().hex(), '12340102')
        self.assertEqual(self.cli('verify', '-', data=GOLD).returncode, 0)

    def test_manifest_and_publication_rejections(self):
        raw = self.directory / 'input'
        raw.write_bytes(b'old')
        target = self.directory / 'output'
        target.write_bytes(b'old')
        spec = self.directory / 'spec'
        for invalid in (b'{"views":[],"views":[]}', b'[' * 10000, b' ' * 262145,
                        b'{"views":[],"storages":[{"dtype":true,"order":0,"size":3,"path":"input"}]}'):
            spec.write_bytes(invalid)
            self.assertNotEqual(self.cli('encode', 'spec', '-o', 'output').returncode, 0)
            self.assertEqual(target.read_bytes(), b'old')
        value = {'storages': [{'dtype': 1, 'order': 0, 'size': 3, 'path': 'input'}], 'views': []}
        spec.write_text(json.dumps(value))
        self.assertIn(b'target-input', self.cli('encode', 'spec', '-o', 'input').stderr)
        (self.directory / 'link').symlink_to(target)
        self.assertIn(b'target-type', self.cli('encode', 'spec', '-o', 'link').stderr)
        value['storages'][0]['path'] = '-'
        spec.write_text(json.dumps(value))
        self.assertIn(b'raw-length', self.cli('encode', 'spec', '-o', 'output', data=b'xxxx').stderr)
        self.assertEqual(target.read_bytes(), b'old')
        res = self.cli('encode', 'spec', '-o', 'output', data=b'new')
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(decode(target.read_bytes()).storages[0].data, b'new')

    def test_file_and_directory_sync_failures(self):
        target = self.directory / 'output'
        target.write_bytes(b'old')
        sync = os.fsync
        for fail_directory in (False, True):
            calls = []

            def fail_sync(fd):
                is_directory = stat.S_ISDIR(os.fstat(fd).st_mode)
                calls.append(is_directory)
                if is_directory == fail_directory:
                    raise OSError('injected fsync failure')
                sync(fd)

            expected = Error if fail_directory else OSError
            message = 'publication-unconfirmed' if fail_directory else 'injected fsync failure'
            with patch('tensor_view_layouts.io.os.fsync', side_effect=fail_sync):
                with self.assertRaisesRegex(expected, message):
                    with atomic_output(target, set()) as output:
                        output.write(b'new')
            self.assertEqual(calls, [False, True] if fail_directory else [False])
            self.assertEqual(target.read_bytes(), b'new' if fail_directory else b'old')
            self.assertEqual(list(self.directory.glob('.tvl1-*.pending')), [])

    def test_stalled_stdin_deadline(self):
        read, write = os.pipe()
        try:
            with os.fdopen(read, 'rb', buffering=0) as source:
                with patch('tensor_view_layouts.io.sys.stdin', source):
                    reader = Stdin()
                with patch('tensor_view_layouts.io.time.monotonic', return_value=reader.deadline - .01):
                    with self.assertRaisesRegex(Error, 'stdin-timeout'):
                        reader.read(65536)
                os.write(write, b'x')
                with patch('tensor_view_layouts.io.time.monotonic', return_value=reader.deadline):
                    with self.assertRaisesRegex(Error, 'stdin-timeout'):
                        reader.read(65536)
        finally:
            os.close(write)
