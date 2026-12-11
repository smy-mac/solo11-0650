"""TVL1 layouts and streaming wire codec."""
import math
import re
import struct
import tempfile
import zlib
from dataclasses import dataclass
from types import MappingProxyType

CHUNK = 65536
LIMIT = 16 * 1024 * 1024
WIDTHS = {1: 1, 2: 2, 3: 4, 4: 4, 5: 8}
HEADER = struct.Struct('<4sHHIIII')
STORAGE = struct.Struct('<BBHI')
VIEW = struct.Struct('<BBHI')
AXIS = struct.Struct('<Ii')
BLOCK = struct.Struct('<HHIII')
U32 = struct.Struct('<I')
NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]{0,31}', re.ASCII)


class Error(ValueError):
    def __init__(self, category, offset=None):
        self.category = category
        self.offset = offset
        super().__init__(category if offset is None else f'{category} at {offset}')


def integer(value, lower, upper):
    return type(value) is int and lower <= value <= upper


def storage_width(dtype, order, size, position=None):
    if not integer(dtype, 1, 5) or not integer(order, 0, int(dtype != 1)):
        raise Error('dtype', position)
    width = WIDTHS[dtype]
    if not integer(size, 0, LIMIT) or size % width:
        raise Error('storage-size', position)
    return width


def layout(size, width, offset, shape, strides, position=None):
    if len(shape) != len(strides) or len(shape) > 8:
        raise Error('rank', position)
    if not all(integer(n, 0, 1 << 20) for n in shape):
        raise Error('axis', position)
    if not integer(offset, 0, size) or offset % width or any(
        not integer(s, -(1 << 31), (1 << 31) - 1) or s % width for s in strides
    ):
        raise Error('layout', position)
    count = math.prod(shape)
    if count > 1 << 22:
        raise Error('elements', position)
    if count:
        spans = [(n - 1) * s for n, s in zip(shape, strides)]
        if offset + sum(min(0, s) for s in spans) < 0 or (
            offset + sum(max(0, s) for s in spans) + width > size
        ):
            raise Error('bounds', position)
    return count


@dataclass(frozen=True, slots=True, eq=False)
class Storage:
    dtype: int
    order: int
    data: bytes

    def __post_init__(self):
        if type(self.data) is not bytes:
            raise Error('storage-data')
        storage_width(self.dtype, self.order, len(self.data))

    @property
    def width(self):
        return WIDTHS[self.dtype]


@dataclass(frozen=True, slots=True)
class View:
    storage: Storage
    offset: int
    shape: tuple
    strides: tuple

    def __post_init__(self):
        object.__setattr__(self, 'shape', tuple(self.shape))
        object.__setattr__(self, 'strides', tuple(self.strides))
        layout(len(self.storage.data), self.storage.width, self.offset, self.shape, self.strides)

    def at(self, coordinates):
        coordinates = tuple(coordinates)
        if len(coordinates) != len(self.shape) or any(
            not integer(i, 0, n - 1) for i, n in zip(coordinates, self.shape)
        ):
            raise Error('coordinate')
        start = self.offset + sum(i * s for i, s in zip(coordinates, self.strides))
        return self.storage.data[start:start + self.storage.width]

    def slice(self, axes):
        axes = tuple(axes)
        if len(axes) != len(self.shape):
            raise Error('slice')
        offset = self.offset
        shape, strides = [], []
        for triple, n, stride in zip(axes, self.shape, self.strides):
            if not isinstance(triple, (list, tuple)) or len(triple) != 3 or any(
                type(v) is not int for v in triple
            ):
                raise Error('slice')
            start, stop, step = triple
            low, high = (0, n) if step > 0 else (-1, n - 1)
            if not step or not (low <= start <= high and low <= stop <= high):
                raise Error('slice')
            shape.append(len(range(start, stop, step)))
            strides.append(stride * step)
            offset += start * stride
        return View(self.storage, offset if all(shape) else self.offset, shape, strides)

    def materialize(self, receiver=None):
        count = math.prod(self.shape)
        width = self.storage.width
        if count * width > LIMIT:
            raise Error('materialize-size')
        if not count:
            return b'' if receiver is None else None
        result = bytearray()
        data = self.storage.data

        def addresses(axis, base):
            if axis == len(self.shape):
                yield base
                return
            stride = self.strides[axis]
            for index in range(self.shape[axis]):
                yield from addresses(axis + 1, base + index * stride)

        for address in addresses(0, self.offset):
            result.extend(data[address:address + width])
            if receiver is not None and len(result) == CHUNK:
                write_all(receiver, result)
                result.clear()
        if receiver is None:
            return bytes(result)
        if result:
            write_all(receiver, result)
        return None


@dataclass(frozen=True, slots=True)
class Bundle:
    storages: tuple
    views: object

    def __post_init__(self):
        object.__setattr__(self, 'storages', tuple(self.storages))
        object.__setattr__(self, 'views', MappingProxyType(dict(self.views)))

    def view(self, name):
        try:
            return self.views[name]
        except KeyError:
            raise Error('view-name') from None


def write_all(receiver, data):
    view = memoryview(data)
    for start in range(0, len(view), CHUNK):
        piece = view[start:start + CHUNK]
        while piece:
            written = receiver.write(piece)
            if not integer(written, 1, len(piece)):
                raise Error('write')
            piece = piece[written:]


def read_exact(source, size, offset):
    data = bytearray()
    while len(data) < size:
        piece = source.read(min(CHUNK, size - len(data)))
        if not piece:
            raise Error('truncated', offset + len(data))
        data.extend(piece)
    return data


def blocks(specs):
    for index, (_, _, size) in enumerate(specs):
        for start in range(0, size, CHUNK):
            yield index, start, min(CHUNK, size - start)


def budgets(ns, nv, nb, meta, payload):
    if ns > 64 or nv > 256 or nb > 320 or meta > CHUNK or payload > LIMIT:
        raise Error('budget', 4)


def encode_sources(specs, views, sources, receiver):
    """Encode pre-opened raw sources after validating their declared layouts."""
    budgets(len(specs), len(views), 0, 0, sum(size for _, _, size in specs))
    metadata = bytearray()
    widths = []
    for dtype, order, size in specs:
        widths.append(storage_width(dtype, order, size))
        metadata.extend(STORAGE.pack(dtype, order, 0, size))
    if any(type(name) is not str or not NAME.fullmatch(name) for name in views):
        raise Error('name')
    for name, (index, offset, shape, strides) in sorted(views.items()):
        if not integer(index, 0, len(specs) - 1):
            raise Error('storage-reference')
        layout(specs[index][2], widths[index], offset, shape, strides)
        metadata.extend(VIEW.pack(len(name), len(shape), index, offset))
        metadata.extend(name.encode('ascii'))
        for n, stride in zip(shape, strides):
            metadata.extend(AXIS.pack(n, stride))
    directory = list(blocks(specs))
    total = sum(size for _, _, size in specs)
    budgets(len(specs), len(views), len(directory), len(metadata) + BLOCK.size * len(directory), total)
    with tempfile.TemporaryFile() as spool:
        entries = iter(directory)
        for index, (source, (_, _, size)) in enumerate(zip(sources, specs, strict=True)):
            for _ in range(0, size, CHUNK):
                _, start, length = next(entries)
                piece = read_exact(source, length, start)
                metadata.extend(BLOCK.pack(index, 0, start, length, zlib.crc32(piece)))
                write_all(spool, piece)
            if source.read(1):
                raise Error('raw-length', size)
        header = HEADER.pack(b'TVL1', len(specs), len(views), len(directory), len(metadata), total, 0)
        crc = zlib.crc32(metadata, zlib.crc32(header))
        write_all(receiver, header)
        write_all(receiver, metadata)
        spool.seek(0)
        while piece := spool.read(CHUNK):
            crc = zlib.crc32(piece, crc)
            write_all(receiver, piece)
        write_all(receiver, U32.pack(crc))


def encode(bundle, receiver=None):
    """Serialize a Bundle to bytes or to a binary file-like receiver."""
    from io import BytesIO

    ids = {storage: index for index, storage in enumerate(bundle.storages)}
    if len(ids) != len(bundle.storages):
        raise Error('storage-identity')
    try:
        views = {name: (ids[v.storage], v.offset, v.shape, v.strides) for name, v in bundle.views.items()}
    except KeyError:
        raise Error('storage-reference') from None
    specs = [(s.dtype, s.order, len(s.data)) for s in bundle.storages]
    output = BytesIO() if receiver is None else receiver
    encode_sources(specs, views, (BytesIO(s.data) for s in bundle.storages), output)
    return output.getvalue() if receiver is None else None


def tables(data, ns, nv, nb, payload):
    cursor = 0

    def take(size):
        nonlocal cursor
        start = cursor
        if size > len(data) - start:
            raise Error('metadata-boundary', HEADER.size + start)
        cursor += size
        return data[start:cursor]

    specs, widths = [], []
    for _ in range(ns):
        position = HEADER.size + cursor
        dtype, order, reserved, size = STORAGE.unpack(take(STORAGE.size))
        if reserved:
            raise Error('reserved', position + 2)
        widths.append(storage_width(dtype, order, size, position))
        specs.append((dtype, order, size))
    if sum(size for _, _, size in specs) != payload:
        raise Error('payload-size', 16)
    views = {}
    previous = b''
    for _ in range(nv):
        position = HEADER.size + cursor
        length, rank, index, offset = VIEW.unpack(take(VIEW.size))
        if not 1 <= length <= 32:
            raise Error('name', position)
        if rank > 8:
            raise Error('rank', position + 1)
        if index >= ns:
            raise Error('storage-reference', position + 2)
        encoded = bytes(take(length))
        name = encoded.decode('ascii', errors='replace')
        if encoded <= previous or not NAME.fullmatch(name):
            raise Error('name', position + VIEW.size)
        previous = encoded
        axes = list(AXIS.iter_unpack(take(rank * AXIS.size)))
        shape = tuple(n for n, _ in axes)
        strides = tuple(s for _, s in axes)
        layout(specs[index][2], widths[index], offset, shape, strides, position + 4)
        views[name] = index, offset, shape, strides
    expected = list(blocks(specs))
    if len(expected) != nb:
        raise Error('block-count', 8)
    directory = []
    for descriptor in expected:
        position = HEADER.size + cursor
        index, reserved, start, length, crc = BLOCK.unpack(take(BLOCK.size))
        if reserved or (index, start, length) != descriptor:
            raise Error('directory', position)
        directory.append((index, length, crc))
    if cursor != len(data):
        raise Error('metadata-length', HEADER.size + cursor)
    return specs, views, directory


class Decoder:
    """Incremental decoder. Call finish only after the transport reports EOF."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._stop()
        self.diagnostic = None
        self._position = 0
        self._buffer = bytearray()
        self._parser = self._parse()
        self._need = next(self._parser)

    def _stop(self):
        parser = getattr(self, '_parser', None)
        if parser is not None:
            parser.close()
        self._parser = self._buffer = self._result = None
        self._need = 0

    def _parse(self):
        header = yield HEADER.size
        magic, ns, nv, nb, meta, payload, reserved = HEADER.unpack(header)
        if magic != b'TVL1':
            raise Error('magic', 0)
        if reserved:
            raise Error('reserved', 20)
        budgets(ns, nv, nb, meta, payload)
        if ns * STORAGE.size + nv * (VIEW.size + 1) + nb * BLOCK.size > meta:
            raise Error('metadata-boundary', 12)
        metadata = (yield meta) if meta else b''
        specs, views, directory = tables(metadata, ns, nv, nb, payload)
        crc = zlib.crc32(metadata, zlib.crc32(header))
        raw = [bytearray() for _ in specs]
        for index, length, expected in directory:
            block = yield length
            if zlib.crc32(block) != expected:
                raise Error('block-crc', self._position - length)
            crc = zlib.crc32(block, crc)
            raw[index].extend(block)
        trailer = yield U32.size
        if U32.unpack(trailer)[0] != crc:
            raise Error('package-crc', self._position - U32.size)
        return specs, views, raw

    def feed(self, data):
        if self._parser is None:
            raise Error('decoder-terminal')
        try:
            data = memoryview(data).cast('B')
            cursor = 0
            while cursor < len(data):
                if self._need == 0:
                    raise Error('trailing-data', self._position)
                count = min(self._need - len(self._buffer), len(data) - cursor)
                self._buffer.extend(data[cursor:cursor + count])
                cursor += count
                self._position += count
                if len(self._buffer) == self._need:
                    piece, self._buffer = self._buffer, bytearray()
                    try:
                        self._need = self._parser.send(piece)
                    except StopIteration as done:
                        self._result = done.value
                        self._need = 0
        except BaseException as exc:
            self.diagnostic = str(exc)
            self._stop()
            raise

    def finish(self):
        if self._parser is None:
            raise Error('decoder-terminal')
        try:
            if self._need:
                raise Error('truncated', self._position)
            specs, views, raw = self._result
            storages = tuple(Storage(dtype, order, bytes(data)) for (dtype, order, _), data in zip(specs, raw))
            return Bundle(storages, {
                name: View(storages[index], offset, shape, strides)
                for name, (index, offset, shape, strides) in views.items()
            })
        except BaseException as exc:
            self.diagnostic = str(exc)
            raise
        finally:
            self._stop()


def decode_stream(source):
    decoder = Decoder()
    while piece := source.read(CHUNK):
        decoder.feed(piece)
    return decoder.finish()
