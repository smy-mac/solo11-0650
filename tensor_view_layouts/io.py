"""Bounded manifest input and durable local publication."""
import fcntl
import hashlib
import json
import os
import select
import stat
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from .core import CHUNK, Error, integer, storage_width

JSON_LIMIT = 256 * 1024
PREFIX = '.tvl1-'


class Stdin:
    def fileno(self):
        return self.fd

    def __init__(self):
        self.fd = sys.stdin.fileno()
        self.deadline = time.monotonic() + 90

    def read(self, size):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0 or not select.select([self.fd], [], [], remaining)[0]:
            raise Error('stdin-timeout')
        return os.read(self.fd, size)


def fingerprint(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class CheckedInput:
    def __init__(self, file, initial):
        self.file = file
        self.initial = initial

    def read(self, size):
        data = self.file.read(size)
        if not data and fingerprint(os.fstat(self.file.fileno())) != fingerprint(self.initial):
            raise Error('unstable-input')
        return data


@contextmanager
def input_file(path, identities):
    if path == '-':
        source = Stdin()
        info = os.fstat(source.fd)
        if stat.S_ISREG(info.st_mode):
            identities.add((info.st_dev, info.st_ino))
            source = CheckedInput(source, info)
        yield source
        return
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb', buffering=0) as file:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise Error('input-type')
        identities.add((info.st_dev, info.st_ino))
        yield CheckedInput(file, info)


def unique_object(fields):
    result = {}
    for key, value in fields:
        if key in result:
            raise Error('duplicate-key')
        result[key] = value
    return result


def json_value(source):
    data = bytearray()
    depth = 0
    quoted = escaped = False
    while piece := source.read(min(CHUNK, JSON_LIMIT + 1 - len(data))):
        if len(data) + len(piece) > JSON_LIMIT:
            raise Error('json-size', JSON_LIMIT)
        for offset, char in enumerate(piece, len(data)):
            if quoted:
                if escaped:
                    escaped = False
                elif char == 92:
                    escaped = True
                elif char == 34:
                    quoted = False
            elif char == 34:
                quoted = True
            elif char in (91, 123):
                depth += 1
                if depth > 6:
                    raise Error('json-depth', offset)
            elif char in (93, 125):
                depth -= 1
                if depth < 0:
                    raise Error('json', offset)
        data.extend(piece)
    try:
        text = data.decode('utf-8')
        return json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid_constant,
                          parse_int=json_integer)
    except Error:
        raise
    except UnicodeDecodeError as exc:
        raise Error('json-utf8', exc.start) from None
    except json.JSONDecodeError as exc:
        raise Error('json', len(text[:exc.pos].encode('utf-8'))) from None
    except ValueError:
        raise Error('json') from None


def invalid_constant(_):
    raise Error('json-number')


def json_integer(text):
    # The largest meaningful step for a nonzero stride fits i32. Preserve
    # arbitrarily large steps for broadcast axes without changing int limits.
    digits = text.removeprefix('-')
    if len(digits) <= 100:
        return int(text)
    # All consumers only distinguish sign once magnitude exceeds wire bounds.
    result = 1 << 64
    return -result if text.startswith('-') else result


def fields(value, keys):
    if type(value) is not dict or value.keys() != set(keys.split()):
        raise Error('manifest-fields')


def manifest(value, spec_path):
    fields(value, 'storages views')
    storages, views = value['storages'], value['views']
    if type(storages) is not list or type(views) is not list:
        raise Error('manifest-type')
    if len(storages) > 64 or len(views) > 256:
        raise Error('budget')
    paths, specs, layouts = [], [], {}
    for entry in storages:
        fields(entry, 'dtype order size path')
        spec = entry['dtype'], entry['order'], entry['size']
        storage_width(*spec)
        path = entry['path']
        if type(path) is not str or not path or '\0' in path:
            raise Error('path')
        paths.append(path)
        specs.append(spec)
    if paths.count('-') + (spec_path == '-') > 1:
        raise Error('stdin-conflict')
    for entry in views:
        fields(entry, 'name storage offset shape strides')
        name, index, offset, shape, strides = (entry[key] for key in ('name', 'storage', 'offset', 'shape', 'strides'))
        if type(name) is not str or name in layouts:
            raise Error('name')
        if type(shape) is not list or type(strides) is not list:
            raise Error('layout')
        if not integer(index, 0, len(specs) - 1):
            raise Error('storage-reference')
        layouts[name] = index, offset, shape, strides
    return specs, layouts, paths


def target_info(directory, name, identities):
    try:
        info = os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(info.st_mode):
        raise Error('target-type')
    if (info.st_dev, info.st_ino) in identities:
        raise Error('target-input')


def private_file(info):
    return (stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
            and info.st_nlink == 1 and not info.st_mode & 0o077)


@contextmanager
def atomic_output(path, identities):
    target = Path(path)
    name = target.name
    if not name or name.startswith(PREFIX):
        raise Error('target-name')
    digest = hashlib.sha256(os.fsencode(name)).hexdigest()
    lock_name = PREFIX + digest + '.lock'
    pending = PREFIX + digest + '.pending'
    directory = os.open(target.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        flags = os.O_NOFOLLOW | os.O_NONBLOCK
        lock = os.open(lock_name, os.O_CREAT | os.O_RDWR | flags, 0o600, dir_fd=directory)
        try:
            if not private_file(os.fstat(lock)):
                raise Error('lock-type')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Error('target-busy') from None
            target_info(directory, name, identities)
            try:
                stale = os.stat(pending, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if not private_file(stale) or (stale.st_dev, stale.st_ino) in identities:
                    raise Error('staging-type')
                os.unlink(pending, dir_fd=directory)
            fd = os.open(pending, os.O_CREAT | os.O_EXCL | os.O_WRONLY | flags, 0o600, dir_fd=directory)
            published = False
            try:
                with os.fdopen(fd, 'wb', buffering=0) as file:
                    yield file
                    os.fsync(file.fileno())
                target_info(directory, name, identities)
                os.replace(pending, name, src_dir_fd=directory, dst_dir_fd=directory)
                published = True
                try:
                    os.fsync(directory)
                except OSError as exc:
                    raise Error('publication-unconfirmed') from exc
            finally:
                if not published:
                    os.unlink(pending, dir_fd=directory)
        finally:
            os.close(lock)
    finally:
        os.close(directory)
