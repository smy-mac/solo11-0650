"""Offline TVL1 correctness, crash recovery and process measurements."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import select
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable or str(Path(sys.base_prefix) / 'bin' / 'python3')
SEED, SIZE, RECORDS = 27183, 1 << 20, 8
AXES = [(0, 2, 1), (17, 529, 1)]
SHAPE, STRIDES, OFFSET = (2, 1024), (8192, -2), 66560
LIMITS = {'cpus': 2, 'memory_mb': 2048, 'pids': 128}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def cli_assertions(root, scratch):
    env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(scratch))
    compile_command = [PYTHON, '-B', '-c',
                       'from pathlib import Path; '
                       '[compile(p.read_bytes(), str(p), "exec") for p in Path(".").rglob("*.py")]']
    test_command = [PYTHON, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v']
    commands = []
    for command in (compile_command, test_command):
        run = subprocess.run(command, cwd=root, env=env, capture_output=True, timeout=90)
        stdout, stderr = (stream.decode('utf-8', 'replace') for stream in (run.stdout, run.stderr))
        print(stdout, end='', flush=True)
        print(stderr, end='', file=sys.stderr, flush=True)
        require(run.returncode == 0, f'command failed: {command}')
        commands.append(dict(command=command, stdout=stdout, stderr=stderr, exit_status=run.returncode))
    return commands


def prepare(scratch):
    rng = random.Random(SEED)
    inputs = []
    for worker in range(2):
        group = []
        for index in range(RECORDS):
            raw = rng.randbytes(SIZE)
            path = scratch / f'input-{worker}-{index}.raw'
            path.write_bytes(raw)
            group.append((path, hashlib.sha256(raw).hexdigest()))
        inputs.append(group)
    return inputs


def worker(directory, inputs, waiting, gate):
    from tensor_view_layouts.core import decode_stream, encode_sources
    from tensor_view_layouts.io import atomic_output, input_file
    from test_tvl import oracle

    os.chdir(directory)
    os.write(waiting, b'R')
    os.close(waiting)
    require(os.read(gate, 1) == b'G', 'missing start token')
    os.close(gate)
    start = time.monotonic()
    results = []
    specs = [(2, 1, SIZE)]
    views = {'forward': (0, 0, (SIZE // 2,), (2,)), 'reverse': (0, OFFSET, SHAPE, STRIDES)}
    for index, (path, _) in enumerate(inputs):
        identities = set()
        output = f'{index}.tvl'
        with input_file(str(path), identities) as raw, atomic_output(output, identities) as sink:
            encode_sources(specs, views, [raw], sink)
        with input_file(output, set()) as source:
            bundle = decode_stream(source)
        sliced = bundle.view('reverse').slice(AXES)
        results.append((bundle, sliced, sliced.materialize()))
    end = time.monotonic()
    for (path, digest), (bundle, sliced, actual) in zip(inputs, results, strict=True):
        raw = path.read_bytes()
        reference = oracle(raw, 2, OFFSET, SHAPE, STRIDES, AXES)
        require(hashlib.sha256(raw).hexdigest() == digest, 'input changed')
        require(len(actual) <= 4096 and actual == reference, 'slice bytes differ from oracle')
        require(bundle.storages[0].data == raw, 'storage bytes differ')
        require(sliced.storage is bundle.view('forward').storage is bundle.view('reverse').storage,
                'storage alias missing')
    Path('result.json').write_text(json.dumps({'start': start, 'end': end}))


def collect(pending, deadline):
    results = {}
    while pending and time.monotonic() < deadline:
        for pid in tuple(pending):
            found, status, usage = os.wait4(pid, os.WNOHANG)
            if found:
                pending.remove(pid)
                require(os.waitstatus_to_exitcode(status) == 0, f'worker {pid} failed with wait status {status}')
                results[pid] = usage.ru_maxrss
        if pending:
            time.sleep(0.005)
    require(not pending, 'worker deadline exceeded')
    return results


def round_run(directory, inputs):
    deadline = time.monotonic() + 90
    gate_read, gate_write = os.pipe()
    ready_read, ready_write = os.pipe()
    pending, participants = set(), []
    try:
        for index in range(2):
            working = directory / str(index)
            working.mkdir(parents=True)
            pid = os.fork()
            if pid == 0:
                try:
                    os.close(gate_write)
                    os.close(ready_read)
                    worker(working, inputs[index], ready_write, gate_read)
                except BaseException:
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
            pending.add(pid)
            participants.append((pid, working))
        os.close(ready_write)
        ready_write = None
        ready = b''
        while len(ready) < 2:
            require(bool(select.select([ready_read], [], [], max(0, deadline - time.monotonic()))[0]),
                    'worker startup timeout')
            chunk = os.read(ready_read, 2 - len(ready))
            require(bool(chunk), 'worker exited before readiness')
            ready += chunk
        require(ready == b'RR', 'invalid start barrier')
        release = time.monotonic()
        os.write(gate_write, b'GG')
        usages = collect(pending, deadline)
        timings = [json.loads((path / 'result.json').read_text()) for _, path in participants]
        overlap = min(r['end'] for r in timings) - max(r['start'] for r in timings)
        wall = max(r['end'] for r in timings) - release
        require(overlap > 0 and math.isfinite(wall) and wall > 0, 'work intervals must overlap')
        scale = {'Linux': 1, 'Darwin': 1024}.get(platform.system())
        require(scale is not None and all(value > 0 for value in usages.values()), 'RSS unavailable')
        return {'seconds': wall, 'throughput': 2 * RECORDS / wall, 'overlap_seconds': overlap,
                'workers': [dict(pid=pid, peak_rss_kib=usages[pid] / scale, **timing)
                            for (pid, _), timing in zip(participants, timings, strict=True)]}
    finally:
        for descriptor in (ready_read, ready_write, gate_read, gate_write):
            if descriptor is not None:
                os.close(descriptor)
        for pid in pending:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for pid in pending:
            os.wait4(pid, 0)


# Loaded only by the recovery subprocess. The wrapper pauses after production
# has written the first payload block to its actual atomic staging file.
CRASH_PROGRAM = '''
import os, signal, sys
from tensor_view_layouts import __main__ as cli
original = cli.encode_sources
class PausedOutput:
    def __init__(self, output):
        self.output, self.total = output, 0
    def write(self, data):
        written = self.output.write(data)
        self.total += written
        if self.total >= 65536:
            os.write(1, b"R")
            signal.pause()
        return written
def encode(specs, views, sources, output):
    original(specs, views, sources, PausedOutput(output))
cli.encode_sources = encode
sys.exit(cli.main(sys.argv[1:]))
'''


def recovery(directory, root, raw_path):
    from tensor_view_layouts.core import decode_stream
    from test_tvl import oracle

    directory.mkdir()
    target = directory / 'output.tvl'
    old = b'previous committed output\n'
    target.write_bytes(old)
    spec = {'storages': [dict(dtype=2, order=1, size=SIZE, path=str(raw_path))],
            'views': [dict(name='v', storage=0, offset=OFFSET, shape=SHAPE, strides=STRIDES)]}
    (directory / 'spec.json').write_text(json.dumps(spec))
    env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE='1')
    args = ['encode', 'spec.json', '-o', target.name]
    normal = [PYTHON, '-B', '-m', 'tensor_view_layouts']
    crash = [PYTHON, '-B', '-c', CRASH_PROGRAM, *args]
    with subprocess.Popen(crash, cwd=directory, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, bufsize=0) as child:
        try:
            require(bool(select.select([child.stdout], [], [], 10)[0]) and child.stdout.read(1) == b'R',
                    'missing staging write barrier')
            pending = list(directory.glob('.tvl1-*.pending'))
            require(len(pending) == 1 and pending[0].stat().st_size > 65536, 'staging block missing')
            busy = subprocess.run(normal + args, cwd=directory, env=env, capture_output=True, timeout=10)
            require(busy.returncode != 0 and b'target-busy' in busy.stderr, 'cooperating writer bypassed lock')
            child.kill()
            stdout, stderr = child.communicate(timeout=10)
            require(child.returncode == -signal.SIGKILL, 'wrong termination signal')
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)
    require(target.read_bytes() == old and pending[0].exists(), 'kill changed committed output or lost staging')
    rows = [dict(command=crash, pid=child.pid, exit_status=child.returncode,
                 stdout=(b'R' + stdout).decode(), stderr=stderr.decode())]
    for argv in (normal + args, normal + ['verify', target.name],
                 normal + ['materialize', target.name, 'v', '--slice', json.dumps(AXES), '-o', 'slice.raw']):
        run = subprocess.run(argv, cwd=directory, env=env, capture_output=True, timeout=10)
        require(run.returncode == 0, f'restart failed: {run.stderr!r}')
        rows.append(dict(command=argv, exit_status=run.returncode, stdout=run.stdout.decode(), stderr=run.stderr.decode()))
    raw = raw_path.read_bytes()
    with target.open('rb') as source:
        bundle = decode_stream(source)
    require(bundle.view('v').storage.data == raw, 'recovered package differs')
    require((directory / 'slice.raw').read_bytes() == oracle(raw, 2, OFFSET, SHAPE, STRIDES, AXES),
            'recovered slice differs')
    require(not list(directory.glob('.tvl1-*.pending')), 'restart left staging file')
    return {'commands': rows, 'lock_contention': dict(command=normal + args, exit_status=busy.returncode,
            stdout=busy.stdout.decode(), stderr=busy.stderr.decode()), 'prior_output_preserved': True}


def environment():
    def limit(name):
        try:
            return (Path('/sys/fs/cgroup') / name).read_text().strip()
        except OSError:
            return 'unknown'

    return {'machine': platform.node(), 'architecture': platform.machine(), 'process_platform': platform.platform(),
            'host_platform': 'unknown', 'image_id': 'unknown', 'image_name': 'unknown',
            'python': platform.python_version(), 'python_executable': PYTHON,
            'expected_limits': LIMITS, 'observed_cgroup': {name: limit(name) for name in
                       ('cpu.max', 'memory.max', 'pids.max')}, 'network': 'no network used; isolation unknown',
            'target_runner_execution': 'unknown'}


def verify(scratch):
    sys.path.insert(0, str(ROOT))
    import tensor_view_layouts

    require(Path(tensor_view_layouts.__file__).resolve().is_relative_to(ROOT), 'wrong repository import')
    source = scratch / 'source'
    source.mkdir()
    for folder in ('tensor_view_layouts', 'tests', 'tools'):
        shutil.copytree(ROOT / folder, source / folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for doc in ('README.md', 'FORMAT.md'):
        shutil.copy2(ROOT / doc, source / doc)
    sys.path[:0] = [str(source), str(source / 'tests')]
    del sys.modules['tensor_view_layouts.core'], sys.modules['tensor_view_layouts']
    import tensor_view_layouts as snapshot

    require(Path(snapshot.__file__).resolve().is_relative_to(source), 'wrong snapshot import')
    tempfile.tempdir = str(scratch)
    os.environ['TMPDIR'] = str(scratch)
    commands = cli_assertions(source, scratch)
    inputs = prepare(scratch)
    crash = recovery(scratch / 'recovery', source, inputs[0][0][0])
    rounds = [round_run(scratch / f'round-{n}', inputs) for n in range(4)]
    official = rounds[1:]
    throughput = statistics.median(row['throughput'] for row in official)
    rss = max(p['peak_rss_kib'] for row in official for p in row['workers'])
    return {
        'kind': 'systems-baseline-v1',
        'workload': {'records': 2 * RECORDS, 'concurrency': 2, 'warmup': 1, 'repetitions': 3, 'seed': SEED,
                     'bytes_per_storage': SIZE, 'packs_per_worker': RECORDS, 'slice_bytes': 2048,
                     'input_generation': 'random.Random(seed).randbytes(1048576), worker order then pack order',
                     'input_sha256': [[digest for _, digest in group] for group in inputs]},
        'checks': [{'name': name, 'passed': True} for name in (
            'normal: compilation, golden bytes, independent oracle and CLI round trip',
            'concurrent: two independent overlapping workers per round, bytes and aliases verified',
            'abnormal: malformed inputs, truncation, output budgets, terminal decoder and writer contention',
            'recovery: synchronized SIGKILL during file write, prior output and restart verified')],
        'measurements': [{'name': 'throughput', 'value': throughput, 'unit': 'packs/s'},
                         {'name': 'peak_rss', 'value': rss, 'unit': 'KiB'}],
        'rss_scope': 'Maximum OS wait4 ru_maxrss across six exact measured worker PIDs; Linux KiB, Darwin bytes / 1024',
        'rounds': rounds, 'commands': commands, 'recovery': crash, 'environment': environment(),
        'command': ['python3', '-B', 'tools/verify_baseline.py'], 'exit_status': 0,
        'imports': {'repository': str(Path(tensor_view_layouts.__file__).resolve()), 'snapshot': str(snapshot.__file__)},
    }


def timeout(_signal, _frame):
    raise TimeoutError('600 second baseline deadline exceeded')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path)
    args = parser.parse_args()
    report_dir = args.report_dir.resolve() if args.report_dir else None
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(600)
    try:
        with tempfile.TemporaryDirectory(prefix='tvl-baseline-') as tmp:
            report = verify(Path(tmp))
        payload = json.dumps(report, ensure_ascii=False, allow_nan=False)
        if report_dir:
            report_dir.mkdir(parents=True, exist_ok=True)
            (report_dir / 'baseline.json').write_text(payload + '\n', encoding='utf-8')
            (report_dir / 'baseline.sha256').write_text(hashlib.sha256((payload + '\n').encode()).hexdigest() + '\n')
            for stream in ('stdout', 'stderr'):
                (report_dir / f'commands.{stream}.log').write_text(''.join(row[stream] for row in report['commands']))
        print(payload, flush=True)
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    main()
