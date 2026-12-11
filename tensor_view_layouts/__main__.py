"""Command line for TVL1."""
import argparse
import sys
from contextlib import ExitStack

from .core import Error, decode_stream, encode_sources
from .io import atomic_output, input_file, json_value, manifest


def run(args):
    identities = set()
    with ExitStack() as stack:
        source = stack.enter_context(input_file(args.source, identities))
        if args.command == 'encode':
            specs, views, paths = manifest(json_value(source), args.source)
            sources = [stack.enter_context(input_file(path, identities)) for path in paths]
            with atomic_output(args.output, identities) as output:
                encode_sources(specs, views, sources, output)
            return
        bundle = decode_stream(source)
        if args.command == 'verify':
            return
        view = bundle.view(args.name)
        if args.slice is not None:
            # The slice option is inline JSON.
            from io import BytesIO

            try:
                axes = json_value(BytesIO(args.slice.encode('utf-8')))
            except UnicodeError:
                raise Error('json-utf8') from None
            if type(axes) is not list:
                raise Error('slice')
            view = view.slice(axes)
        with atomic_output(args.output, identities) as output:
            view.materialize(output)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='tensor_view_layouts')
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('encode', 'verify', 'materialize'):
        sub = commands.add_parser(command)
        sub.add_argument('source')
        if command == 'materialize':
            sub.add_argument('name')
            sub.add_argument('--slice')
        if command != 'verify':
            sub.add_argument('-o', '--output', required=True)
    try:
        run(parser.parse_args(argv))
    except Error as exc:
        print(f'tvl1: {exc}', file=sys.stderr)
        return 1
    except (OSError, UnicodeError) as exc:
        print(f'tvl1: io: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
