"""Apply the narrow Brax fluid/JAX clip keyword compatibility fix, with backup."""
import argparse
import ast
import importlib.util
from pathlib import Path


def patched_source(source):
    old = 'a_min=1e-12'
    if old not in source:
        calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == 'clip']
        if any(kw.arg in ('a_min', 'a_max') for node in calls for kw in node.keywords):
            raise ValueError('Different legacy clip call found; inspect this Brax version manually')
        return source
    if source.count(old) != 1:
        raise ValueError('Expected exactly one known fluid clip call')
    result = source.replace(old, 'min=1e-12')
    ast.parse(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Without this, only report whether a patch is needed')
    args = parser.parse_args()
    spec = importlib.util.find_spec('brax.fluid')
    if spec is None or spec.origin is None:
        raise RuntimeError('Brax fluid module not found in the active Python environment')
    path = Path(spec.origin)
    source = path.read_text()
    updated = patched_source(source)
    if updated == source:
        print(f'Already compatible: {path}')
        return
    if not args.apply:
        print(f'Patch needed: {path}; rerun with --apply')
        return
    backup = path.with_name(path.name + '.before_clip_fix')
    if backup.exists() and backup.read_text() != source:
        raise RuntimeError(f'Different backup already exists: {backup}')
    if not backup.exists():
        backup.write_text(source)
    path.write_text(updated)
    print(f'Patched {path}; backup: {backup}. Restart Python workers to use the fix.')


if __name__ == '__main__':
    main()
