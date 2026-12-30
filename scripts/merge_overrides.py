#!/usr/bin/env python3
"""Build the LAB_OVR string for a run.

The builds read option overrides from the LAB_OVR environment variable, and
LAB_OVR REPLACES the build's default override set. Passing a small override
file on its own would silently drop every default.

This script reads the build's default set, merges an override file on top
(supporting recursive `"extends": "base.overrides.json"` inheritance; keys
starting with "_" are comments and are skipped) and prints the merged JSON,
ready for `export LAB_OVR=...`.

Usage:
    merge_overrides.py BUILD [OVERRIDES.json]       # prints merged JSON
    merge_overrides.py BUILD OVERRIDES.json --diff  # prints what changes

BUILD is the platypus package directory (defaults in platypus/presets.py,
DEFAULT_LAB_OVR) or a single-file build.
"""
import ast
import json
import os
import re
import sys


def build_defaults(build_path):
    if os.path.isdir(build_path):
        with open(os.path.join(build_path, "presets.py"), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "DEFAULT_LAB_OVR" for t in n.targets):
                return json.loads(ast.literal_eval(n.value))
        sys.exit(f"merge_overrides: no DEFAULT_LAB_OVR in {build_path}/presets.py")
    with open(build_path, encoding="utf-8") as f:
        src = f.read()
    m = re.search(r"os\.environ\.get\(\s*['\"]LAB_OVR['\"]\s*,\s*('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")\s*\)", src)
    if not m:
        sys.exit(f"merge_overrides: no LAB_OVR default found in {build_path}")
    return json.loads(ast.literal_eval(m.group(1)))


def load_overrides(path, _seen=None):
    if not path:
        return {}
    norm = os.path.abspath(path)
    seen = set() if _seen is None else _seen
    if norm in seen:
        raise ValueError(f"merge_overrides: cyclic 'extends' chain at {path}")
    seen.add(norm)
    with open(norm, encoding="utf-8") as f:
        d = json.load(f)
    out = {}
    parent = d.get("extends")
    if parent:
        parent_path = parent if os.path.isabs(parent) else os.path.join(os.path.dirname(norm), parent)
        out.update(load_overrides(parent_path, seen))
    for k, v in d.items():
        if k == "extends" or k.startswith("_"):
            continue
        out[k] = v
    return out


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    base = build_defaults(argv[1])
    ovr = load_overrides(argv[2] if len(argv) > 2 and not argv[2].startswith("--") else None)
    if "--diff" in argv:
        for k, v in ovr.items():
            print(f"{k}: {base.get(k, '(not in defaults)')} -> {v}")
        return
    merged = dict(base)
    merged.update(ovr)
    print(json.dumps(merged, separators=(",", ":")))


if __name__ == "__main__":
    main(sys.argv)
