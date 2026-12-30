"""Undefined names in the package, as pyflakes reports them. compileall cannot see these; a NameError inside a print-and-continue
handler shows only as 'unavailable'. Usage: python scripts/check_undefined.py [package dir]. Exit 1 if any are found. Needs pyflakes."""
import re
import subprocess
import sys


def main(pkg="platypus"):
    out = subprocess.run([sys.executable, "-m", "pyflakes", pkg], capture_output=True, text=True).stdout
    found = set()
    for line in out.splitlines():
        m = re.match(r"(.+?):(\d+):\d+:? undefined name '(.+)'", line)
        if not m: continue
        path, ln, name = m.groups()
        found.add((path, int(ln), name))
    for path, ln, name in sorted(found): print(f"{path}:{ln}: undefined name '{name}'")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
