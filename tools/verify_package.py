#!/usr/bin/env python3
"""Verify the delivered package against MANIFEST.sha256, without extra packages."""
from pathlib import Path
import hashlib
import sys

ROOT = Path(__file__).resolve().parent.parent
manifest = ROOT / 'MANIFEST.sha256'
if not manifest.exists():
    raise SystemExit('MANIFEST.sha256 not found. Run this script from the extracted delivery package.')
count = 0
failures = []
for line in manifest.read_text(encoding='utf-8').splitlines():
    if not line.strip():
        continue
    expected, relative = line.split('  ', 1)
    path = ROOT / relative
    if not path.is_file():
        failures.append(f'MISSING {relative}')
        continue
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    count += 1
    if actual != expected:
        failures.append(f'CHANGED {relative}')
for failure in failures:
    print(failure)
print(f'Checked {count} files; failures: {len(failures)}')
sys.exit(1 if failures else 0)
