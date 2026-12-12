"""Verify the files actually included in an extracted research archive."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
manifest=json.loads((root/'SHA256SUMS.json').read_text(encoding='utf-8'))
for name,expected in manifest.items():
    path=(root/name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Unsafe manifest path: {name}')
    with path.open('rb') as stream:
        actual=hashlib.file_digest(stream,'sha256').hexdigest()
    if actual!=expected:
        raise ValueError(f'Checksum mismatch: {name}')
print(f'PASS: {len(manifest)} file checksums match')
