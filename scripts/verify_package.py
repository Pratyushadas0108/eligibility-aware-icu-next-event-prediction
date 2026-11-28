"""Verify file integrity against the staged package manifest."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parents[1]; manifest=root/'SHA256SUMS.txt'
count=0
for line in manifest.read_text().splitlines():
    expected,name=line.split('  ',1); p=root/name
    with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest!=expected: raise SystemExit(f'Hash mismatch: {name}')
    count+=1
print(f'{count}/{count} listed files verified')
