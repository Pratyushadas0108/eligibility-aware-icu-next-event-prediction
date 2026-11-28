"""Read-only overlay/base comparison, never modifies the checkout."""
import argparse, hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('checkout',type=Path);args=p.parse_args()
root=Path(__file__).resolve().parents[1];base=args.checkout.resolve()
if not base.is_dir() or not (base/'.git').exists(): raise SystemExit('Provide an existing Git checkout')
for f in sorted(root.rglob('*')):
    if not f.is_file() or any(x in f.parts for x in ['__pycache__','.pytest_cache','.venv']): continue
    rel=f.relative_to(root); target=base/rel
    if not target.exists(): state='NEW'
    elif target.is_file() and hashlib.sha256(f.read_bytes()).digest()==hashlib.sha256(target.read_bytes()).digest(): state='IDENTICAL'
    else: state='REVIEW DIFFERENCE'
    print(state,rel.as_posix())
