"""Conservative package screen. Does not authorize public disclosure."""
from pathlib import Path
import csv,json,re,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
forbidden={'.pt','.pth','.safetensors','.ckpt','.parquet','.pkl','.pickle','.joblib','.npy','.pem','.key','.env'}
ids={'subject_id','subject_ids','stay_id','stay_ids','hadm_id','hadm_ids','patient_id','patient_ids','icu_stay_id','icu_stay_ids','y_true','labels'}
allowed={'evidence/usability/synthetic_examples/U04C_synthetic_encoded_inputs.npz','evidence/usability/synthetic_examples/U06D1_synthetic_moment_grid.npz'}
counts={}; failures=[]
def keys(obj):
    if isinstance(obj,dict):
        for k,v in obj.items():
            yield k.lower(); yield from keys(v)
    elif isinstance(obj,list):
        for v in obj: yield from keys(v)
for p in ROOT.rglob('*'):
    if not p.is_file() or any(x in ('__pycache__','.pytest_cache','.git') for x in p.parts): continue
    rel=p.relative_to(ROOT).as_posix(); ext=p.suffix.lower(); counts[ext]=counts.get(ext,0)+1
    if ext in forbidden or 'RESTRICTED' in p.name.upper(): failures.append([rel,'prohibited_file'])
    if ext=='.npz':
        if rel not in allowed: failures.append([rel,'unexpected_array'])
        with np.load(p,allow_pickle=False) as f:
            if set(f.files)&ids: failures.append([rel,'identifier_array'])
            if any(not np.isfinite(f[k]).all() for k in f.files): failures.append([rel,'nonfinite_array'])
    if ext=='.csv':
        with p.open(newline='') as f: fields=next(csv.reader(f))
        if set(k.lower() for k in fields)&ids: failures.append([rel,'identifier_column'])
    if ext=='.json':
        if set(keys(json.loads(p.read_text())))&ids: failures.append([rel,'identifier_key'])
    if ext=='.ipynb':
        nb=json.loads(p.read_text())
        if any(c.get('outputs') or c.get('execution_count') is not None for c in nb['cells'] if c['cell_type']=='code'): failures.append([rel,'executed_notebook'])
    if ext in {'.py','.sql','.md','.txt','.json','.ipynb','.csv','.yml','.yaml'}:
        s=p.read_text(errors='replace')
        if re.search(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16}',s): failures.append([rel,'credential_pattern'])
report={'file_types':counts,'failures':failures,'automated_screen_pass':not failures,'public_disclosure_approved':False}
print(json.dumps(report,indent=2)); raise SystemExit(bool(failures))
