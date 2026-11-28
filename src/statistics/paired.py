"""Portable paired bootstrap; exact original RNG/protocol parity not yet established."""
import numpy as np
from sklearn.metrics import average_precision_score
from src.evaluation.metrics import validate

def holm(p):
    p=np.asarray(p,float)
    if p.ndim!=1 or not np.isfinite(p).all() or (p<0).any() or (p>1).any(): raise ValueError('Invalid p-values')
    order=np.argsort(p); out=np.empty_like(p); out[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1))); return out

def paired_macro_ap(y,reference,comparators,draws=5000,seed=2026,stratified=True):
    y,reference=validate(y,reference); comps={k:validate(y,v)[1] for k,v in comparators.items()}
    if draws<1 or not comps or len(np.unique(y))!=4: raise ValueError('Invalid bootstrap inputs')
    rng=np.random.default_rng(seed); groups=[np.flatnonzero(y==i) for i in range(4)]; oh=np.eye(4)[y]
    def ap(idx,p): return average_precision_score(oh[idx],p[idx],average='macro')
    full=np.arange(len(y)); observed={k:ap(full,reference)-ap(full,v) for k,v in comps.items()}; values={k:[] for k in comps}; skipped=0
    for _ in range(draws):
        idx=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]) if stratified else rng.choice(full,len(full),replace=True)
        if len(np.unique(y[idx]))!=4: skipped+=1; continue
        base=ap(idx,reference)
        for k,v in comps.items(): values[k].append(base-ap(idx,v))
    if skipped==draws: raise ValueError('No valid bootstrap draws')
    rows=[]
    for k,v in values.items():
        a=np.asarray(v); lo,hi=np.quantile(a,[.025,.975]); p=(1+np.sum(np.abs(a-observed[k])>=abs(observed[k])))/(len(a)+1)
        rows.append(dict(model=k,delta=float(observed[k]),ci_low=float(lo),ci_high=float(hi),p_approx=float(p),valid_draws=len(a),skipped=skipped))
    for r,p in zip(rows,holm([r['p_approx'] for r in rows])): r['p_holm']=float(p)
    return rows
