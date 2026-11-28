"""Portable explanation utilities. Not a substitute for archived attribution replay."""
import numpy as np
from scipy.stats import spearmanr

def gradient_times_input(target,activation):
    import torch
    grad,=torch.autograd.grad(target.sum(),activation)
    return (grad*activation).detach()

def agreement(a,b,k=10):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if a.ndim!=1 or a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or (a<0).any() or (b<0).any(): raise ValueError('Expected matched nonnegative attribution vectors')
    active=(a>0)|(b>0); a,b=a[active],b[active]; k=min(k,int((a>0).sum()),int((b>0).sum()))
    if len(a)<3 or k<1: return None
    x=set(np.argsort(a,kind='stable')[-k:]); y=set(np.argsort(b,kind='stable')[-k:]); rho=spearmanr(a,b).statistic
    return dict(spearman=float(rho) if np.isfinite(rho) else None,top_k=k,jaccard=len(x&y)/len(x|y))

def aggregate_families(values,families):
    if len(values)!=len(families): raise ValueError('Feature/family mismatch')
    out={}
    for v,f in zip(values,families): out[f]=out.get(f,0.)+float(v)
    return out
