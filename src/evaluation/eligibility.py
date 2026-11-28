"""Research masking based only on pre-landmark history, never target eligibility."""
import numpy as np
from .metrics import validate

def mask_probabilities(p,history):
    p=np.asarray(p,float); _,p=validate(np.zeros(len(p),int),p)
    h=np.asarray(history,dtype=object)
    if h.shape!=(len(p),3) or any(type(v) not in (bool,np.bool_) for v in h.flat): raise ValueError('Three known boolean history flags required; unknown history cannot be masked')
    allowed=np.column_stack([np.ones(len(p),bool),~h.astype(bool)])
    q=p*allowed; mass=q.sum(1,keepdims=True)
    if (mass<=0).any(): raise ValueError('No probability mass on eligible outcomes')
    return q/mass

def prior_conflicts(p,history):
    p=np.asarray(p,float); q=mask_probabilities(p,history); h=np.column_stack([np.zeros(len(p),bool),np.asarray(history,bool)])
    return dict(before=int(h[np.arange(len(p)),p.argmax(1)].sum()),after=int(h[np.arange(len(p)),q.argmax(1)].sum()))
