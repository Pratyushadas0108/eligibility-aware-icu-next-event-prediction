"""Portable four-class evaluation; no data loading or implicit reordering."""
import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, accuracy_score,
 balanced_accuracy_score, f1_score, log_loss)
CLASSES=('none','aki','ventilation','vasopressor')
def validate(y,p):
    y=np.asarray(y); p=np.asarray(p,dtype=float)
    if y.ndim!=1 or not len(y) or not np.isin(y,range(4)).all(): raise ValueError('Invalid labels')
    if p.shape!=(len(y),4) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-6,rtol=0): raise ValueError('Invalid probabilities')
    return y.astype(int),p

def align(ids,y,p,expected_ids,expected_y):
    y,p=validate(y,p); ids=np.asarray(ids); expected_ids=np.asarray(expected_ids)
    if ids.shape!=y.shape or len(set(ids))!=len(ids) or len(set(expected_ids))!=len(expected_ids) or set(ids)!=set(expected_ids): raise ValueError('Cohort mismatch')
    index={v:i for i,v in enumerate(ids)}; order=[index[v] for v in expected_ids]
    if not np.array_equal(y[order],expected_y): raise ValueError('Label mismatch')
    return p[order]

def metrics(y,p):
    y,p=validate(y,p)
    if len(np.unique(y))!=4: raise ValueError('All four classes required for macro metrics')
    oh=np.eye(4)[y]; pred=p.argmax(1)
    return dict(macro_ap=float(average_precision_score(oh,p,average='macro')),macro_auroc=float(roc_auc_score(oh,p,average='macro')),accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(balanced_accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,labels=range(4),average='macro',zero_division=0)),brier_sum=float(np.square(p-oh).sum(1).mean()),log_loss=float(log_loss(y,p,labels=range(4))),class_ap=average_precision_score(oh,p,average=None).tolist())

def topk_recall(y,p,k=2):
    y,p=validate(y,p)
    if k not in (1,2,3,4): raise ValueError('Invalid k')
    hit=(np.argsort(-p,axis=1,kind='stable')[:,:k]==y[:,None]).any(1)
    return {c:float(hit[y==i].mean()) if (y==i).any() else None for i,c in enumerate(CLASSES)}

def calibration_bins(y,p,bins=10):
    y,p=validate(y,p)
    if bins<1: raise ValueError('Invalid bin count')
    rows=[]
    for i,c in enumerate(CLASSES):
        b=np.minimum((p[:,i]*bins).astype(int),bins-1)
        for j in range(bins):
            m=b==j; rows.append(dict(outcome=c,lower=j/bins,upper=(j+1)/bins,n=int(m.sum()),mean_probability=float(p[m,i].mean()) if m.any() else None,observed_fraction=float((y[m]==i).mean()) if m.any() else None))
    return rows
