"""Encoded-input research demonstration; explicit history, no clinical deployment."""
from examples.v4_inference import predict_encoded, CLASSES
from src.evaluation.eligibility import mask_probabilities

def predict_with_history(models,inputs,history):
    if len(history)!=3 or any(v is not None and type(v) is not bool for v in history): raise ValueError('History flags must be True, False or None')
    p=predict_encoded(models,inputs).detach().cpu().numpy()
    if len(p)!=1: raise ValueError('Single-stay demonstration only')
    out={'landmark_hours':12,'horizon_hours':24,'history':dict(zip(CLASSES[1:],history)), 'unmasked':dict(zip(CLASSES,map(float,p[0]))),'masked':None,'highest_ranked_eligible':None,'calibrated':False}
    if None not in history:
        q=mask_probabilities(p,[history])[0]; out['masked']=dict(zip(CLASSES,map(float,q)));out['highest_ranked_eligible']=CLASSES[q.argmax()]
    return out
