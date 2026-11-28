import numpy as np
import pytest
from src.evaluation.metrics import metrics,align,topk_recall,calibration_bins
from src.evaluation.eligibility import mask_probabilities,prior_conflicts
from src.statistics.paired import paired_macro_ap,holm
from src.interpretability.portable import agreement,aggregate_families,gradient_times_input

def test_metrics():
    y=np.tile(np.arange(4),3); p=np.eye(4)[y]*.8+.05
    assert metrics(y,p)['macro_ap']==1
    assert all(v==1 for v in topk_recall(y,p).values())
    assert len(calibration_bins(y,p))==40
    assert np.array_equal(align(np.arange(len(y))[::-1],y[::-1],p[::-1],np.arange(len(y)),y),p)
    with pytest.raises(ValueError):align(np.zeros(len(y)),y,p,np.arange(len(y)),y)

def test_mask():
    p=[[.06,.62,.20,.12]]; h=[[True,False,False]]
    q=mask_probabilities(p,h); assert np.allclose(q,[[.06/.38,0,.20/.38,.12/.38]])
    assert prior_conflicts(p,h)=={'before':1,'after':0}
    with pytest.raises(ValueError):mask_probabilities(p,[[None,False,False]])

def test_bootstrap():
    y=np.tile(np.arange(4),4); p=np.eye(4)[y]*.8+.05
    assert np.allclose(holm([.01,.04,.03]),[.03,.06,.06])
    r=paired_macro_ap(y,p,{'same':p},draws=20)[0]; assert r['delta']==r['ci_low']==r['ci_high']==0 and r['p_holm']==1

def test_attribution():
    import torch
    a=torch.tensor([1.,2.,3.],requires_grad=True);assert torch.equal(gradient_times_input((a*2).sum(),a),a.detach()*2)
    assert np.isclose(agreement([1,2,3],[1,2,3])['spearman'],1)
    assert aggregate_families([1,2,3],['a','a','b'])=={'a':3,'b':3}

def test_demo():
    from examples.v4_inference import build_model,synthetic_inputs
    from examples.history_aware_prediction import predict_with_history
    models=[build_model() for _ in range(3)]; x=synthetic_inputs(models[0]); out=predict_with_history(models,x,[True,False,False]);assert out['masked']['AKI']==0
    assert predict_with_history(models,x,[None,False,False])['masked'] is None
