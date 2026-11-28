import json
from pathlib import Path
import numpy as np
import torch
from phase4a.original_transformer import CorrectionEventTransformer
from phase4a.v4_temporal_transformer import V4TemporalTransformer
from src.models.standard_matched_transformer import StandardMatchedTransformer
from src.models.pooled_classifiers import make_logistic, make_xgboost, predict_pooled_ensemble
from src.models.moment_adapter import construct_clinical_grid, prepare_moment_input, FrozenMOMENTClassifier
from historical_experiments.models.v2_style_unmasked_mlp import V2StyleUnmaskedMLP

def test_transformers():
    cfg=json.loads(Path('phase4a/config_2026.json').read_text())['model_description']['model_config']
    vocab=dict(zip(['feature_vocabulary','event_type_vocabulary','source_vocabulary','unit_vocabulary','category_vocabulary'],[103,6,15,29,105]))
    original=dict(cfg,model_dimension=128,number_of_heads=4,feedforward_dimension=256,dropout=.25)
    a=CorrectionEventTransformer(vocab,original)
    b=StandardMatchedTransformer(vocab,cfg['continuous_fields'])
    x={k:torch.ones(2,5,dtype=torch.long) for k in a.embeddings}
    x.update({k:torch.zeros(2,5) for k in a.continuous_fields})
    x['valid_event_mask']=torch.ones(2,5,dtype=torch.bool)
    for m,n in [(a,355844),(b,300164)]:
        assert sum(p.numel() for p in m.parameters())==n
        y=m.eval()(x); assert y.shape==(2,4) and torch.isfinite(y).all()
        y.sum().backward()

def test_pooled():
    X=np.random.default_rng(2026).normal(size=(32,414)).astype('float32'); y=np.tile(np.arange(4),8)
    for m in [make_logistic(),make_xgboost(2026)]:
        m.fit(X,y); p=predict_pooled_ensemble([m],X); assert p.shape==(32,4)
    assert V2StyleUnmaskedMLP()(torch.from_numpy(X)).shape==(32,4)

def test_moment_grid_and_head():
    item={'inputs':{'feature_ids':torch.tensor([4,4,5]),'numeric_values':torch.tensor([1.,2.,3.]),'numeric_present':torch.ones(3,dtype=torch.bool),'absolute_time':torch.tensor([0.,.001,.5])}}
    grid,n=construct_clinical_grid(item,True,feature_lookup={k+4:k for k in range(73)})
    assert grid.shape==(146,48) and n==3 and grid[0,0]==2 and grid[73,0]==1
    x,mask=prepare_moment_input(torch.tensor(grid)[None]); assert x.shape==(1,146,512) and mask.sum()==48
    h=FrozenMOMENTClassifier(); assert sum(p.numel() for p in h.parameters())==299012
    assert h(torch.zeros(2,74752)).shape==(2,4)

def test_strats():
    from src.models.matched_strats import MatchedSTraTS
    from src.training.strats_training import strats_collate, strats_forward
    config=json.loads(Path('configs/models/strats.json').read_text())
    m=MatchedSTraTS(config).eval()
    assert sum(p.numel() for p in m.parameters())==307376
    b=strats_collate([dict(values=np.array([.1,.2]),times=np.array([.1,.2]),varis=np.array([1,2]),label=0,stay_id=0),dict(values=np.array([.3]),times=np.array([.3]),varis=np.array([3]),label=1,stay_id=1)])
    y=strats_forward(m,b,'cpu');assert y.shape==(2,4) and torch.isfinite(y).all();y.sum().backward()

def test_engines_import():
    from src.training import v4_training, original_training, moment_full_training, strats_training
    for module in [v4_training,original_training,moment_full_training,strats_training]:
        assert callable(module.configure_runtime)
