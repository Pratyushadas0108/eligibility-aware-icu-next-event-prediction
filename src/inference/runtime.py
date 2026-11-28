"""Explicit artifact loading; no download, fitting or implicit paths."""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from phase4a.v4_temporal_transformer import V4TemporalTransformer
ROOT=Path(__file__).resolve().parents[2]
REG=json.loads((ROOT/'configs/inference_artifacts.json').read_text())
CLASSES=['No selected event','AKI','Invasive ventilation','Vasopressor']
SEEDS=(2026,2027,2028)
def verify(path,expected):
    path=Path(path)
    with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest!=expected: raise ValueError(f'Artifact hash mismatch: {path.name}')
    return path

def load_preprocessing(vocabulary_path,normalization_path):
    vocab=json.loads(verify(vocabulary_path,REG['vocabulary_sha256']).read_text())
    stats=pd.read_csv(verify(normalization_path,REG['normalization_sha256'])).set_index('feature_token')
    if not stats.index.is_unique or len(stats)!=87: raise ValueError('Unexpected normalization table')
    return vocab,stats

def load_v4(checkpoints,device='cpu'):
    if set(checkpoints)!=set(SEEDS): raise ValueError('Supply three checkpoint paths keyed by integer seed')
    sizes=dict(zip(['feature_vocabulary','event_type_vocabulary','source_vocabulary','unit_vocabulary','category_vocabulary'],[103,6,15,29,105]))
    models={}
    for seed in SEEDS:
        config=json.loads((ROOT/f'phase4a/config_{seed}.json').read_text())['model_description']['model_config']
        ckpt=torch.load(verify(checkpoints[seed],REG['v4_checkpoints'][str(seed)]),map_location='cpu',weights_only=True)
        if int(ckpt['seed'])!=seed: raise ValueError('Checkpoint seed mismatch')
        if ckpt['run_config']['model_description']['model_config']!=config: raise ValueError('Checkpoint config mismatch')
        model=V4TemporalTransformer(sizes,config,512,relative_time=True,pooling='cls')
        model.load_state_dict(ckpt['model_state_dict'],strict=True)
        if sum(x.numel() for x in model.parameters())!=1235812: raise ValueError('Unexpected parameter count')
        models[seed]=model.to(device).eval()
    return models

@torch.inference_mode()
def predict_v4(models,inputs):
    if set(models)!=set(SEEDS): raise ValueError('Three original seeds required')
    device=next(models[2026].parameters()).device
    inputs={k:v.to(device) for k,v in inputs.items()}
    fast=torch.backends.mha.get_fastpath_enabled()
    precision=torch.get_float32_matmul_precision()
    tf32=torch.backends.cuda.matmul.allow_tf32
    try:
        if device.type=='cuda':
            torch.set_float32_matmul_precision('highest')
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.mha.set_fastpath_enabled(False)
        p=torch.stack([models[s].eval()(inputs).float().softmax(-1) for s in SEEDS]).double().mean(0).cpu().numpy()
    finally:
        torch.backends.mha.set_fastpath_enabled(fast)
        torch.set_float32_matmul_precision(precision)
        torch.backends.cuda.matmul.allow_tf32=tf32
    if not np.isfinite(p).all() or not np.allclose(p.sum(-1),1,atol=1e-6,rtol=0): raise ValueError('Invalid model probabilities')
    return p

def history_adjust(probabilities,history):
    p=np.asarray(probabilities,dtype=float)
    if p.shape!=(4,) or not np.isfinite(p).all() or (p<0).any() or not np.isclose(p.sum(),1,atol=1e-6,rtol=0): raise ValueError('Invalid probability vector')
    if set(history)!=set(CLASSES[1:]): raise ValueError('Three history fields required')
    states=[history[k]['status'] for k in CLASSES[1:]]
    if not set(states)<= {'present','absent','unknown'}: raise ValueError('Invalid history state')
    if 'unknown' in states: return 'HISTORY_UNRESOLVED',None
    if all(s=='present' for s in states): return 'NO_ELIGIBLE_INCIDENT_ENDPOINT',None
    q=p*np.array([True]+[s=='absent' for s in states])
    if q.sum()<=0: return 'ZERO_ELIGIBLE_PROBABILITY_MASS',None
    return 'PASS',q/q.sum()
