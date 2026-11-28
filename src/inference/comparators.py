"""Authorized single-case inference adapters, adapted from verified U06 cells.
No artifact download, training or refitting. These new entrypoints require
checkpoint-backed acceptance testing before release.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from phase4a.original_transformer import CorrectionEventTransformer
from src.models.standard_matched_transformer import StandardMatchedTransformer
from src.models.matched_strats import MatchedSTraTS
from src.models.moment_adapter import (construct_clinical_grid,make_moment_model,
    extract_moment_representation,FrozenMOMENTClassifier,full_moment_forward)
from .clinical import construct_pooled_features,CONTINUOUS_FIELDS
from .runtime import ROOT,REG,SEEDS,verify
VOCAB_SIZES=dict(zip(['feature_vocabulary','event_type_vocabulary','source_vocabulary','unit_vocabulary','category_vocabulary'],[103,6,15,29,105]))

def one_case(inputs):
    if inputs['feature_ids'].ndim!=2 or inputs['feature_ids'].shape[0]!=1:
        raise ValueError('Only one record per call is supported')
    if not inputs['valid_event_mask'].all(): raise ValueError('Supply an unpadded single record')
    return {k:v.detach().cpu() for k,v in inputs.items()}

def load_ckpt(path,digest,seed):
    ckpt=torch.load(verify(path,digest),map_location='cpu',weights_only=True)
    if int(ckpt['seed'])!=seed: raise ValueError('Seed mismatch')
    return ckpt

def restore(model,ckpt,n,device='cpu'):
    model.load_state_dict(ckpt['model_state_dict'],strict=True)
    if sum(p.numel() for p in model.parameters())!=n: raise ValueError('Parameter count mismatch')
    return model.to(device).eval()

def prob(logits):
    p=logits.float().softmax(-1).detach().cpu().numpy()[0]
    if p.shape!=(4,) or not np.isfinite(p).all() or not np.isclose(p.sum(),1,atol=1e-6,rtol=0): raise ValueError('Invalid probabilities')
    return p

def ensemble(ps):
    return np.stack(ps).astype(np.float64).mean(0)

@torch.inference_mode()
def predict_transformers(inputs,artifact_dir):
    a=Path(artifact_dir); x=one_case(inputs); x['numeric_values']=x['numeric_values'].clamp(-10,10); result={}
    for name,prefix in [('Original Transformer','original'),('Standard Transformer','standard')]:
        ps=[]
        for seed in SEEDS:
            c=load_ckpt(a/f'{prefix}_{seed}.pt',REG['transformer_checkpoints'][name][str(seed)],seed)
            if prefix=='original':
                if c['vocabulary_sizes']!=VOCAB_SIZES: raise ValueError('Vocabulary mismatch')
                model=CorrectionEventTransformer(VOCAB_SIZES,c['config'],512); n=355844
            else:
                model=StandardMatchedTransformer(VOCAB_SIZES,CONTINUOUS_FIELDS); n=300164
            ps.append(prob(restore(model,c,n)(x)))
        result[name]=ensemble(ps)
    return result

def predict_pooled(inputs,artifact_dir):
    import xgboost as xgb
    a=Path(artifact_dir)
    with np.load(verify(a/'summary_scaler.npz',REG['scaler_sha256']),allow_pickle=False) as f:
        mean,scale=f['mean'],f['scale']
    if mean.shape!=(414,) or scale.shape!=(414,) or not (scale>0).all(): raise ValueError('Invalid scaler')
    x=(construct_pooled_features(one_case(inputs))-mean)/scale
    with np.load(verify(a/'selected_logistic_coefficients.npz',REG['logistic_sha256']),allow_pickle=False) as f:
        if not np.array_equal(f['classes'],np.arange(4)): raise ValueError('Class order mismatch')
        logistic=softmax(f['coef']@x+f['intercept'])
    dm=xgb.DMatrix(x.reshape(1,414)); ps=[]
    for seed in SEEDS:
        b=xgb.Booster(); b.load_model(str(verify(a/f'xgboost_{seed}.json',REG['xgboost_checkpoints'][str(seed)])))
        if b.num_boosted_rounds()!=400 or b.num_features()!=414: raise ValueError('Unexpected XGBoost configuration')
        ps.append(b.predict(dm,iteration_range=(0,400))[0])
    return {'Logistic Regression':logistic,'XGBoost':ensemble(ps)}

def strats_triplets(inputs,dictionary):
    x=one_case(inputs); f=x['feature_ids'][0].numpy(); c=x['category_ids'][0].numpy()
    nm=x['numeric_present'][0].numpy().astype(bool); cm=x['categorical_present'][0].numpy().astype(bool)
    lookup={(row.type,int(row.feature_id),int(row.category_id)):int(row.variable_id) for row in dictionary.itertuples() if row.variable_id>=2}
    if len(lookup)!=189: raise ValueError('Unexpected STraTS mapping')
    keys=[('numeric',int(fi),-1) if n else ('categorical',int(fi),int(ci)) if k else ('presence',int(fi),-1) for fi,ci,n,k in zip(f,c,nm,cm)]
    variables=np.asarray([lookup.get(k,1) for k in keys],dtype=np.int64)
    values=np.ones(len(keys),dtype=np.float32); values[nm]=np.clip(x['numeric_values'][0].numpy()[nm],-10,10)
    return tuple(torch.from_numpy(y).unsqueeze(0) for y in [values,x['absolute_time'][0].numpy().astype(np.float32),variables,np.ones(len(keys),bool)])

@torch.inference_mode()
def predict_strats(inputs,artifact_dir):
    a=Path(artifact_dir); d=pd.read_csv(verify(a/'train_variable_dictionary.csv',REG['strats_dictionary_sha256']))
    if set(d['variable_id'])!=set(range(191)) or len(d)!=191: raise ValueError('Invalid variable dictionary')
    x=strats_triplets(inputs,d); config=json.loads((ROOT/'configs/models/strats.json').read_text()); ps=[]
    for seed in SEEDS:
        c=load_ckpt(a/f'strats_{seed}.pt',REG['strats_checkpoints'][str(seed)],seed)
        ps.append(prob(restore(MatchedSTraTS(config),c,307376)(*x)))
    return {'STraTS':ensemble(ps)}

@torch.inference_mode()
def predict_moment(inputs,artifact_dir,device='cpu'):
    # Use the original archived momentfm package, supplied by the authorized researcher.
    import momentfm
    a=Path(artifact_dir); public=a/'moment_public'; verify(public/'model.safetensors',REG['moment_backbone_sha256'])
    config=json.loads((public/'config.json').read_text())
    grid,_=construct_clinical_grid({'inputs':{k:v[0] for k,v in one_case(inputs).items()}},verified_time_formula=True,feature_lookup={f:i for i,f in enumerate(REG['moment_feature_ids'])})
    x=torch.tensor(grid[None],dtype=torch.float32,device=device); out={}
    backbone=make_moment_model('pretrained',2026,public_model_root=public,public_config=config).to(device).eval()
    rep,_=extract_moment_representation(x,backbone); del backbone
    for exp,name,init in [('B02-A','Frozen MOMENT','pretrained'),('B02-B','Fine-tuned MOMENT','pretrained'),('B02-C','Random-initialized MOMENT','random')]:
        ps=[]
        for seed in SEEDS:
            c=load_ckpt(a/f'{exp}_{seed}.pt',REG['moment_checkpoints'][exp][str(seed)],seed)
            if exp=='B02-A':
                if c['backbone_checkpoint_sha256']!=REG['moment_backbone_sha256']: raise ValueError('Backbone mismatch')
                model=restore(FrozenMOMENTClassifier(),c,299012,device); logits=model(rep)
            else:
                if c['experiment_id']!=exp: raise ValueError('Experiment mismatch')
                model=restore(make_moment_model(init,seed,public_model_root=public,public_config=config),c,35636420,device); logits=full_moment_forward(model,x)
            ps.append(prob(logits)); del model,c,logits
        out[name]=ensemble(ps)
    return out
