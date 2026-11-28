"""Researcher-editable one-stay inference, with explicit artifact-free/authorized modes.
No fitting of clinical preprocessing, no downloads, no writing patient inputs or outputs.
Synthetic mode uses an invented mapping and random weights, NOT clinical predictions.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .clinical import encode_clinical_events, make_feature, make_category, ID_FIELDS
from .runtime import ROOT, CLASSES, SEEDS, load_preprocessing, load_v4, predict_v4, history_adjust

EVENT_FIELDS = ('time_hours','availability_hours','feature_name','unit','event_type',
                'source_family','source_event_id','numeric_value','categorical_value')
REQUIRED = set(EVENT_FIELDS[:-2])
MODEL_GROUPS = ('v4','transformers','pooled','strats','moment')
SIZES = dict(zip(ID_FIELDS.values(), (103,6,15,29,105)))
EXAMPLES = ROOT / 'examples/custom_inputs'


def validate_events(events):
    """One record only. Reject extra columns (including identifiers/outcome labels)."""
    if not isinstance(events,(pd.DataFrame,list)):
        raise ValueError('Events must be a DataFrame or list of event dictionaries')
    if isinstance(events,list) and any(not isinstance(row,dict) for row in events):
        raise ValueError('Every event must be an object')
    frame=pd.DataFrame(events).copy()
    if isinstance(events,list) and not events:
        frame=pd.DataFrame(columns=EVENT_FIELDS)
    if not frame.columns.is_unique or set(frame.columns)-set(EVENT_FIELDS):
        raise ValueError('Unsupported or duplicate event columns; use EVENT_FIELDS only')
    if not REQUIRED<=set(frame.columns):
        raise ValueError('Missing required event columns: '+', '.join(sorted(REQUIRED-set(frame.columns))))
    for key in ('numeric_value','categorical_value'):
        if key not in frame: frame[key]=None
    for key in REQUIRED-{'time_hours','availability_hours'}:
        if not all(isinstance(v,str) and v.strip() for v in frame[key]):
            raise ValueError(f'{key} must contain nonempty strings')
    if frame['source_event_id'].duplicated().any(): raise ValueError('Duplicate event IDs')
    for key in ('time_hours','availability_hours'):
        frame[key]=pd.to_numeric(frame[key],errors='raise')
        if not np.isfinite(frame[key]).all() or not frame[key].between(0,12,inclusive='left').all():
            raise ValueError('Event and availability times must be within [0,12) hours')
    if (frame.availability_hours<frame.time_hours).any(): raise ValueError('Availability precedes event')
    if not frame.event_type.isin(['NUMERIC_RECORD','CATEGORICAL_RECORD']).all(): raise ValueError('Unsupported event type')
    frame['numeric_value']=pd.to_numeric(frame['numeric_value'],errors='raise')
    numeric=frame.event_type.eq('NUMERIC_RECORD')
    categorical=~numeric
    if not np.isfinite(frame.loc[numeric,'numeric_value']).all(): raise ValueError('Numeric records require finite values')
    if frame.loc[categorical,'numeric_value'].notna().any() or frame.loc[numeric,'categorical_value'].notna().any():
        raise ValueError('Numeric and categorical representations must not be mixed')
    if not all(isinstance(v,str) and v.strip() for v in frame.loc[categorical,'categorical_value']):
        raise ValueError('Categorical records require a nonempty string value')
    return frame.loc[:,EVENT_FIELDS]


def validate_history(history):
    if not isinstance(history,dict) or set(history)!=set(CLASSES[1:]):
        raise ValueError('Supply history for AKI, Invasive ventilation and Vasopressor')
    for state in history.values():
        if not isinstance(state,dict) or set(state)!={'status'} or state['status'] not in ('present','absent','unknown'):
            raise ValueError('History must specify status: present, absent or unknown at hour 12')
    return history


def read_inputs(path):
    """CSV or JSON array of events, not a patient table."""
    path=Path(path)
    if path.suffix.lower()=='.csv':
        # Preserve local event keys, including leading zeroes; do not infer numeric IDs.
        return validate_events(pd.read_csv(path,dtype={k:str for k in REQUIRED-{'time_hours','availability_hours'}}))
    if path.suffix.lower()=='.json': return validate_events(json.loads(path.read_text()))
    raise ValueError('Choose an events CSV or JSON file')


def toy_preprocessing():
    """Independently invented constants; never read clinical fitted statistics."""
    frame=read_inputs(EXAMPLES/'synthetic_events.csv')
    vocab={k:dict(PAD=0,UNK=1,MISSING=2,NO_EVENT=3) for k in ID_FIELDS.values()}
    tokens=[make_feature(n,u,t) for n,u,t in frame[['feature_name','unit','event_type']].itertuples(index=False,name=None)]
    def add(v,values):
        for item in sorted(set(values)):
            if item not in vocab[v]: vocab[v][item]=len(vocab[v])
    add('feature_vocabulary',tokens)
    add('event_type_vocabulary',frame.event_type)
    add('source_vocabulary',frame.source_family)
    add('unit_vocabulary',frame.unit)
    add('category_vocabulary',[make_category(t,v) for t,v in zip(tokens,frame.categorical_value) if pd.notna(v)])
    # Generic invented scale independent of clinical values or fitted population.
    stats=pd.DataFrame({'feature_token':sorted(set(tokens)),'percentile_01':-10000.,
        'percentile_99':10000.,'median':0.,'normalization_scale':100.}).set_index('feature_token')
    if any(len(vocab[k])>SIZES[k] for k in vocab): raise ValueError('Toy mapping exceeds model dimensions')
    return vocab,stats


def run_inference(events,history,*,mode='synthetic',artifact_dir=None,groups=('v4',),moment_device='cpu'):
    """Return actual forward-pass outputs; no manual probabilities or archived lookup.

    Synthetic: only V4 with reproducible random weights and toy preprocessing.
    Authorized: frozen preprocessing and original checkpoint adapters, selected groups.
    Outputs stay in memory; caller must use an authorized local environment for clinical inputs.
    """
    events=validate_events(events); history=validate_history(history)
    if isinstance(groups,str): raise ValueError('groups must be a sequence of group names')
    groups=tuple(groups)
    if not groups or len(set(groups))!=len(groups) or not set(groups)<=set(MODEL_GROUPS): raise ValueError('Invalid model groups')
    if mode=='synthetic':
        if artifact_dir is not None or groups!=('v4',): raise ValueError('Synthetic mode supports V4 random weights only; no artifacts')
        vocab,stats=toy_preprocessing()
    elif mode=='authorized':
        if not artifact_dir: raise ValueError('Authorized mode requires external frozen artifacts')
        a=Path(artifact_dir).expanduser().resolve()
        if a.is_relative_to(ROOT.resolve()): raise ValueError('Keep authorized artifacts outside repository')
        vocab,stats=load_preprocessing(a/'train_vocabularies.json',a/'train_numeric_normalization.csv')
    else: raise ValueError('Mode must be synthetic or authorized')
    x,audit,retained=encode_clinical_events(events,VOCAB=vocab,STATS=stats,strict=True)
    # The existing strict encoder maps unknown categories to UNK. Reject here too.
    if (x['category_ids']==vocab['category_vocabulary']['UNK']).any(): raise ValueError('Unsupported categorical value')
    predictions={}
    if mode=='synthetic':
        from examples.v4_inference import build_model
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            models={seed:build_model() for seed in SEEDS}
        predictions['V4 Transformer (random weights)']=predict_v4(models,x)[0]
    else:
        if 'v4' in groups:
            models=load_v4({s:a/f'v4_{s}.pt' for s in SEEDS})
            predictions['V4 Transformer']=predict_v4(models,x)[0]
        if set(groups)-{'v4'}:
            from .comparators import predict_transformers,predict_pooled,predict_strats,predict_moment
            if 'transformers' in groups: predictions.update(predict_transformers(x,a))
            if 'pooled' in groups: predictions.update(predict_pooled(x,a))
            if 'strats' in groups: predictions.update(predict_strats(x,a))
            if 'moment' in groups: predictions.update(predict_moment(x,a,device=moment_device))
    results={}
    for name,p in predictions.items():
        status,q=history_adjust(p,history)
        results[name]={'unmasked':dict(zip(CLASSES,map(float,p))), 'eligibility_status':status,
                       'eligible_candidates':[k for k in CLASSES[1:] if history[k]['status']=='absent'],
                       'history_adjusted':None if q is None else dict(zip(CLASSES,map(float,q))),
                       'top_prediction':None if q is None else CLASSES[int(np.argmax(q))],
                       'top_two':None if q is None else [CLASSES[i] for i in sorted(range(4),key=lambda i:(-q[i],i)) if i==0 or history[CLASSES[i]]['status']=='absent'][:2]}
    return {'mode':mode,'trained_checkpoints_used':mode=='authorized','research_use_only':True,
            'observation_hours':12,'prediction_interval_hours':[12,36], 'prediction_interval_open':True,
            'warning':'Random-weight synthetic smoke test; NOT clinical predictions' if mode=='synthetic' else 'Research outputs; not clinical advice or prospectively validated individual risks',
            'encoding_audit':audit,'models':results}
