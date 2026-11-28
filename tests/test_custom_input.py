import json
import numpy as np
import pytest
from src.inference.custom_input import EXAMPLES,read_inputs,run_inference,validate_events,validate_history


def inputs():
    return read_inputs(EXAMPLES/'synthetic_events.csv'),json.loads((EXAMPLES/'synthetic_history.json').read_text())


def test_csv_json_equivalence():
    import pandas as pd
    pd.testing.assert_frame_equal(read_inputs(EXAMPLES/'synthetic_events.csv'),read_inputs(EXAMPLES/'synthetic_events.json'),check_dtype=False)


def test_real_architecture_synthetic_forward():
    x,h=inputs(); r=run_inference(x,h)
    assert not r['trained_checkpoints_used'] and r['encoding_audit']['retained_events']==22
    p=r['models']['V4 Transformer (random weights)']; assert np.isclose(sum(p['unmasked'].values()),1)
    h['AKI']={'status':'present'}; x.loc[0,'numeric_value']=200.
    q=run_inference(x,h)['models']['V4 Transformer (random weights)']
    assert q['history_adjusted']['AKI']==0 and np.isclose(sum(q['history_adjusted'].values()),1)
    assert not np.array_equal(list(p['unmasked'].values()),list(q['unmasked'].values()))


def test_input_contract():
    x,h=inputs()
    for key,value in [('availability_hours',12),('availability_hours',0),('numeric_value',float('inf')),('source_event_id',x.loc[1,'source_event_id'])]:
        y=x.copy(); y.loc[0,key]=value
        with pytest.raises(ValueError): validate_events(y)
    with pytest.raises(ValueError): validate_events(x.assign(patient_id=1))
    with pytest.raises(ValueError): validate_history({})
    with pytest.raises(ValueError): run_inference(x,h,mode='authorized')
    with pytest.raises(ValueError): run_inference(x,h,groups=('pooled',))


def test_unresolved_history():
    x,h=inputs(); h['AKI']={'status':'unknown'}
    p=run_inference(x,h)['models']['V4 Transformer (random weights)']
    assert p['eligibility_status']=='HISTORY_UNRESOLVED' and p['history_adjusted'] is None and p['top_prediction'] is None
