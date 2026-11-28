from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from src.inference.clinical import encode_clinical_events, construct_pooled_features, make_feature
from src.inference.runtime import history_adjust, REG
from src.models.moment_adapter import construct_clinical_grid
ROOT=Path(__file__).resolve().parents[1]; U=ROOT/'evidence/usability'
def test_synthetic_grid_and_pool():
    with np.load(U/'synthetic_examples/U04C_synthetic_encoded_inputs.npz',allow_pickle=False) as f:
        x={k:torch.from_numpy(f[k].copy()) for k in f.files}
    assert construct_pooled_features(x).shape==(414,)
    g,n=construct_clinical_grid({'inputs':{k:v[0] for k,v in x.items()}},verified_time_formula=True,feature_lookup={f:i for i,f in enumerate(REG['moment_feature_ids'])})
    with np.load(U/'synthetic_examples/U06D1_synthetic_moment_grid.npz',allow_pickle=False) as f: np.testing.assert_array_equal(g,f['X'][0])
    assert n==22

def test_history():
    data=json.loads((U/'synthetic_examples/U07B_actual_history_aware_predictions.json').read_text())
    for r in data['scenarios']:
        status,q=history_adjust(r['original_probabilities'],r['history'])
        assert status==r['status']
        if q is not None: np.testing.assert_allclose(q,r['masked_probabilities'],atol=1e-12)

def test_encoder_explicit_dependencies():
    # Toy vocabulary and statistics only; not the frozen research artifacts.
    from src.inference.clinical import ID_FIELDS
    vocab={k:dict(PAD=0,UNK=1,MISSING=2,NO_EVENT=3) for k in ID_FIELDS.values()}
    token=make_feature('test','unit','NUMERIC_RECORD')
    for key,value in [('feature_vocabulary',token),('event_type_vocabulary','NUMERIC_RECORD'),('source_vocabulary','test'),('unit_vocabulary','unit')]: vocab[key][value]=4
    stats=pd.DataFrame({'feature_token':[token],'percentile_01':[0.],'percentile_99':[10.],'median':[5.],'normalization_scale':[2.]}).set_index('feature_token')
    rows=[dict(time_hours=1.,availability_hours=1.,feature_name='test',unit='unit',event_type='NUMERIC_RECORD',source_family='test',source_event_id='fake',numeric_value=7.)]
    x,a,_=encode_clinical_events(rows,VOCAB=vocab,STATS=stats)
    assert x['numeric_values'].item()==1 and a['original_events']==1
    rows[0]['availability_hours']=13
    import pytest
    with pytest.raises(AssertionError): encode_clinical_events(rows,VOCAB=vocab,STATS=stats)

def test_comparator_architecture_interfaces():
    from src.inference.comparators import VOCAB_SIZES,CONTINUOUS_FIELDS,prob
    from phase4a.original_transformer import CorrectionEventTransformer
    from src.models.standard_matched_transformer import StandardMatchedTransformer
    from src.models.matched_strats import MatchedSTraTS
    config=json.loads((ROOT/'phase4a/config_2026.json').read_text())['model_description']['model_config']
    config.update(model_dimension=128,number_of_heads=4,feedforward_dimension=256,dropout=.25)
    with np.load(U/'synthetic_examples/U04C_synthetic_encoded_inputs.npz',allow_pickle=False) as f: x={k:torch.from_numpy(f[k].copy()) for k in f.files}
    with torch.inference_mode():
        for model,n in [(CorrectionEventTransformer(VOCAB_SIZES,config),355844),(StandardMatchedTransformer(VOCAB_SIZES,CONTINUOUS_FIELDS),300164)]:
            assert sum(p.numel() for p in model.parameters())==n
            assert prob(model.eval()(x)).shape==(4,)
        model=MatchedSTraTS(json.loads((ROOT/'configs/models/strats.json').read_text())).eval()
        assert sum(p.numel() for p in model.parameters())==307376
        assert prob(model(torch.ones(1,22),x['absolute_time'],torch.ones(1,22,dtype=torch.long),x['valid_event_mask'])).shape==(4,)

def test_manuscript_moment_aggregate_consistency():
    path=next((ROOT/'evidence/manuscript/02_final_aggregate_evidence').glob('*nine_model_test_metrics.csv'))
    main=pd.read_csv(path).set_index('model_id')
    m=pd.read_csv(ROOT/'evidence/moment/moment_reproduced_test_metrics.csv').set_index('model_id')
    assert len(main)==9 and (main.n==2735).all()
    assert main.macro_ap.idxmax()=='V4'
    for metric in ['macro_ap','macro_auroc','accuracy','balanced_accuracy','macro_f1','multiclass_brier','log_loss']:
        other='multiclass_brier_sum' if metric=='multiclass_brier' else metric
        np.testing.assert_allclose(m[metric],main.loc[m.index,other],atol=1e-7,rtol=0)

def test_pool_rejects_multiple_records():
    import pytest
    with np.load(U/'synthetic_examples/U04C_synthetic_encoded_inputs.npz',allow_pickle=False) as f:
        x={k:np.repeat(f[k],2,axis=0) for k in f.files}
    with pytest.raises(ValueError): construct_pooled_features(x)
