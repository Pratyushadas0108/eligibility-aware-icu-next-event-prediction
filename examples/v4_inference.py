"""Research-only inference on already encoded inputs; no clinical data included."""
import json
from pathlib import Path
import torch
from phase4a.v4_temporal_transformer import V4TemporalTransformer
CLASSES = ("No selected event", "AKI", "Invasive ventilation", "Vasopressor initiation")
VOCAB = dict(zip(["feature_vocabulary", "event_type_vocabulary", "source_vocabulary", "unit_vocabulary", "category_vocabulary"], [103,6,15,29,105]))
def build_model():
    config=json.loads((Path(__file__).resolve().parents[1]/"phase4a/config_2026.json").read_text())["model_description"]["model_config"]
    return V4TemporalTransformer(VOCAB,config,512,relative_time=True,pooling="cls").eval()
@torch.inference_mode()
def predict_encoded(models, inputs):
    if len(models)!=3: raise ValueError("Expected three ensemble members")
    if inputs["valid_event_mask"].ndim!=2 or not inputs["valid_event_mask"].any(dim=1).all(): raise ValueError("Each example needs at least one valid event")
    probabilities=torch.stack([m.eval()(inputs).softmax(-1) for m in models]).mean(0)
    if not torch.isfinite(probabilities).all(): raise ValueError("Nonfinite output")
    return probabilities

def synthetic_inputs(model):
    x={k:torch.ones(1,5,dtype=torch.long) for k in model.base.embeddings}
    x.update({k:torch.zeros(1,5) for k in model.base.continuous_fields})
    x["absolute_time"]=torch.tensor([[0.,0.2,0.4,0.6,0.8]])
    x["valid_event_mask"]=torch.ones(1,5,dtype=torch.bool)
    return x
if __name__=="__main__":
    torch.manual_seed(2026)
    models=[build_model() for _ in range(3)]
    p=predict_encoded(models,synthetic_inputs(models[0]))
    print("SYNTHETIC RANDOM-WEIGHT SMOKE TEST ONLY — NOT TRAINED CLINICAL PREDICTIONS")
    print(dict(zip(CLASSES,p[0].tolist())))
    assert torch.allclose(p.sum(-1),torch.ones(1))
