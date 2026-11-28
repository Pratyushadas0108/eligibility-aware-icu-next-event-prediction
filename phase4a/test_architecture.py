import json
from pathlib import Path
import unittest
import torch
from .v4_temporal_transformer import V4TemporalTransformer
from .effective_number_loss import effective_number_loss

class V4Tests(unittest.TestCase):
    def test_forward_gradient(self):
        c=json.loads(Path(__file__).with_name('config_2026.json').read_text())['model_description']
        v=dict(zip(['feature_vocabulary','event_type_vocabulary','source_vocabulary','unit_vocabulary','category_vocabulary'],[103,6,15,29,105]))
        m=V4TemporalTransformer(v,c['model_config'],512,relative_time=True,pooling='cls').eval()
        self.assertEqual(sum(p.numel() for p in m.parameters()),1235812)
        x={k:torch.ones(2,5,dtype=torch.long) for k in m.base.embeddings}
        x.update({k:torch.zeros(2,5) for k in m.base.continuous_fields})
        x['absolute_time']=torch.tensor([[0.,1,2,3,4],[0,1,2,0,0]])
        x['valid_event_mask']=torch.tensor([[1,1,1,1,1],[1,1,1,0,0]],dtype=torch.bool)
        y=m(x)
        self.assertEqual(tuple(y.shape),(2,4))
        self.assertTrue(torch.isfinite(y).all())
        loss=effective_number_loss([100,300,20,10])(y,torch.tensor([0,3]))
        loss.backward()
        self.assertTrue(torch.isfinite(m.relative_time_projection[0].weight.grad).all())
    def test_loss(self):
        w=effective_number_loss([100,300,20,10]).weight
        self.assertAlmostEqual(float(w.mean()),1.,places=6)
        self.assertGreater(float(w[3]),float(w[1]))
