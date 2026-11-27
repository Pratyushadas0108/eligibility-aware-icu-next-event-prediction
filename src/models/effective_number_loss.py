"""Extracted effective-number loss rule from original V4 notebook."""
import numpy as np
import torch
from torch import nn

EFFECTIVE_BETA = 0.999

def effective_number_loss(train_counts, device='cpu'):
    counts = np.asarray(train_counts)
    if counts.shape != (4,) or not np.isfinite(counts).all() or not (counts > 0).all():
        raise ValueError('Four positive finite TRAIN class counts required')
    weights = (1-EFFECTIVE_BETA) / (1-np.power(EFFECTIVE_BETA, counts))
    weights /= weights.mean()
    return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
