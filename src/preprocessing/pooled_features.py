"""Portable adapter of recovered verified_pooled_reconstruction.py.

The original globals SCALER_MEAN and SCALER_SCALE are explicit arguments.
The original feature pooling, clipping, ordering and scaling are retained.
Local manifests and arrays must come from authorized storage.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def reconstruct_pool_fixed(sequence_root, expected_ids, scaler_mean, scaler_scale):
    sequence_root = Path(sequence_root)
    scaler_mean = np.asarray(scaler_mean)
    scaler_scale = np.asarray(scaler_scale)
    assert scaler_mean.shape == scaler_scale.shape == (414,)
    assert np.isfinite(scaler_mean).all()
    assert np.isfinite(scaler_scale).all() and (scaler_scale > 0).all()
    manifest = pd.read_csv(sequence_root / "sequence_manifest.csv")
    expected_ids = np.asarray(expected_ids)
    expected_set = set(expected_ids)
    result = {}
    for row in manifest.itertuples():
        path = Path(row.path)
        assert sha256_file(path) == row.sha256
        with np.load(path, allow_pickle=False) as data:
            ids = data["stay_ids"]
            offsets = data["offsets"]
            feature = data["feature_ids"]
            category = data["category_ids"]
            numeric = data["numeric_values"]
            numeric_present = data["numeric_present"].astype(bool)
            categorical_present = data["categorical_present"].astype(bool)
            for j, sid in enumerate(ids):
                sid = int(sid)
                if sid not in expected_set:
                    continue
                assert sid not in result
                a, b = offsets[j:j+2]
                f = feature[a:b].astype(int)
                c = category[a:b].astype(int)
                v = np.clip(numeric[a:b].astype(np.float64), -10.0, 10.0)
                nm = numeric_present[a:b]
                cm = categorical_present[a:b]
                length = b-a
                assert length > 0
                assert (f >= 0).all() and (f < 103).all()
                assert (c >= 0).all() and (c < 105).all()
                counts = np.bincount(f[nm], minlength=103)
                sums = np.bincount(f[nm], weights=v[nm], minlength=103)
                means = np.divide(sums, counts, out=np.zeros(103), where=counts > 0)
                last_values = np.zeros(103)
                for fid, value in zip(f[nm], v[nm]):
                    last_values[fid] = value
                feature_fraction = np.bincount(f, minlength=103) / length
                category_fraction = np.bincount(c[cm], minlength=105) / length
                vector = np.concatenate([means, last_values, feature_fraction, category_fraction])
                assert vector.shape == (414,)
                result[sid] = vector
    assert set(result) == expected_set
    raw = np.stack([result[int(sid)] for sid in expected_ids])
    return (raw-scaler_mean) / scaler_scale
