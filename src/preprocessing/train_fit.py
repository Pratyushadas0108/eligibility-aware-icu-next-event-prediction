"""Portable fitting core adapted from notebook 13_final, original cell 161 (R149).

Input: validated, pre-landmark active component DataFrames with the original
schema. Upstream roster, event availability and manifest validation remain
required. Call before latest-512 truncation. No clinical data is bundled.
"""
import json
import numpy as np
import pandas as pd

RESERVED = {"PAD": 0, "UNK": 1, "MISSING": 2, "NO_EVENT": 3}

def feature_token(name, unit, event_type):
    return json.dumps([str(name), str(unit), str(event_type)],
                      ensure_ascii=False, separators=(",", ":"))

def category_token(feature, value):
    return json.dumps([str(feature), str(value)],
                      ensure_ascii=False, separators=(",", ":"))

def fit_train_components(components):
    token_sets = {name: set() for name in ["feature", "event_type", "source", "unit", "category"]}
    numeric_samples = {}
    train_events = 0
    for frame in components:
        assert frame["source_event_id"].is_unique
        assert frame[["feature_name","unit","event_type","source_family"]].notna().all().all()
        present = frame["numeric_value"].notna().to_numpy()
        assert np.array_equal(frame["numeric_present"].to_numpy().astype(bool), present)
        assert np.isfinite(frame.loc[present,"numeric_value"].to_numpy(float)).all()
        train = frame.loc[frame["dataset_split"].eq("TRAIN")].copy()
        train_events += len(train)
        train["_feature_token"] = [
            feature_token(*row) for row in train[["feature_name","unit","event_type"]].itertuples(index=False,name=None)
        ]
        token_sets["feature"].update(train["_feature_token"].unique())
        token_sets["event_type"].update(train["event_type"].astype(str).unique())
        token_sets["source"].update(train["source_family"].astype(str).unique())
        token_sets["unit"].update(train["unit"].astype(str).unique())
        categorical = train.loc[train["categorical_value"].notna()]
        token_sets["category"].update(category_token(feature,value) for feature,value in
            categorical[["_feature_token","categorical_value"]].drop_duplicates().itertuples(index=False,name=None))
        for token, group in train.loc[train["numeric_value"].notna()].groupby("_feature_token",sort=False):
            numeric_samples.setdefault(token,[]).append(group["numeric_value"].to_numpy(dtype=np.float64))
    assert train_events > 0
    stats_rows = []
    for token in sorted(numeric_samples):
        values = np.concatenate(numeric_samples[token])
        assert len(values) and np.isfinite(values).all()
        q01,q25,median,q75,q99 = np.quantile(values,[0.01,0.25,0.5,0.75,0.99],method="linear")
        iqr = q75-q25
        stats_rows.append({"feature_token":token,"train_numeric_events":len(values),
            "percentile_01":float(q01),"percentile_25":float(q25),"median":float(median),
            "percentile_75":float(q75),"percentile_99":float(q99),
            "normalization_scale":float(iqr) if iqr>0 else 1.0,
            "scale_rule":"IQR" if iqr>0 else "UNIT_SCALE_ZERO_IQR"})
    stats = pd.DataFrame(stats_rows)
    assert stats["feature_token"].is_unique
    assert stats["normalization_scale"].gt(0).all()
    vocabularies = {}
    for name, values in token_sets.items():
        assert not set(RESERVED).intersection(values)
        vocabulary = dict(RESERVED)
        vocabulary.update({token:index for index,token in enumerate(sorted(values),start=4)})
        vocabularies[name+"_vocabulary"] = vocabulary
    return stats,vocabularies,train_events
