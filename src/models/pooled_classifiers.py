"""XGBoost factory from recovered frozen settings. Input: already TRAIN-scaled 414-dimensional pooled features."""
import numpy as np

def make_xgboost(seed):
    from xgboost import XGBClassifier
    if seed not in (2026, 2027, 2028):
        raise ValueError("Use a recorded seed")
    return XGBClassifier(objective="multi:softprob", num_class=4, eval_metric="mlogloss", tree_method="hist", n_estimators=400, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0, n_jobs=2, device="cpu", max_depth=3, min_child_weight=1, random_state=seed)

def predict_pooled_ensemble(models, X):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != 414 or not np.isfinite(X).all():
        raise ValueError("Expected finite 414-dimensional pooled input")
    if not models:
        raise ValueError("Supply fitted models")
    ps=[]
    for model in models:
        if list(model.classes_) != [0,1,2,3]:
            raise ValueError("Unexpected class order")
        p = np.asarray(model.predict_proba(X), dtype=np.float64)
        if p.shape != (len(X),4) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1),1,atol=1e-6):
            raise ValueError("Invalid probabilities")
        ps.append(p)
    return np.mean(ps,axis=0)


def make_logistic():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=0.01, solver="lbfgs", penalty="l2", class_weight=None, random_state=2026, max_iter=2000)
