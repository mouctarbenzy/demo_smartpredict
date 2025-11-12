
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

USE_COLS = ["dT_dt","dT_elev","dT_elev_ema12","resid","load_ema","thermal_margin"]

def train_predict(feats, label_col="y48", random_state=42):
    X = feats[USE_COLS].fillna(0.0).astype(float)
    y = feats[label_col].astype(int)
    if y.sum() > 0 and y.sum() < len(y):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=random_state)
    else:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=random_state)
    clf = RandomForestClassifier(
        n_estimators=300, n_jobs=-1, class_weight="balanced_subsample", random_state=random_state
    )
    clf.fit(Xtr, ytr)
    p_te = clf.predict_proba(Xte)[:,1]
    try:
        auc = roc_auc_score(yte, p_te)
    except Exception:
        auc = float("nan")
    report = classification_report(yte, (p_te>=0.5).astype(int), zero_division=0, output_dict=True)
    feats = feats.copy()
    feats["risk"] = clf.predict_proba(X)[:,1]
    return clf, feats, auc, report

def persistent_alert(series_bool, window=6, at_least=3):
    return series_bool.rolling(window=window, min_periods=1).sum() >= at_least
