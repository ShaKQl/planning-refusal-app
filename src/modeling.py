from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import prep as P

SEED = 42
SCORING = "average_precision"
CACHE = Path(__file__).resolve().parents[1] / "models" / "tuned.joblib"


def model_grid(pos_weight: float) -> dict:
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, solver="liblinear"),
            {"clf__C": [0.03, 0.1, 0.3, 1.0, 3.0], "clf__class_weight": [None, "balanced"]}),
        "Naive Bayes (Bernoulli)": (
            BernoulliNB(binarize=0.0),
            {"clf__alpha": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"clf__max_depth": [6, 10, 16, None], "clf__min_samples_leaf": [20, 100],
             "clf__class_weight": [None, "balanced"]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
            {"clf__min_samples_leaf": [2, 10], "clf__max_features": ["sqrt", 0.05],
             "clf__class_weight": [None, "balanced_subsample"]}),
        "XGBoost": (
            XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.4, eval_metric="logloss",
                          tree_method="hist", random_state=SEED, n_jobs=-1),
            {"clf__max_depth": [3, 6], "clf__learning_rate": [0.03, 0.1],
             "clf__scale_pos_weight": [1.0, round(pos_weight, 2)]}),
    }


def make_model(estimator) -> Pipeline:
    return Pipeline([("pre", P.make_preprocessor()), ("clf", estimator)])


def chronological(train: pd.DataFrame) -> pd.DataFrame:
    return train.sort_values(["ReceivedDate", "OBJECTID"])


def tune_all(train: pd.DataFrame, verbose: bool = True):
    train = chronological(train)
    X, y = train[P.FEATURES], train[P.TARGET]
    cv = TimeSeriesSplit(n_splits=4)
    pos_weight = float((y == 0).sum() / (y == 1).sum())
    fitted, summary, details = {}, [], {}
    for name, (estimator, grid) in model_grid(pos_weight).items():
        start = time.time()
        outer_jobs = 1 if name in ("Random Forest", "XGBoost") else 4
        search = GridSearchCV(make_model(estimator), grid, cv=cv, scoring=SCORING, n_jobs=outer_jobs,
                              return_train_score=True)
        search.fit(X, y)
        i = search.best_index_
        res = search.cv_results_
        summary.append({"model": name, "best parameters": {k[5:]: v for k, v in search.best_params_.items()},
                        "candidates": len(res["params"]), "CV PR AUC": search.best_score_,
                        "sd": res["std_test_score"][i], "train PR AUC": res["mean_train_score"][i],
                        "seconds": round(time.time() - start)})
        details[name] = pd.DataFrame(res)
        fitted[name] = search.best_estimator_
        if verbose:
            s = summary[-1]
            print(f"{name:24s} CV PR AUC {s['CV PR AUC']:.3f} (train {s['train PR AUC']:.3f}) "
                  f"{s['best parameters']}  {s['seconds']} s", flush=True)
    dummy = make_model(DummyClassifier(strategy="prior")).fit(X, y)
    return {"Baseline (prior)": dummy, **fitted}, pd.DataFrame(summary).set_index("model"), details


def load_or_tune(train: pd.DataFrame, cache: Path = CACHE, verbose: bool = True):
    if cache.exists():
        print(f"loaded tuned models from {cache.name} (delete it to tune again)")
        return joblib.load(cache)
    result = tune_all(train, verbose)
    cache.parent.mkdir(exist_ok=True)
    joblib.dump(result, cache, compress=3)
    return result


def best_threshold(y, p, beta: float = 1.0) -> float:
    grid = np.unique(np.quantile(p, np.linspace(0.01, 0.995, 200)))
    scores = [fbeta_score(y, p >= t, beta=beta, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def metrics(y, p, threshold: float) -> dict:
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": threshold, "TPR (recall)": recall_score(y, pred, zero_division=0), "TNR": tn / (tn + fp),
            "Precision": precision_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0),
            "F2": fbeta_score(y, pred, beta=2, zero_division=0), "Balanced acc.": balanced_accuracy_score(y, pred),
            "Accuracy": accuracy_score(y, pred), "ROC AUC": roc_auc_score(y, p),
            "PR AUC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def probabilities(models: dict, frame: pd.DataFrame) -> dict:
    return {name: m.predict_proba(frame[P.FEATURES])[:, 1] for name, m in models.items()}


def bootstrap_difference(y, p_a, p_b, n: int = 1000) -> tuple[float, float, float]:
    rng = np.random.default_rng(SEED)
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs.append(average_precision_score(y[i], p_a[i]) - average_precision_score(y[i], p_b[i]))
    return float(np.mean(diffs)), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def ablation(model: Pipeline, train: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    from sklearn.base import clone
    groups = {"all features": [], "without description text and keywords": ["text", "keywords"],
              "without planning authority and location": ["place"],
              "text and keywords only": ["tabular"]}
    rows = []
    for label, removed in groups.items():
        candidate = clone(model)
        keep = []
        for name, step, cols in candidate.named_steps["pre"].transformers:
            if "text" in removed and name == "text":
                continue
            if "tabular" in removed and name not in ("text", "binary"):
                continue
            if name == "binary":
                if "keywords" in removed:
                    cols = [c for c in cols if not c.startswith("kw_")]
                if "tabular" in removed:
                    cols = [c for c in cols if c.startswith("kw_")]
            if "place" in removed:
                if name == "plain":
                    continue
                if name == "categorical":
                    cols = [c for c in cols if c != "PlanningAuthority"]
            keep.append((name, step, cols))
        candidate.set_params(pre__transformers=keep)
        candidate.fit(train[P.FEATURES], train[P.TARGET])
        p = candidate.predict_proba(valid[P.FEATURES])[:, 1]
        rows.append({"features": label, "validation PR AUC": average_precision_score(valid[P.TARGET], p),
                     "validation ROC AUC": roc_auc_score(valid[P.TARGET], p)})
    return pd.DataFrame(rows).set_index("features")
