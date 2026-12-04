import time

import pandas as pd
import streamlit as st

import modeling as M
import theme
from common import P, splits, tuning

theme.hero("Model training", "Five algorithms tuned with time-ordered cross-validation, plus a live trainer.",
           ["expanding-window CV", "scored by PR AUC", "grid search"], eyebrow="Part D · modelling")
tune = tuning().set_index("model")

theme.section("Grid search results", "four expanding-window folds, 2023–2024")
best = tune["CV PR AUC"].astype(float)
c1, c2 = st.columns([3, 2])
with c1:
    st.dataframe(tune[["best parameters", "candidates", "CV PR AUC", "sd", "train PR AUC", "seconds"]].style.format(
        {"CV PR AUC": "{:.3f}", "sd": "{:.3f}", "train PR AUC": "{:.3f}"}).background_gradient(subset=["CV PR AUC"], cmap="Oranges"), use_container_width=True)
with c2:
    theme.bars("Cross-validated PR AUC", best, suffix="", fmt="{:.3f}")
theme.callout("The gap between the training and cross-validated score shows overfitting, largest for Random Forest and XGBoost. "
              "Class weights did not improve the ranking score; the decision threshold handles the imbalance.", "note")

theme.section("Train a model yourself", "trains on a sample of 2023–2024 and scores January–June 2025")
st.caption("Random Forest is left out because one fit takes about ten minutes.")
train, valid, _ = splits()
name = st.selectbox("Algorithm", ["Logistic Regression", "Naive Bayes (Bernoulli)", "Decision Tree", "XGBoost"])
rows = st.slider("Training rows", 5_000, len(train), 15_000, step=5_000)
c1, c2, c3 = st.columns(3)
if name == "Logistic Regression":
    from sklearn.linear_model import LogisticRegression
    est = LogisticRegression(C=c1.select_slider("C (inverse regularisation)", [0.03, 0.1, 0.3, 1.0, 3.0], 1.0), class_weight=c2.selectbox("class_weight", [None, "balanced"]),
                             max_iter=3000, solver="liblinear")
elif name == "Naive Bayes (Bernoulli)":
    from sklearn.naive_bayes import BernoulliNB
    est = BernoulliNB(alpha=c1.select_slider("alpha (smoothing)", [0.03, 0.1, 0.3, 1.0, 3.0, 10.0], 0.1), binarize=0.0)
elif name == "Decision Tree":
    from sklearn.tree import DecisionTreeClassifier
    est = DecisionTreeClassifier(max_depth=c1.select_slider("max_depth", [3, 6, 10, 16, 30], 10),
                                 min_samples_leaf=c2.select_slider("min_samples_leaf", [5, 20, 50, 100, 300], 100), random_state=42)
else:
    from xgboost import XGBClassifier
    est = XGBClassifier(max_depth=c1.select_slider("max_depth", [2, 3, 4, 6, 8], 4), learning_rate=c2.select_slider("learning_rate", [0.03, 0.1, 0.3], 0.1),
                        n_estimators=c3.select_slider("n_estimators", [50, 100, 200], 100), subsample=0.8, colsample_bytree=0.4,
                        tree_method="hist", eval_metric="logloss", random_state=42, n_jobs=2)
if st.button("Train and evaluate", type="primary"):
    sample = train.sample(rows, random_state=42)
    start = time.time()
    with st.spinner("Fitting preprocessing and model…"):
        model = M.make_model(est).fit(sample[P.FEATURES], sample[P.TARGET])
        p = model.predict_proba(valid[P.FEATURES])[:, 1]
        result = M.metrics(valid[P.TARGET], p, M.best_threshold(valid[P.TARGET], p))
    st.success(f"Done in {time.time() - start:.0f} s on {rows:,} training rows.")
    theme.kpis([
        {"label": "PR AUC", "value": result["PR AUC"], "decimals": 2, "note": f"baseline {valid[P.TARGET].mean():.2f}"},
        {"label": "ROC AUC", "value": result["ROC AUC"], "decimals": 2},
        {"label": "Recall (TPR)", "value": result["TPR (recall)"] * 100, "decimals": 1, "unit": "%", "warm": True},
        {"label": "Precision", "value": result["Precision"] * 100, "decimals": 1, "unit": "%"},
        {"label": "F1", "value": result["F1"], "decimals": 2},
    ])
    st.caption("Threshold chosen to maximise F1 on the validation period.")
