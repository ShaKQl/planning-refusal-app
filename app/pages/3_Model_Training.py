import time

import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, roc_auc_score

from common import P, page, splits, tuning

page("Model training", "Tuning results from the notebook, and a live trainer for your own settings.")
import modeling as M

st.subheader("Grid search results (4 expanding-window folds in 2023–2024, scored by PR AUC)")
st.dataframe(tuning().set_index("model")[["best parameters", "candidates", "CV PR AUC", "sd", "train PR AUC", "seconds"]].style.format(
    {"CV PR AUC": "{:.3f}", "sd": "{:.3f}", "train PR AUC": "{:.3f}"}), use_container_width=True)
st.caption("The gap between the training and cross-validated score shows overfitting (largest for Random Forest and XGBoost). "
           "Class weights did not improve the ranking score; the decision threshold deals with imbalance.")

st.subheader("Train a model yourself")
st.write("Fits the full preprocessing pipeline on a random sample of the training period and scores the validation period (January–June 2025). "
         "Random Forest is left out because it takes about ten minutes per fit.")
train, valid, _ = splits()
name = st.selectbox("Algorithm", ["Logistic Regression", "Naive Bayes (Bernoulli)", "Decision Tree", "XGBoost"])
rows = st.slider("Training rows", 5_000, len(train), 15_000, step=5_000)
c1, c2, c3 = st.columns(3)
params, est = {}, None
if name == "Logistic Regression":
    from sklearn.linear_model import LogisticRegression
    C = c1.select_slider("C (inverse regularisation)", [0.03, 0.1, 0.3, 1.0, 3.0], 1.0)
    cw = c2.selectbox("class_weight", [None, "balanced"])
    est = LogisticRegression(C=C, class_weight=cw, max_iter=3000, solver="liblinear")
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
        threshold = M.best_threshold(valid[P.TARGET], p)
        result = M.metrics(valid[P.TARGET], p, threshold)
    st.success(f"Done in {time.time() - start:.0f} s on {rows:,} training rows.")
    st.dataframe(pd.Series({k: v for k, v in result.items() if k not in ("TP", "FP", "FN", "TN")}, name="validation").to_frame().T.round(3), use_container_width=True)
    st.caption(f"Baseline PR AUC on this period = refusal rate = {valid[P.TARGET].mean():.3f}. Threshold chosen to maximise F1 on validation.")
