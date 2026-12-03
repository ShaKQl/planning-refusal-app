import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from common import BLUE, by_authority, evaluation, importance, page, scores

page("Evaluation", "Validation period (Jan–Jun 2025) selects thresholds and the model; the test period (Jul–Dec 2025) was scored once.")
import modeling as M
ev, valid_s, test_s = evaluation(), scores("valid"), scores("test")
final = ev["final_model"]
models = [m for m in test_s.columns if m not in ("OBJECTID", "refused", "authority", "type")]

part = st.radio("Period", ["test", "validation"], horizontal=True)
cols = ["threshold", "TPR (recall)", "TNR", "Precision", "F1", "F2", "ROC AUC", "PR AUC", "Brier", "Balanced acc.", "Accuracy"]
table = pd.DataFrame(ev[part]).T[cols].astype(float)
st.dataframe(table.style.format("{:.3f}").highlight_max(axis=0, color="#cfe2ff", subset=(table.index[1:], cols[1:8])), use_container_width=True)
st.caption(f"Final model, chosen by validation PR AUC: **{final}**. Thresholds maximise F1 on validation. "
           f"A rule that always predicts 'granted' has accuracy {1 - test_s.refused.mean():.3f}; accuracy is not used for selection.")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
y = test_s.refused.to_numpy()
for m in models:
    f, t, _ = roc_curve(y, test_s[m]); axes[0].plot(f, t, label=m)
    pr, rc, _ = precision_recall_curve(y, test_s[m]); axes[1].plot(rc, pr, label=m)
axes[0].plot([0, 1], [0, 1], "k--", lw=.8); axes[0].set(title="ROC (test)", xlabel="false positive rate", ylabel="true positive rate")
axes[1].axhline(y.mean(), color="k", ls="--", lw=.8); axes[1].set(title="Precision–recall (test)", xlabel="recall", ylabel="precision", ylim=(0, .8))
axes[1].legend(fontsize=7)
st.pyplot(fig)

st.subheader("Threshold explorer (test period)")
c1, c2 = st.columns([1, 2])
model = c1.selectbox("Model", models[1:], index=models[1:].index(final))
mode = c1.radio("Choose threshold by", ["slider", "cost of errors"])
p = test_s[model].to_numpy()
if mode == "slider":
    threshold = c1.slider("Decision threshold", 0.02, 0.9, float(ev["thresholds"][model]), 0.005)
else:
    cost_fp = c1.number_input("Cost of a false alarm (a granted application flagged)", 1.0, 1000.0, 1.0)
    cost_fn = c1.number_input("Cost of a missed refusal", 1.0, 1000.0, 5.0)
    pv, yv = valid_s[model].to_numpy(), valid_s.refused.to_numpy()
    grid = np.linspace(0.02, 0.9, 177)
    cost = [cost_fp * ((pv >= t) & (yv == 0)).sum() + cost_fn * ((pv < t) & (yv == 1)).sum() for t in grid]
    threshold = float(grid[int(np.argmin(cost))])
    c1.write(f"Threshold minimising cost on validation: **{threshold:.3f}**")
result = M.metrics(y, p, threshold)
fig, ax = plt.subplots(figsize=(4, 3.4))
ConfusionMatrixDisplay.from_predictions(y, (p >= threshold).astype(int), display_labels=["granted", "refused"], ax=ax, colorbar=False, cmap="Blues")
ax.grid(False)
c2.pyplot(fig)
c1.metric("Refusals found (recall)", f"{result['TPR (recall)']:.1%}")
c1.metric("Flags that are refusals (precision)", f"{result['Precision']:.1%}")
c1.metric("Granted left alone (TNR)", f"{result['TNR']:.1%}")

st.subheader("Review the riskiest applications first")
order = np.argsort(p)[::-1]
lift = pd.DataFrame({"share reviewed": [0.05, 0.10, 0.20, 0.30]})
lift["refusals found"] = [y[order[:int(s * len(y))]].sum() / y.sum() for s in lift["share reviewed"]]
lift["refusal rate in group"] = [y[order[:int(s * len(y))]].mean() for s in lift["share reviewed"]]
st.dataframe(lift.style.format({"share reviewed": "{:.0%}", "refusals found": "{:.1%}", "refusal rate in group": "{:.1%}"}), use_container_width=True, hide_index=True)
st.caption(f"Overall refusal rate in the test period: {y.mean():.1%}.")

st.subheader(f"What drives {final}")
imp = importance().head(12)[::-1]
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(imp.index, imp.values, color=BLUE); ax.set_xlabel("drop in validation PR AUC when the column is shuffled")
st.pyplot(fig)
st.caption("The description text matters far more than any other column; place and application type follow.")

st.subheader("Does it work equally well for every authority? (test period)")
st.dataframe(by_authority().set_index("authority").sort_values("ROC AUC").style.format("{:.3f}"), use_container_width=True)
st.caption("Flag rates range from a few percent to over 60%: the model partly reproduces each authority's refusal habits. "
           "It is a screening aid and must not decide applications.")
