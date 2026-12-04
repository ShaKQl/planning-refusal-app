import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

import modeling as M
import theme
from common import by_authority, evaluation, importance, scores

ev, valid_s, test_s = evaluation(), scores("valid"), scores("test")
final = ev["final_model"]
models = [m for m in test_s.columns if m not in ("OBJECTID", "refused", "authority", "type")]
t = ev["test"][final]

theme.hero("Evaluation", "Thresholds and the final model are chosen on validation; the test period is scored once.",
           ["validation Jan–Jun 2025", "test Jul–Dec 2025", "PR AUC · recall · specificity"], eyebrow="Part E · results", live=f"Final model: {final}")
theme.kpis([
    {"label": "PR AUC (test)", "value": t["PR AUC"], "decimals": 3, "note": f"baseline {ev['test']['Baseline (prior)']['PR AUC']:.3f}"},
    {"label": "ROC AUC (test)", "value": t["ROC AUC"], "decimals": 3},
    {"label": "Refusals found", "value": t["TPR (recall)"] * 100, "decimals": 1, "unit": "%", "warm": True, "note": "recall (TPR)"},
    {"label": "Granted left alone", "value": t["TNR"] * 100, "decimals": 1, "unit": "%", "note": "specificity (TNR)"},
    {"label": "Flags that are refusals", "value": t["Precision"] * 100, "decimals": 1, "unit": "%", "note": f"base rate {test_s.refused.mean():.1%}"},
])

theme.section("All models")
part = st.radio("Period", ["test", "validation"], horizontal=True)
cols = ["threshold", "TPR (recall)", "TNR", "Precision", "F1", "F2", "ROC AUC", "PR AUC", "Brier", "Balanced acc.", "Accuracy"]
table = pd.DataFrame(ev[part]).T[cols].astype(float)
st.dataframe(table.style.format("{:.3f}").highlight_max(axis=0, color="#dbe7e2", subset=(table.index[1:], cols[1:8])), use_container_width=True)
st.caption(f"Final model chosen by validation PR AUC. A rule that always predicts 'granted' has accuracy {1 - test_s.refused.mean():.3f}, so accuracy is not used for selection.")

theme.section("Curves", "test period")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
y = test_s.refused.to_numpy()
for m in models:
    f, tpr, _ = roc_curve(y, test_s[m]); axes[0].plot(f, tpr, label=m, lw=2.2 if m == final else 1.2)
    pr, rc, _ = precision_recall_curve(y, test_s[m]); axes[1].plot(rc, pr, label=m, lw=2.2 if m == final else 1.2)
axes[0].plot([0, 1], [0, 1], "k--", lw=.8); axes[0].set(title="ROC", xlabel="false positive rate", ylabel="true positive rate")
axes[1].axhline(y.mean(), color="k", ls="--", lw=.8); axes[1].set(title="Precision–recall", xlabel="recall", ylabel="precision", ylim=(0, .8))
axes[1].legend(fontsize=7)
st.pyplot(fig)

theme.section("Threshold explorer", "move the cut-off or set the cost of each error")
c1, c2 = st.columns([1, 2])
model = c1.selectbox("Model", models[1:], index=models[1:].index(final))
mode = c1.radio("Choose threshold by", ["slider", "cost of errors"])
p = test_s[model].to_numpy()
if mode == "slider":
    threshold = c1.slider("Decision threshold", 0.02, 0.9, float(ev["thresholds"][model]), 0.005)
else:
    cost_fp = c1.number_input("Cost of a false alarm", 1.0, 1000.0, 1.0)
    cost_fn = c1.number_input("Cost of a missed refusal", 1.0, 1000.0, 5.0)
    pv, yv = valid_s[model].to_numpy(), valid_s.refused.to_numpy()
    grid = np.linspace(0.02, 0.9, 177)
    cost = [cost_fp * ((pv >= g) & (yv == 0)).sum() + cost_fn * ((pv < g) & (yv == 1)).sum() for g in grid]
    threshold = float(grid[int(np.argmin(cost))])
    c1.write(f"Threshold minimising cost on validation: **{threshold:.3f}**")
result = M.metrics(y, p, threshold)
fig, ax = plt.subplots(figsize=(4.2, 3.4))
ConfusionMatrixDisplay.from_predictions(y, (p >= threshold).astype(int), display_labels=["granted", "refused"], ax=ax, colorbar=False, cmap="Greys")
ax.grid(False)
with c2:
    d1, d2 = st.columns([3, 2])
    d1.pyplot(fig)
    d2.metric("Refusals found (recall)", f"{result['TPR (recall)']:.1%}")
    d2.metric("Flags that are refusals (precision)", f"{result['Precision']:.1%}")
    d2.metric("Granted left alone (TNR)", f"{result['TNR']:.1%}")

theme.section("Review the riskiest applications first")
order = np.argsort(p)[::-1]
shares = [0.05, 0.10, 0.20, 0.30]
found = pd.Series({f"top {int(s * 100)}%": y[order[:int(s * len(y))]].sum() / y.sum() * 100 for s in shares})
rate = pd.Series({f"top {int(s * 100)}%": y[order[:int(s * len(y))]].mean() * 100 for s in shares})
c1, c2 = st.columns(2)
with c1:
    theme.bars("Share of all refusals found", found, warm_above=40, sort=False)
with c2:
    theme.bars("Refusal rate inside the group", rate, warm_above=y.mean() * 100, reference=y.mean() * 100, sort=False)

theme.section(f"What drives {final}", "change in validation PR AUC when a column is shuffled")
imp = importance().head(12)
theme.bars("Permutation importance", imp, suffix="", fmt="{:.3f}")
st.caption("The description text matters far more than any other column; place and application type follow.")

theme.section("Does it work equally well for every authority?", "test period")
st.dataframe(by_authority().set_index("authority").sort_values("ROC AUC").style.format("{:.3f}").background_gradient(subset=["ROC AUC"], cmap="Oranges"), use_container_width=True)
theme.callout("Flag rates range from a few percent to over 60%: the model partly reproduces each authority's refusal habits. "
              "It is a screening aid and must not decide applications.", "warn")
