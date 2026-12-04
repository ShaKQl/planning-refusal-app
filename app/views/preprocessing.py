import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import theme
from common import BLUE, P, fitted_preprocessor, splits, tables

theme.hero("Preprocessing", "The cleaning, labelling and feature rules used by the models.",
           ["clean", "label", "correct units", "engineer features", "time split"], eyebrow="Part C · data preparation")
raw, full, log = tables()
train, valid, test = splits()

theme.section("1 · Cleaning steps and rows affected")
st.dataframe(pd.DataFrame(log, columns=["step", "rows"]), use_container_width=True, hide_index=True)

theme.section("2 · Outcome labels", "free-text decisions become granted or refused; everything else is excluded")
mapping = pd.DataFrame({"decision text": P.tidy(raw.Decision), "mapped to": P.decision_group(raw.Decision)})
summary = mapping.value_counts().rename("rows").reset_index()
by_group = summary.groupby("mapped to").agg(distinct_texts=("decision text", "size"), rows=("rows", "sum"))
c1, c2 = st.columns([2, 3])
with c1:
    theme.bars("Rows per mapped outcome", by_group["rows"].astype(float), suffix="", fmt="{:,.0f}")
with c2:
    groups = sorted(summary["mapped to"].unique())
    group = st.selectbox("Show the decision texts mapped to", groups, index=groups.index("refused"))
    st.dataframe(summary[summary["mapped to"] == group][["decision text", "rows"]], use_container_width=True, hide_index=True, height=300)

theme.section("3 · Site-area units", "four authorities record square metres, the rest hectares")
ratio = (raw.AreaofSite / raw.PolygonHa).replace([np.inf, -np.inf], np.nan).where(lambda r: r > 0)
units = pd.DataFrame({"median recorded / polygon area": ratio.groupby(raw.PlanningAuthority).median(), "unit inferred": P.area_units(raw)})
c1, c2 = st.columns([2, 3])
c1.dataframe(units.sort_values("median recorded / polygon area").style.format({"median recorded / polygon area": "{:,.3f}"}), use_container_width=True, height=420)
with c2:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    before = raw.dropna(subset=["AreaofSite", "PolygonHa"]).query("AreaofSite > 0 and PolygonHa > 0").sample(4000, random_state=0)
    after = full.dropna(subset=["SiteHa", "PolygonHa"]).query("SiteHa > 0 and PolygonHa > 0").sample(4000, random_state=0)
    axes[0].scatter(before.PolygonHa, before.AreaofSite, s=3, alpha=.4, color=theme.WARM); axes[0].set_title("before correction")
    axes[1].scatter(after.PolygonHa, after.SiteHa, s=3, alpha=.4, color=BLUE); axes[1].set_title("after correction")
    for a in axes:
        a.set(xscale="log", yscale="log", xlabel="polygon area (ha)", ylabel="recorded area")
    st.pyplot(fig)

theme.section("4 · Features, split and pipeline")
st.markdown("""
| Columns | Transformation |
|---|---|
| site area, floor area, units, description words, units per hectare, floor-to-site ratio | median imputation with missing indicator → `log1p` → standardise |
| latitude, longitude | median imputation → standardise |
| indicator and keyword flags (13) | unchanged |
| authority, application type, one-off house, month, weekday | one-hot (categories under 20 rows grouped) |
| description | TF-IDF of words and word pairs (2,000 terms) |
""")
theme.callout("<b>Excluded because they are only known after submission:</b> decision, status, decision date, withdrawal date, appeal outcome, further-information date.", "warn")
theme.kpis([
    {"label": "Train · received 2023–24", "value": len(train) / 1000, "decimals": 1, "unit": "k", "note": f"{train.Refused.mean():.1%} refused"},
    {"label": "Validation · Jan–Jun 2025", "value": len(valid) / 1000, "decimals": 1, "unit": "k", "note": f"{valid.Refused.mean():.1%} refused"},
    {"label": "Test · Jul–Dec 2025", "value": len(test) / 1000, "decimals": 1, "unit": "k", "note": f"{test.Refused.mean():.1%} refused", "warm": True},
])

theme.section("5 · Try the pipeline on a description")
text = st.text_area("Development description", "Construction of a new two storey dwelling house, garage, wastewater treatment system and all associated site works.")
if text.strip():
    desc = pd.Series([text.lower()])
    flags = [k[3:].replace("_", " ") for k, v in P.KEYWORDS.items() if desc.str.contains(v, regex=True).iloc[0]]
    theme.callout("Keyword themes found: <b>" + (", ".join(flags) if flags else "none") + "</b>")
    tfidf = fitted_preprocessor().named_transformers_["text"]
    vec = tfidf.transform(desc)
    terms, idx = np.array(tfidf.get_feature_names_out()), vec.nonzero()[1]
    weights = pd.Series(np.asarray(vec[0, idx].todense()).ravel(), index=terms[idx]).sort_values(ascending=False)
    theme.bars("Strongest TF-IDF terms", weights, suffix="", fmt="{:.2f}", limit=10)
