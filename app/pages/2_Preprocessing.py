import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from common import BLUE, P, fitted_preprocessor, page, splits, tables

page("Preprocessing", "Every rule here is the code the models use (src/prep.py). Nothing learns from the target before the split.")
raw, full, log = tables()
train, valid, test = splits()

st.subheader("1 · Cleaning steps and rows affected")
st.dataframe(pd.DataFrame(log, columns=["step", "rows"]), use_container_width=True, hide_index=True)

st.subheader("2 · Outcome labels")
st.write("Free-text decisions are mapped to *granted* or *refused*; everything else is excluded because it is not a final planning decision.")
mapping = pd.DataFrame({"decision text": P.tidy(raw.Decision), "mapped to": P.decision_group(raw.Decision)})
summary = mapping.value_counts().rename("rows").reset_index()
st.dataframe(summary.groupby("mapped to").agg(distinct_texts=("decision text", "size"), rows=("rows", "sum")), use_container_width=True)
group = st.selectbox("Show the decision texts mapped to", sorted(summary["mapped to"].unique()), index=sorted(summary["mapped to"].unique()).index("refused"))
st.dataframe(summary[summary["mapped to"] == group][["decision text", "rows"]], use_container_width=True, hide_index=True)

st.subheader("3 · Site-area units")
ratio = (raw.AreaofSite / raw.PolygonHa).replace([np.inf, -np.inf], np.nan).where(lambda r: r > 0)
units = pd.DataFrame({"median recorded / polygon area": ratio.groupby(raw.PlanningAuthority).median(), "unit inferred": P.area_units(raw)})
st.write("Four Dublin-region authorities record square metres, the rest hectares; the ratio to the measured polygon area shows it.")
st.dataframe(units.sort_values("median recorded / polygon area").style.format({"median recorded / polygon area": "{:,.3f}"}), use_container_width=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
before = raw.dropna(subset=["AreaofSite", "PolygonHa"]).query("AreaofSite > 0 and PolygonHa > 0").sample(4000, random_state=0)
after = full.dropna(subset=["SiteHa", "PolygonHa"]).query("SiteHa > 0 and PolygonHa > 0").sample(4000, random_state=0)
axes[0].scatter(before.PolygonHa, before.AreaofSite, s=3, alpha=.4); axes[0].set_title("before correction")
axes[1].scatter(after.PolygonHa, after.SiteHa, s=3, alpha=.4, color=BLUE); axes[1].set_title("after correction")
for a in axes:
    a.set(xscale="log", yscale="log", xlabel="polygon area (ha)", ylabel="recorded area")
st.pyplot(fig)

st.subheader("4 · Features, split and pipeline")
st.markdown("""
| Columns | Transformation |
|---|---|
| site area, floor area, units, description words, units per hectare, floor-to-site ratio | median imputation with missing indicator → `log1p` → standardise |
| latitude, longitude | median imputation → standardise |
| indicator and keyword flags (13) | unchanged |
| authority, application type, one-off house, month, weekday | one-hot (categories under 20 rows grouped) |
| description | TF-IDF of words and word pairs (2,000 terms) |

Excluded because they are only known after submission: decision, status, decision date, withdrawal date, appeal outcome, further-information date.
""")
c1, c2, c3 = st.columns(3)
for col, name, frame in ((c1, "Train (received 2023–24)", train), (c2, "Validation (Jan–Jun 2025)", valid), (c3, "Test (Jul–Dec 2025)", test)):
    col.metric(name, f"{len(frame):,}", f"{frame.Refused.mean():.1%} refused", delta_color="off")

st.subheader("5 · Try the pipeline on a description")
text = st.text_area("Development description", "Construction of a new two storey dwelling house, garage, wastewater treatment system and all associated site works.")
if text.strip():
    desc = pd.Series([text.lower()])
    flags = {k: int(desc.str.contains(v, regex=True).iloc[0]) for k, v in P.KEYWORDS.items()}
    st.write("Keyword flags:", {k[3:].replace("_", " "): v for k, v in flags.items() if v} or "none")
    tfidf = fitted_preprocessor().named_transformers_["text"]
    vec = tfidf.transform(desc)
    terms = np.array(tfidf.get_feature_names_out())
    idx = vec.nonzero()[1]
    st.dataframe(pd.DataFrame({"term": terms[idx], "tf-idf weight": np.asarray(vec[0, idx].todense()).ravel()}).sort_values("tf-idf weight", ascending=False).head(15), use_container_width=True, hide_index=True)
