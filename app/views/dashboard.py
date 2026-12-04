import numpy as np
import pandas as pd
import streamlit as st

import theme
from common import evaluation, tables

_, data, _ = tables()
ev = evaluation()
final = ev["final_model"]
test = ev["test"][final]

with st.sidebar:
    st.markdown("### Filters")
    authorities = st.multiselect("Planning authority", sorted(data.PlanningAuthority.unique()))
    types = st.multiselect("Application type", sorted(data.Type.unique()))
    years = st.slider("Year received", 2023, 2025, (2023, 2025))
view = data[data.ReceivedDate.dt.year.between(*years)]
if authorities:
    view = view[view.PlanningAuthority.isin(authorities)]
if types:
    view = view[view.Type.isin(types)]

theme.hero("Planning refusal dashboard",
           "How often planning applications in Ireland are refused, and how well a refusal can be predicted from the information available at submission.",
           [f"{len(data):,} decided applications", "31 planning authorities", "2023–2025", "CC BY 4.0"], live=f"Final model: {final}")
if view.empty:
    st.warning("No applications match the filters.")
    st.stop()

base = data.Refused.mean()
theme.kpis([
    {"label": "Applications with a decision", "value": len(view) / 1000, "decimals": 1, "unit": "k", "note": "granted or refused only"},
    {"label": "Refused", "value": view.Refused.mean() * 100, "decimals": 1, "unit": "%", "warm": True, "note": f"{(view.Refused.mean() - base) * 100:+.1f} pts vs all applications"},
    {"label": "Median site size", "value": view.SiteHa.median(), "decimals": 2, "unit": " ha", "note": "after unit correction"},
    {"label": "Model PR AUC (test)", "value": test["PR AUC"], "decimals": 2, "note": f"baseline {ev['test']['Baseline (prior)']['PR AUC']:.2f}"},
    {"label": "Refusals found (test)", "value": test["TPR (recall)"] * 100, "decimals": 1, "unit": "%", "note": f"at {test['TNR']:.0%} of granted left alone"},
])
st.caption("Refusal means the final decision was a refusal. Invalid, withdrawn, exempt, split and undecided cases are excluded (see Preprocessing). "
           "Model figures cover July–December 2025 and do not depend on the filters.")

theme.section("Volume and refusal rate over time", "applications per month")
monthly = view.groupby(view.ReceivedDate.dt.to_period("M").dt.to_timestamp()).Refused.agg(["size", "mean"])
c1, c2 = st.columns([3, 2])
c1.bar_chart(monthly["size"].rename("applications"), color=theme.BLUE, height=280)
c2.line_chart((monthly["mean"] * 100).rename("refused %"), color=theme.WARM, height=280)

theme.section("Where refusals concentrate", "orange bars are above the overall rate")
left, right = st.columns(2)
with left:
    t = view.groupby("Type").Refused.agg(["size", "mean"]).query("size >= 30")
    theme.bars("Refusal rate by application type", t["mean"] * 100, warm_above=base * 100, reference=base * 100)
    st.caption("Types with fewer than 30 applications in the selection are hidden.")
with right:
    a = view.groupby("PlanningAuthority").Refused.agg(["size", "mean"]).query("size >= 30")
    theme.bars("Refusal rate by planning authority", a["mean"] * 100, warm_above=base * 100, limit=14, reference=base * 100)
    st.caption("Fourteen highest rates shown.")

theme.section("Words in the description and refusal", "keyword themes in the description")
rows = []
for name in [c for c in view.columns if c.startswith("kw_")]:
    with_flag, without = view.loc[view[name] == 1, "Refused"], view.loc[view[name] == 0, "Refused"]
    if len(with_flag) >= 30 and len(without) >= 30:
        rows.append({"theme": name[3:].replace("_", " "), "applications": len(with_flag),
                     "refused % with": with_flag.mean() * 100, "refused % without": without.mean() * 100})
kw = pd.DataFrame(rows).set_index("theme")
if not kw.empty:
    kw["ratio"] = kw["refused % with"] / kw["refused % without"]
    st.dataframe(kw.sort_values("ratio", ascending=False).style.format({"refused % with": "{:.1f}", "refused % without": "{:.1f}", "ratio": "{:.2f}"})
                 .background_gradient(subset=["ratio"], cmap="Oranges", vmin=0.3, vmax=2.2), use_container_width=True)

theme.section("Where applications are", "red = refused, blue = granted")
sample = view.dropna(subset=["Latitude", "Longitude"]).sample(min(6000, len(view)), random_state=1)
colour = np.where(sample.Refused == 1, theme.WARM, theme.BLUE)
st.map(sample.assign(color=colour).rename(columns={"Latitude": "latitude", "Longitude": "longitude"}), latitude="latitude", longitude="longitude", color="color", size=120)
st.caption("Random sample of up to 6,000 applications.")
