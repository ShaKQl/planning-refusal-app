import numpy as np
import pandas as pd
import streamlit as st

from common import BLUE, evaluation, page, tables

page("Planning application dashboard",
     "Irish national planning register, applications received 2023–2025 (CC BY 4.0, Department of Housing, Local Government and Heritage)")
_, data, _ = tables()
ev = evaluation()
final = ev["final_model"]
test = ev["test"][final]

with st.sidebar:
    st.header("Filters")
    authorities = st.multiselect("Planning authority", sorted(data.PlanningAuthority.unique()))
    types = st.multiselect("Application type", sorted(data.Type.unique()))
    years = st.slider("Year received", 2023, 2025, (2023, 2025))
view = data[data.ReceivedDate.dt.year.between(*years)]
if authorities:
    view = view[view.PlanningAuthority.isin(authorities)]
if types:
    view = view[view.Type.isin(types)]
if view.empty:
    st.warning("No applications match the filters.")
    st.stop()

base = data.Refused.mean()
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Applications with a decision", f"{len(view):,}")
c2.metric("Refused", f"{view.Refused.mean():.1%}", f"{(view.Refused.mean() - base) * 100:+.1f} pts vs all", delta_color="off")
c3.metric("Median site (ha)", f"{view.SiteHa.median():.2f}")
c4.metric("Final model", final)
c5.metric("Test PR AUC / ROC AUC", f"{test['PR AUC']:.3f} / {test['ROC AUC']:.3f}")
st.caption("Refusal means the final decision was a refusal; invalid, withdrawn, exempt, split and undecided cases are excluded "
           "(see Preprocessing). The model figures are for July–December 2025 and do not depend on the filters.")

left, right = st.columns(2)
with left:
    st.subheader("Applications and refusal rate by month received")
    monthly = view.groupby(view.ReceivedDate.dt.to_period("M").dt.to_timestamp()).Refused.agg(["size", "mean"])
    st.bar_chart(monthly["size"].rename("applications"), color=BLUE, height=260)
    st.line_chart((monthly["mean"] * 100).rename("refused %"), height=200)
with right:
    st.subheader("Refusal rate by application type")
    t = view.groupby("Type").Refused.agg(["size", "mean"]).query("size >= 30")
    st.bar_chart((t["mean"] * 100).rename("refused %").sort_values(), horizontal=True, color=BLUE, height=260)
    st.caption("Types with fewer than 30 applications in the selection are hidden.")
    st.subheader("Refusal rate by planning authority")
    a = view.groupby("PlanningAuthority").Refused.agg(["size", "mean"]).query("size >= 30")
    st.bar_chart((a["mean"] * 100).rename("refused %").sort_values(), horizontal=True, color=BLUE, height=520)

st.subheader("Words in the description and refusal")
rows = []
for name in [c for c in view.columns if c.startswith("kw_")]:
    with_flag, without = view.loc[view[name] == 1, "Refused"], view.loc[view[name] == 0, "Refused"]
    if len(with_flag) >= 30 and len(without) >= 30:
        rows.append({"theme": name[3:].replace("_", " "), "applications": len(with_flag),
                     "refused % with": with_flag.mean() * 100, "refused % without": without.mean() * 100})
kw = pd.DataFrame(rows).set_index("theme")
if not kw.empty:
    kw["ratio"] = kw["refused % with"] / kw["refused % without"]
    st.dataframe(kw.sort_values("ratio", ascending=False).style.format({"refused % with": "{:.1f}", "refused % without": "{:.1f}",
                                                                          "ratio": "{:.2f}"}), use_container_width=True)

st.subheader("Where applications are")
sample = view.dropna(subset=["Latitude", "Longitude"]).sample(min(6000, len(view)), random_state=1)
colour = np.where(sample.Refused == 1, "#d9534f", "#2f6db5")
st.map(sample.assign(color=colour).rename(columns={"Latitude": "latitude", "Longitude": "longitude"}),
       latitude="latitude", longitude="longitude", color="color", size=120)
st.caption("Red = refused, blue = granted (random sample of up to 6,000 applications).")
