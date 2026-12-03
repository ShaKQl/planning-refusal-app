import numpy as np
import pandas as pd
import streamlit as st

from common import P, evaluation, final_model, page, splits

page("Predict", "Score one application from what is known at submission. A screening aid, not a decision.")
bundle, ev = final_model(), evaluation()
model, threshold = bundle["model"], bundle["threshold"]
train, _, _ = splits()
centre = train.groupby("PlanningAuthority")[["Latitude", "Longitude"]].median()
rates = train.groupby("PlanningAuthority").Refused.mean()
type_rates = train.groupby("Type").Refused.mean()


def score(frame: pd.DataFrame) -> pd.DataFrame:
    frame = P.add_features(frame.assign(Description=frame["Description"].fillna("").str.lower()))
    return frame.assign(probability=model.predict_proba(frame[P.FEATURES])[:, 1])


tab1, tab2 = st.tabs(["One application", "CSV of applications"])
with tab1:
    with st.form("application"):
        c1, c2, c3 = st.columns(3)
        authority = c1.selectbox("Planning authority", sorted(centre.index), index=sorted(centre.index).index("Fingal County Council"))
        kind = c2.selectbox("Application type", sorted(train.Type.unique()), index=sorted(train.Type.unique()).index("permission"))
        received = c3.date_input("Date received", pd.Timestamp("2026-01-15"))
        description = st.text_area("Development description", "Construction of a detached two storey dwelling, garage, new vehicular entrance, wastewater treatment system and all associated site works.")
        d1, d2, d3, d4 = st.columns(4)
        site = d1.number_input("Site area (ha, 0 = unknown)", 0.0, 1000.0, 0.4, 0.05)
        floor = d2.number_input("Floor area (m², 0 = not stated)", 0.0, 500000.0, 220.0, 10.0)
        units = d3.number_input("Residential units (0 = none stated)", 0, 1500, 1)
        one_off = d4.selectbox("One-off house", ["not recorded", "yes", "no"])
        go = st.form_submit_button("Estimate refusal risk", type="primary")
    if go:
        lat, lon = centre.loc[authority]
        row = pd.DataFrame([{"PlanningAuthority": authority, "Type": kind, "ReceivedDate": pd.Timestamp(received), "Description": description,
                             "SiteHa": site or np.nan, "FloorArea": floor, "NumResidentialUnits": units, "OneOffHouse": one_off,
                             "Latitude": lat, "Longitude": lon}])
        p = float(score(row).probability.iloc[0])
        a, b, c = st.columns(3)
        a.metric("Estimated refusal probability", f"{p:.1%}", "above threshold" if p >= threshold else "below threshold", delta_color="inverse" if p >= threshold else "normal")
        b.metric("Average for this authority", f"{rates[authority]:.1%}")
        c.metric("Average for this type", f"{type_rates[kind]:.1%}")
        st.write(f"The model flags an application at {threshold:.1%} or more (chosen to balance precision and recall on validation data). "
                 f"At that threshold about {ev['test'][ev['final_model']]['Precision']:.0%} of flagged test applications were refused, against "
                 f"{train.Refused.mean():.0%} overall.")
        flags = [k[3:].replace("_", " ") for k in P.KEYWORDS if int(P.add_features(row.assign(Description=description.lower()))[k].iloc[0])]
        st.write("Themes found in the description:", ", ".join(flags) if flags else "none")
        st.info("Coordinates are the authority's median location. The probability is a statistical estimate from past applications; "
                "it says nothing about the merits of this proposal.")

with tab2:
    st.write("Upload a CSV with columns: " + ", ".join(["PlanningAuthority", "Type", "ReceivedDate", "Description", "SiteHa", "FloorArea",
                                                       "NumResidentialUnits", "OneOffHouse", "Latitude", "Longitude"]) + ". Or score a sample of real test-period applications.")
    up = st.file_uploader("CSV file", type="csv")
    if st.button("Score 200 applications from the test period"):
        st.session_state["batch"] = splits()[2].sample(200, random_state=1)[["PlanningAuthority", "Type", "ReceivedDate", "Description", "SiteHa", "FloorArea",
                                                                             "NumResidentialUnits", "OneOffHouse", "Latitude", "Longitude", "Refused"]]
    if up is not None:
        st.session_state["batch"] = pd.read_csv(up, parse_dates=["ReceivedDate"])
    if "batch" in st.session_state:
        batch = st.session_state["batch"]
        needed = ["PlanningAuthority", "Type", "ReceivedDate", "Description", "SiteHa", "FloorArea", "NumResidentialUnits", "OneOffHouse", "Latitude", "Longitude"]
        missing = [c for c in needed if c not in batch.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            out = score(batch)
            out["flagged"] = out.probability >= threshold
            shown = [c for c in ["PlanningAuthority", "Type", "probability", "flagged", "Refused"] if c in out.columns]
            st.write(f"{int(out.flagged.sum())} of {len(out)} applications flagged.")
            st.dataframe(out[shown].sort_values("probability", ascending=False).round(3), use_container_width=True)
            st.download_button("Download scores", out[shown].to_csv(index=False).encode(), "scores.csv", "text/csv")
