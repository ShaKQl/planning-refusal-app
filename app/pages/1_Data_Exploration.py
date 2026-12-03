import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from common import BLUE, P, page, splits, tables

page("Data exploration", "Training period (applications received 2023–2024) unless stated; the register after cleaning.")
raw, _, _ = tables()
train, _, _ = splits()

tab1, tab2, tab3, tab4 = st.tabs(["Raw data quality", "Summary statistics", "Distributions", "Correlations"])

with tab1:
    st.write(f"Raw table after joining the site polygons: **{len(raw):,} rows × {raw.shape[1]} columns.**")
    quality = pd.DataFrame({"type": raw.dtypes.astype(str), "distinct values": raw.nunique(),
                            "missing %": (raw.isna().mean() * 100).round(1)})
    st.dataframe(quality, use_container_width=True)
    st.bar_chart(quality["missing %"].sort_values(), horizontal=True, color=BLUE)
    c1, c2 = st.columns(2)
    c1.metric("Distinct decision spellings", f"{raw.Decision.nunique()}", f"{P.tidy(raw.Decision).nunique()} after tidying case and spaces", delta_color="off")
    c2.metric("Distinct application-type spellings", f"{raw.ApplicationType.nunique()}", f"{P.tidy(raw.ApplicationType).nunique()} after tidying", delta_color="off")
    st.dataframe(raw.Decision.value_counts(dropna=False).head(15).rename("applications"), use_container_width=True)

with tab2:
    cols = ["SiteHa", "FloorArea", "NumResidentialUnits", "UnitsPerHa", "FloorToSite", "DescWords", "Latitude", "Longitude"]
    stats = pd.DataFrame({"count": train[cols].count(), "missing %": train[cols].isna().mean() * 100, "mean": train[cols].mean(),
                          "median": train[cols].median(), "variance": train[cols].var(), "std": train[cols].std(),
                          "min": train[cols].min(), "max": train[cols].max(), "skewness": train[cols].skew()})
    st.dataframe(stats.style.format("{:,.3f}"), use_container_width=True)
    st.caption("Size variables are extremely right-skewed (mean far above median, skewness far above 1), so medians are used "
               "for imputation and log1p before scaling.")
    st.metric("Refused in training period", f"{train.Refused.mean():.1%}", "imbalanced: accuracy would be misleading", delta_color="off")

with tab3:
    col = st.selectbox("Variable", P.SKEWED, index=0)
    log = st.checkbox("log1p scale", value=True)
    values = np.log1p(train[col].dropna()) if log else train[col].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    sns.histplot(values, bins=50, ax=axes[0], color=BLUE); axes[0].set_title(f"Histogram of {col}")
    sns.boxplot(x=train.Refused.map({0: "granted", 1: "refused"}), y=np.log1p(train[col]) if log else train[col], ax=axes[1], showfliers=False)
    axes[1].set_title(f"{col} by outcome"); axes[1].set_xlabel("")
    st.pyplot(fig)
    st.dataframe(train.groupby(train.Refused.map({0: "granted", 1: "refused"}))[col].describe().round(3), use_container_width=True)

with tab4:
    method = st.radio("Method", ["pearson", "spearman"], horizontal=True)
    cols = P.SKEWED + P.PLAIN + ["HasFloorArea", "HasUnits", "Refused"]
    corr = train[cols].corr(method=method)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, cmap="RdBu_r", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig)
    st.caption("Against the 0/1 outcome, Pearson equals the point-biserial correlation. No numeric feature has |r| above about 0.05; "
               "floor area, units and density are strongly rank-correlated with each other.")
