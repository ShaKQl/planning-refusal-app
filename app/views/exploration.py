import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

import theme
from common import BLUE, P, splits, tables

theme.hero("Data exploration", "The data before and after cleaning: missing values, distributions and correlations.",
           ["raw data quality", "summary statistics", "distributions", "correlations"], eyebrow="Part B · exploratory analysis")
raw, _, _ = tables()
train, _, _ = splits()

tab1, tab2, tab3, tab4 = st.tabs(["Raw data quality", "Summary statistics", "Distributions", "Correlations"])

with tab1:
    theme.kpis([
        {"label": "Rows after joining sites", "value": len(raw) / 1000, "decimals": 1, "unit": "k"},
        {"label": "Decision spellings", "value": raw.Decision.nunique(), "warm": True, "note": f"{P.tidy(raw.Decision).nunique()} after tidying case and spaces"},
        {"label": "Application-type spellings", "value": raw.ApplicationType.nunique(), "warm": True, "note": f"{P.tidy(raw.ApplicationType).nunique()} after tidying"},
        {"label": "Records without a decision", "value": raw.Decision.isna().mean() * 100, "decimals": 1, "unit": "%"},
    ])
    quality = pd.DataFrame({"type": raw.dtypes.astype(str), "distinct values": raw.nunique(), "missing %": (raw.isna().mean() * 100).round(1)})
    c1, c2 = st.columns([3, 2])
    c1.dataframe(quality, use_container_width=True, height=420)
    with c2:
        theme.bars("Missing values by column (%)", quality["missing %"].astype(float)[lambda s: s > 0], warm_above=50, limit=12)
    st.dataframe(raw.Decision.value_counts(dropna=False).head(15).rename("applications"), use_container_width=True)

with tab2:
    cols = ["SiteHa", "FloorArea", "NumResidentialUnits", "UnitsPerHa", "FloorToSite", "DescWords", "Latitude", "Longitude"]
    stats = pd.DataFrame({"count": train[cols].count(), "missing %": train[cols].isna().mean() * 100, "mean": train[cols].mean(), "median": train[cols].median(),
                          "variance": train[cols].var(), "std": train[cols].std(), "min": train[cols].min(), "max": train[cols].max(), "skewness": train[cols].skew()})
    st.dataframe(stats.style.format("{:,.3f}").background_gradient(subset=["skewness"], cmap="Oranges"), use_container_width=True)
    theme.callout("Size variables are strongly right-skewed, so medians are used for imputation and <b>log1p</b> is applied before scaling.", "note")
    theme.kpis([{"label": "Refused in training period", "value": train.Refused.mean() * 100, "decimals": 1, "unit": "%", "warm": True,
                 "note": "imbalanced: accuracy would be misleading"}])

with tab3:
    col = st.selectbox("Variable", P.SKEWED, index=0)
    log = st.toggle("log1p scale", value=True)
    values = np.log1p(train[col].dropna()) if log else train[col].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    sns.histplot(values, bins=50, ax=axes[0], color=BLUE); axes[0].set_title(f"Histogram of {col}")
    sns.boxplot(x=train.Refused.map({0: "granted", 1: "refused"}), y=np.log1p(train[col]) if log else train[col], ax=axes[1], showfliers=False,
                palette=[theme.TEAL, theme.WARM], hue=train.Refused.map({0: "granted", 1: "refused"}), legend=False)
    axes[1].set_title(f"{col} by outcome"); axes[1].set_xlabel("")
    st.pyplot(fig)
    st.dataframe(train.groupby(train.Refused.map({0: "granted", 1: "refused"}))[col].describe().round(3), use_container_width=True)

with tab4:
    method = st.radio("Method", ["pearson", "spearman"], horizontal=True)
    cols = P.SKEWED + P.PLAIN + ["HasFloorArea", "HasUnits", "Refused"]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    sns.heatmap(train[cols].corr(method=method), cmap="PuOr_r", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, vmin=-1, vmax=1, ax=ax, linewidths=.5, linecolor="#ffffff")
    ax.grid(False)
    st.pyplot(fig)
    theme.callout("Against the 0/1 outcome, Pearson equals the point-biserial correlation. No numeric feature has |r| above about 0.05; "
                  "floor area, units and density are strongly rank-correlated with each other.", "note")
