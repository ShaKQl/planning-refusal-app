import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prep as P

MODELS = ROOT / "models"
BLUE, GREY, RED = "#2f6db5", "#9aa5b1", "#d9534f"


def page(title: str, caption: str = ""):
    st.set_page_config(page_title=f"Planning refusals · {title}", page_icon=None, layout="wide")
    st.title(title)
    if caption:
        st.caption(caption)


@st.cache_data(show_spinner="Loading and cleaning the planning register…")
def tables():
    raw = P.join_sites(*P.load_raw())
    clean, log = P.clean(raw)
    return raw, P.add_features(clean), log


@st.cache_data
def splits():
    _, full, _ = tables()
    train, valid, test = P.time_split(full)
    return train, valid, test


@st.cache_resource
def final_model():
    return joblib.load(MODELS / "final_model.joblib")


@st.cache_resource(show_spinner="Fitting the preprocessing pipeline…")
def fitted_preprocessor():
    train, _, _ = splits()
    return P.make_preprocessor().fit(train[P.FEATURES])


@st.cache_data
def evaluation():
    return json.loads((MODELS / "evaluation.json").read_text(encoding="utf-8"))


@st.cache_data
def tuning():
    return pd.DataFrame(json.loads((MODELS / "tuning_summary.json").read_text(encoding="utf-8")))


@st.cache_data
def scores(part: str):
    return pd.read_csv(MODELS / f"{part}_scores.csv")


@st.cache_data
def importance():
    return pd.Series(json.loads((MODELS / "importance.json").read_text(encoding="utf-8")))


@st.cache_data
def by_authority():
    return pd.read_csv(MODELS / "by_authority.csv")
