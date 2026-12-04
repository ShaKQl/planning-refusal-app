import streamlit as st

import theme

theme.setup()
from common import evaluation

navigation = st.navigation([
    st.Page("views/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page("views/exploration.py", title="Data exploration", icon=":material/query_stats:"),
    st.Page("views/preprocessing.py", title="Preprocessing", icon=":material/tune:"),
    st.Page("views/training.py", title="Model training", icon=":material/model_training:"),
    st.Page("views/evaluation.py", title="Evaluation", icon=":material/fact_check:"),
    st.Page("views/predict.py", title="Predict", icon=":material/bolt:"),
])
ev = evaluation()
theme.sidebar_footer(ev["final_model"], ev["test"][ev["final_model"]]["PR AUC"])
navigation.run()
