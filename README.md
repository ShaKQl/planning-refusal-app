# Predicting refusal of planning applications in Ireland

Coursework 1, 6COSC017C Machine Learning and Data Analytics. Student ID 00021976.

**Question.** Using only what is known when an application is submitted, can we predict whether an Irish planning
application will be refused?

## Data

"National Planning Applications", Department of Housing, Local Government and Heritage,
<https://data.gov.ie/dataset/national-planning-applications>, licence CC BY 4.0. Applications received 2023–2025,
downloaded 1 December 2026. `data/raw/applications.csv.gz` (113,920 rows) and `data/raw/sites.csv.gz`
(113,822 rows, site polygon areas). Applicant names and addresses are not downloaded.

## Run the app

```bash
uv sync --frozen                         # environment exactly as in uv.lock (or: pip install -r requirements.txt)
uv run streamlit run app/Home.py         # http://localhost:8501
```

Pages: **Home** (dashboard with filters, KPIs, charts, map), **Data exploration**, **Preprocessing**, **Model training**
(tuning results and a live trainer), **Evaluation** (metrics, curves, threshold and cost explorer, importance, per-authority
table) and **Predict** (one application or a CSV). With Docker: `docker build -t planning-refusals .` then
`docker run -p 8501:8501 planning-refusals` (not yet test-built; the Docker daemon was not running when written).

**Public link:** _add the deployed URL here after deploying (see Deployment)._

## Deployment (Streamlit Community Cloud)

1. Push this folder to a public GitHub repository (the account name is visible to Streamlit; use a repository that does not
   identify you, or share only <https://anonymous.4open.science/> links in the report).
2. <https://share.streamlit.io> → *Create app* → repository, branch `main`, main file path `app/Home.py`.
3. Advanced settings → Python 3.13. Dependencies come from `app/requirements.txt`. First start takes a few minutes.
4. Open the link, test every page, then paste the URL above and in the report.

## Setup (notebook)

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/MLDA_CW1.ipynb
```

`python src/download_data.py` re-downloads the data. The register changes weekly, so results are reproduced from the
files committed in `data/raw/`.

## Layout

| Path | Content |
|---|---|
| `src/download_data.py` | download of the two layers |
| `src/prep.py` | cleaning, labels, unit correction, features, split, preprocessing pipeline |
| `src/modeling.py`, `src/train.py` | models, tuning grids, metrics, ablation; `train.py` tunes and caches (about 35 minutes) |
| `notebooks/MLDA_CW1.ipynb` | analysis: loading, exploration, preparation, modelling, evaluation, interpretation |
| `models/final_model.joblib` | selected pipeline (Random Forest) with its decision threshold |
| `app/` | Streamlit app (`Home.py` dashboard, `pages/`, `common.py`), `app/requirements.txt` for deployment |
| `src/export_artifacts.py` | writes the small result files in `models/` that the app reads |
| `pyproject.toml`, `uv.lock`, `Dockerfile` | reproducibility: pinned dependencies (native lock file) and container |

## Result (test period July-December 2025, 1,627 refused of 15,274)

Final model by the rule set beforehand (best validation PR AUC): Random Forest, PR AUC 0.252, ROC AUC 0.748, recall 0.548, specificity 0.789, precision 0.236 (baseline PR AUC 0.107). XGBoost scored slightly higher on test (PR AUC 0.264). The description text carries most of the signal.

## Status

- [x] Data load and join, exploratory analysis, preparation, split
- [x] Model training and tuning (5 models, time-series CV), evaluation on a held-out test period, interpretation
- [x] Streamlit application with dashboard (all pages tested locally)
- [x] Lock file (`uv.lock`, verified by building a clean environment and loading the model) and Dockerfile (not test-built)
- [ ] Public deployment, report

Code licence: MIT (`LICENSE`). Data licence: CC BY 4.0.
