# Predicting refusal of planning applications in Ireland

Coursework 1, 6COSC017C Machine Learning and Data Analytics. Student ID 00021976.

**Question.** Using only what is known when an application is submitted, can we predict whether an Irish planning
application will be refused?

## Data

"National Planning Applications", Department of Housing, Local Government and Heritage,
<https://data.gov.ie/dataset/national-planning-applications>, licence CC BY 4.0. Applications received 2023–2025,
downloaded 1 December 2026. `data/raw/applications.csv.gz` (113,920 rows) and `data/raw/sites.csv.gz`
(113,822 rows, site polygon areas). Applicant names and addresses are not downloaded.

## Setup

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

## Result (test period July-December 2025, 1,627 refused of 15,274)

Final model by the rule set beforehand (best validation PR AUC): Random Forest, PR AUC 0.252, ROC AUC 0.748, recall 0.548, specificity 0.789, precision 0.236 (baseline PR AUC 0.107). XGBoost scored slightly higher on test (PR AUC 0.264). The description text carries most of the signal.

## Status

- [x] Data load and join, exploratory analysis, preparation, split
- [x] Model training and tuning (5 models, time-series CV), evaluation on a held-out test period, interpretation
- [ ] Streamlit application with dashboard, deployment
- [ ] Lock file / Dockerfile, report

Code licence: MIT (`LICENSE`). Data licence: CC BY 4.0.
