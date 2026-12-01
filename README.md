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
| `notebooks/MLDA_CW1.ipynb` | analysis: loading, exploration, preparation (modelling and evaluation to follow) |

## Status

- [x] Data load and join, exploratory analysis, preparation, split
- [ ] Model training and tuning, evaluation
- [ ] Streamlit application with dashboard, deployment
- [ ] Lock file / Dockerfile, report

Code licence: MIT (`LICENSE`). Data licence: CC BY 4.0.
