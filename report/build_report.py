import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "figs"
ev = json.loads((ROOT / "models" / "evaluation.json").read_text())
tune = json.loads((ROOT / "models" / "tuning_summary.json").read_text())

ID = "00021976"
APP_URL = "[PUBLIC APP URL - add after deployment]"
REPO_URL = "[ANONYMISED REPOSITORY URL - add after upload]"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.5)
sec.top_margin = sec.bottom_margin = Cm(2.3)

normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
normal.font.size = Pt(12)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.0
for name, size in (("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 12)):
    st = doc.styles[name]
    st.font.name = "Times New Roman"
    rf = st.element.rPr.rFonts
    for att in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(att)) is not None:
            del rf.attrib[qn(att)]
    for att in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(att), "Times New Roman")
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = RGBColor(0, 0, 0)
    st.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.keep_with_next = True


def field(paragraph, instruction):
    for kind, text in (("begin", None), (None, instruction), ("separate", None), (None, "1"), ("end", None)):
        run = paragraph.add_run()
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        elif text == instruction:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = instruction
        else:
            el = OxmlElement("w:t")
            el.text = text
        run._r.append(el)


def footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(f"Student ID {ID}  |  6COSC017C Machine Learning and Data Analytics  |  Page ")
    field(p, "PAGE")
    for r in p.runs:
        r.font.size = Pt(10)


footer(sec)


def para(text="", bold=False, italic=False, align=None, size=None, after=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def rich(parts):
    p = doc.add_paragraph()
    for text, bold in parts:
        p.add_run(text).bold = bold
    return p


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)
        p.paragraph_format.space_after = Pt(2)


def shade(cell, colour):
    pr = cell._tc.get_or_add_tcPr()
    el = OxmlElement("w:shd")
    el.set(qn("w:val"), "clear")
    el.set(qn("w:color"), "auto")
    el.set(qn("w:fill"), colour)
    pr.append(el)


def table(header, rows, widths=None, size=9.5, caption=None):
    if caption:
        c = para(caption, bold=True, size=11, after=3)
        c.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(h)
        run.bold, run.font.size = True, Pt(size)
        shade(cell, "E6E6E6")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(size)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(1)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


figno = [0]


def figure(name, caption, width=15.5):
    figno[0] += 1
    doc.add_picture(str(FIG / name), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    c = para(f"Figure {figno[0]}. {caption}", italic=True, size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER)
    c.paragraph_format.space_after = Pt(8)


def h(text, level=1):
    return doc.add_heading(text, level=level)


def pagebreak():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


t = ev["test"]
v = ev["validation"]
final = ev["final_model"]
f = t[final]

for _ in range(5):
    para("")
para("Machine Learning and Data Analytics", bold=True, size=22, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
para("Module 6COSC017C, Coursework 1 (individual)", size=14, align=WD_ALIGN_PARAGRAPH.CENTER, after=30)
para("Predicting the refusal of planning applications in Ireland", bold=True, size=20, align=WD_ALIGN_PARAGRAPH.CENTER, after=6)
para("From the information known when an application is submitted", italic=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER, after=40)
para(f"Student ID: {ID}", bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
para("Marker: Ruslan Isaev", size=14, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
para("Submission: 4 December 2026", size=14, align=WD_ALIGN_PARAGRAPH.CENTER, after=40)
para(f"Deployed app: {APP_URL}", size=11, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
para(f"Code repository: {REPO_URL}", size=11, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
pagebreak()

para("Contents", bold=True, size=16, after=8)
contents = [
    ("Summary", 1, 3),
    ("A. Introduction", 1, 3),
    ("A.1 Business case", 2, 3),
    ("A.2 Dataset", 2, 3),
    ("A.3 Research question and type of problem", 2, 3),
    ("A.4 Plan of the report", 2, 3),
    ("B. Exploratory data analysis", 1, 4),
    ("B.1 Overview of findings", 2, 4),
    ("B.2 Data types, summary statistics and quality", 2, 4),
    ("B.3 Target balance", 2, 5),
    ("B.4 Correlations", 2, 5),
    ("B.5 Distributions and where refusals occur", 2, 6),
    ("C. Data preparation", 1, 7),
    ("C.1 Overview", 2, 7),
    ("C.2 Steps and justification", 2, 7),
    ("C.3 Feature engineering", 2, 8),
    ("C.4 Train, validation and test split", 2, 8),
    ("D. Modelling", 1, 8),
    ("D.1 Overview", 2, 8),
    ("D.2 Algorithm selection", 2, 8),
    ("D.3 Metrics", 2, 9),
    ("D.4 Model selection per algorithm", 2, 9),
    ("D.5 Comparison and final model", 2, 10),
    ("E. Findings and interpretation", 1, 11),
    ("E.1 Key results", 2, 11),
    ("E.2 What drives the predictions", 2, 11),
    ("E.3 Limitations, ethics and future work", 2, 12),
    ("E.4 Deployment and reproducibility", 2, 12),
    ("References", 1, 12),
]
for title, level, page in contents:
    entry = doc.add_paragraph()
    fmt = entry.paragraph_format
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(4 if level == 1 else 1)
    fmt.left_indent = Cm(0 if level == 1 else 0.7)
    fmt.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    run = entry.add_run(f"{title}\t{page}")
    run.font.name = "Times New Roman"
    run.font.size = Pt(12 if level == 1 else 11)
    run.bold = level == 1
pagebreak()

h("Summary")
para(f"Planning authorities in Ireland refuse about one application in nine. I asked whether a refusal can be anticipated from "
     f"what is known when an application is submitted, so that applicants and authorities could direct pre-application advice to "
     f"risky submissions. I built a leak-free pipeline on the national planning register (2023-2025), compared five algorithms "
     f"with a baseline using time-ordered validation, and deployed the result in a six-page Streamlit app.")
para(f"The final model, a Random Forest chosen on validation data, ranks refusals clearly better than chance but only modestly: on the "
     f"untouched test period (July-December 2025) it reaches a precision-recall AUC (PR AUC) of {f['PR AUC']:.3f} against a baseline "
     f"of {t['Baseline (prior)']['PR AUC']:.3f}, and a ROC AUC of {f['ROC AUC']:.3f}. At its decision threshold it finds "
     f"{f['TPR (recall)']:.1%} of refusals and leaves {f['TNR']:.1%} of granted applications alone, but only {f['Precision']:.1%} of the "
     f"applications it flags are refused. The text of the development description carries most of the signal. The model is a screening "
     f"aid and must not decide applications.")

h("A. Introduction")
h("A.1 Business case", 2)
para("A refusal costs an applicant months of delay and design fees, and costs the planning authority officer time spent on proposals that "
     "were unlikely to succeed. Pre-application advice reduces both, but advice capacity is limited. A calibrated early warning "
     "would let an authority point that capacity at the applications that need it, and let an applicant see that a proposal resembles "
     "ones that were refused. The score has to support people; it cannot replace the planner's assessment of policy and site.")
h("A.2 Dataset", 2)
para("The data are the National Planning Applications, published by the Department of Housing, Local Government and Heritage on "
     "data.gov.ie under the Creative Commons Attribution 4.0 licence (Department of Housing, Local Government and Heritage, n.d.). "
     "The dataset is not hosted on Kaggle and no solution to this problem is published with it. I downloaded two services on 1 December 2026 "
     "with a script in the repository: the application records (113,920 applications received in 2023-2025 by 31 planning "
     "authorities, 19 fields) and the application site polygons (113,822 rows). Applicant names and addresses were never downloaded. "
     "The dataset suits supervised learning because every decided application has a recorded outcome, it is large enough for several "
     "algorithms, and it mixes numeric, categorical, geographic, date and free-text fields.")
h("A.3 Research question and type of problem", 2)
para("Research question: using only information available at submission, can we predict whether a planning application will be refused? "
     "This is supervised binary classification. The target (Refused = 1) is imbalanced: about 11% of decided applications are refused. "
     "I also considered unsupervised analysis (clustering) but it does not answer the question, so it is not used.")
h("A.4 Plan of the report", 2)
para("Section B explores the data, C describes the preparation, D the modelling and E the findings. "
     "The notebook (MLDA_CW1.ipynb) holds the full code and outputs; the app (Part F of the brief) is described briefly in section E.4.")

h("B. Exploratory data analysis")
h("B.1 Overview of findings", 2)
para("The raw data contain real errors that had to be found before any modelling: outcomes typed as 129 different strings, site areas "
     "recorded in square metres by four authorities and in hectares by the rest, and impossible values (a site of 11 billion, a floor area "
     "of 2.5 million m2, decision dates up to 2075). After cleaning, 86,084 decided applications remain. Single numeric variables are weakly "
     "related to refusal; the strongest signals are the planning authority, the application type and the words in the description. "
     "Refusal rates range from 3% to 21% between authorities and from 4% to 40% between application types.")
h("B.2 Data types, summary statistics and quality", 2)
para("The table joins two sources on planning authority and application number. The key is not unique (74 repeated in the applications, "
     "109 in the sites), so the sites were reduced to one row per key and the join was declared many-to-one with a row-count check; "
     "113,920 rows went in and 113,920 came out, with a polygon found for 99.86%. The polygon area is published in Web Mercator square "
     "metres, which exaggerates areas away from the equator, so I multiplied it by cos2(latitude) to obtain true hectares.")
para("The size variables are extremely right-skewed: for example the raw site area has median 0.4 ha but a mean of 141,239 ha and a "
     "maximum near 1.1 x 10^10. I report the median and skewness rather than the mean alone, because the mean is dominated by errors and "
     "a few very large schemes. Variance and standard deviation are reported for the same reason (the standard deviation of the raw site "
     "area is 3.6 x 10^7), which shows that the raw column cannot be used as it is. After the cleaning of section C the same variables are "
     "kept on a log scale for plots and models.")
figure("c11.png", "Recorded site area divided by the independently measured polygon area, by authority. Four authorities sit near 10,000: "
       "they record square metres, not hectares.", 11)
para("Why this matters: a model trained on the raw column would read a Dublin house plot as thousands of times larger than a rural farm. "
     "The second source made the error visible and repairable, and after conversion the median ratio is between 0.98 and 1.01 in every authority.")
h("B.3 Target balance", 2)
para("About 89% of training applications are granted. A rule that always predicts 'granted' would be 89% accurate and useless, so accuracy "
     "cannot be the selection metric. This decision shapes sections D.3 and D.4.")
figure("c26.png", "Target balance in the training period (2023-2024).", 7)
h("B.4 Correlations", 2)
para("I chose the correlation measure by variable type. Pearson's r measures linear association and, against the 0/1 target, equals the "
     "point-biserial correlation. Spearman's rho measures monotonic association and is less affected by skew, so it is the better choice "
     "between the skewed size variables. For categorical variables, where an ordering does not exist, I used Cramer's V (0 = no association, "
     "1 = perfect), which is based on the chi-squared statistic (Cramer, 1946).")
figure("c35.png", "Pearson (left) and Spearman (right) correlation between numeric features and the target, training period.", 15.5)
para("No numeric feature has more than a very weak linear relation with refusal (largest absolute Pearson r about 0.05, for longitude). "
     "Floor area, number of units, density and floor-to-site ratio are strongly rank-correlated with each other (Spearman about 0.9 or more) "
     "because about 40% of rows have zero in both floor area and units. This redundancy matters for Naive Bayes, which assumes independence, "
     "and makes individual linear coefficients unstable. The strongest categorical associations are planning authority (V about 0.14), "
     "application type (about 0.13) and the word 'extension' (about 0.12): weak to moderate, so refusal depends on several factors at once.")
h("B.5 Distributions and where refusals occur", 2)
para("Histograms were chosen to see the shape of each size variable after a log transform; box plots compare the granted and refused groups "
     "for the same variables; bar charts show refusal rate by category against the overall rate (the dotted line), because rates, not counts, "
     "answer 'where is refusal likelier'. All exploration uses the training period only, so that nothing seen here is influenced by the "
     "validation or test outcomes.")
figure("c32.png", "Box plots of the log-transformed size variables by outcome. The medians barely differ, so no single size measure separates "
       "the classes.", 14)
figure("c41.png", "Refusal rate by planning authority and by application type in the training period (dotted line: overall rate).", 15)
para("Insight: refusal rates range from about 3% (Leitrim) to 21% (Louth). Outline permission (about 34%) and extension of duration (about 40%) "
     "are refused far more often than ordinary permission (about 11%). Applications mentioning apartments are refused about twice as often as "
     "others and extensions less than half as often. These are associations, not causes: authority differences may reflect local policy or "
     "recording practice as well as real differences between proposals.")
figure("c45.png", "Monthly refusal rate over the three years: between about 9% and 14%, with no strong trend.", 14)
para("The monthly rate is stable, which supports splitting by time: the validation and test months are not from a different regime, although "
     "they sit slightly below the training rate.")

h("C. Data preparation")
h("C.1 Overview", 2)
para("Preparation had three aims: make the label valid, correct recording errors that the second data source exposed, and build features "
     "that use only what is known at submission. Cleaning rules work row by row (or convert units) and never use the target to change a "
     "feature, so applying them before the split cannot leak information. Everything that learns from data (imputation, scaling, encoding, "
     "text vocabulary) is fitted on the training period only, inside a scikit-learn pipeline (Pedregosa et al., 2011).")
h("C.2 Steps and justification", 2)
table(["Step", "Rows or values affected", "Method and justification"], [
    ["Map decision text to granted or refused", "129 strings; 21,619 undecided and 4,652 invalid, 493 withdrawn, 260 split, 36 other removed",
     "A final decision is the only valid label. A split decision is both, so it is dropped. Text was tidied for case and spaces first (129 to 102 strings)."],
    ["Duplicates", "70 repeated keys; 8 with contradictory outcomes removed",
     "One row per authority and application number. A repeat in both training and test data would inflate scores."],
    ["Not a planning application", "698 removed", "Exemption certificates and Part 8 procedures have different legal outcomes."],
    ["Mixed units", "16,507 site areas converted from m2 to hectares", "Four authorities record m2. Detected by comparing with the polygon area."],
    ["Impossible site areas", "629 set missing (zero or above 1,000 ha); 2,447 replaced by polygon area (more than tenfold different)",
     "A recorded value that contradicts the mapped site is more likely an entry error. Plausible disagreement below tenfold is kept."],
    ["Missing site areas", "14,569 filled from the polygon; 106 left for training-median imputation",
     "The polygon is independent of the target, so this adds no leakage."],
    ["Impossible floor areas", "8 above 500,000 m2 set missing", "Larger than any single development; extreme but plausible values were kept."],
    ["Impossible dates", "4 flagged", "Decision date before receipt or in the future; the decision date is not used as a feature anyway."],
    ["Outliers", "Extreme but plausible sizes kept", "Removing them would delete the large schemes the model should know; log1p reduces their influence."],
    ["Missing values", "Size variables; one-off house flag", "Median imputation with a missing indicator (the fact that a value is absent can carry information); one-off house becomes yes, no or not recorded."],
    ["Skew and scale", "Six size variables", "log1p, then standardise, so distance- and gradient-based models are not dominated by large magnitudes."],
    ["Encoding", "Authority, type, one-off house, month, weekday", "One-hot, because the values have no order; categories with fewer than 20 rows grouped."],
    ["Text", "Development description", "TF-IDF of words and word pairs, up to 2,000 terms: it says what is proposed, which the numeric fields do not."],
    ["Excluded columns", "Land use code and all post-submission fields", "Land use code is mostly blank and authority-specific. Decision, status, decision date, withdrawn date, appeal decision and FI request date are known only after submission (leakage)."],
], widths=[3.3, 5.2, 7.5], caption="Table 1. Preparation steps. After cleaning, 86,084 decided applications remain.")
h("C.3 Feature engineering", 2)
para("New features use only submission-time information: month and weekday received, description length, development density (units per "
     "hectare), floor area relative to the site, indicators for a stated floor area and stated units, and ten keyword flags that correspond "
     "to planning themes (retention, extension, new dwelling, wastewater, demolition, apartments, agriculture, signage, protected structure, "
     "change of use). The final matrix has 2,086 columns.")
h("C.4 Train, validation and test split", 2)
para("The split is by time, not random: training on applications received in 2023-2024 (56,507 rows), validation January-June 2025 (14,303 "
     "rows) and test July-December 2025 (15,274 rows, 1,627 refused). A random split would put near-identical resubmissions of the same "
     "proposal in both training and test sets and would not match real use, which is predicting future applications from past ones. "
     "The 2,086-column preprocessing is fitted on the training rows only.")

h("D. Modelling")
h("D.1 Overview", 2)
para("I compared five supervised algorithms with different assumptions against a baseline that always predicts the training refusal rate. "
     "Hyperparameters were tuned by grid search with four expanding-window folds inside the training years; the threshold and the final "
     "model were chosen on the validation months; the test months were scored once.")
h("D.2 Algorithm selection", 2)
table(["Algorithm", "Assumption", "Why it may fit", "Expected weakness"], [
    ["Baseline", "None; predicts the training rate", "Reference: its PR AUC equals the refusal rate", "No discrimination"],
    ["Logistic regression", "Log-odds are linear and additive in the features", "Handles thousands of sparse text features; readable coefficients", "Misses interactions"],
    ["Naive Bayes (Bernoulli)", "Features independent given the class; each present or absent", "Fast probabilistic text baseline", "Independence clearly violated (correlated sizes, word pairs)"],
    ["Decision tree", "Classes separable by nested thresholds", "Interpretable; captures interactions", "High variance; splits sparse text poorly"],
    ["Random forest", "Averaging decorrelated trees lowers variance (Breiman, 2001)", "Robust; handles interactions and mixed features", "Slow on wide sparse data; few text terms per split"],
    ["XGBoost", "Small trees added to correct previous errors (Chen and Guestrin, 2016)", "Often strongest on tabular data", "More hyperparameters; overfits without regularisation"],
], widths=[3.0, 4.6, 4.4, 4.0], caption="Table 2. Supervised classification algorithms and their assumptions.")
para("K-nearest neighbours was not used: distances in a 2,000-dimensional sparse space carry little information and every prediction would "
     "have to compare the new application with all 56,000 stored ones. All models are supervised; unsupervised methods do not use the "
     "outcome and so cannot answer the research question.")
h("D.3 Metrics", 2)
para("About 11% of cases are refusals, so accuracy is misleading: always predicting 'granted' scores 0.893 and the final model scores 0.763. "
     "PR AUC (average precision) is the tuning and selection metric: it judges how well refusals are ranked, concentrates on the rare class "
     "and needs no threshold; a random ranking scores the refusal rate (Davis and Goadrich, 2006; Saito and Rehmsmeyer, 2015). ROC AUC is "
     "reported as a second ranking measure. At a chosen threshold, recall (TPR) is the share of refusals found, TNR the share of granted "
     "applications left alone, precision the share of flags that are real refusals, and F1 and F2 combine recall and precision (F2 weights "
     "recall twice as much). The Brier score (Brier, 1950) measures the quality of the probabilities.")
h("D.4 Model selection per algorithm", 2)
para("Preprocessing sits inside the pipeline and is refitted in every fold, so no fold sees information from a later one. "
     "Class weights and scale_pos_weight were tested as hyperparameters rather than resampling the data. Cross-validation (CV) scores are "
     "mean PR AUC over four folds with the standard deviation between folds.")
grid = {"Logistic Regression": "C in {0.03, 0.1, 0.3, 1, 3}; class weight none or balanced (10 candidates)",
        "Naive Bayes (Bernoulli)": "smoothing alpha in {0.03, 0.1, 0.3, 1, 3, 10} (6 candidates)",
        "Decision Tree": "max depth {6, 10, 16, none}; min leaf {20, 100}; class weight none or balanced (16 candidates)",
        "Random Forest": "min leaf {2, 10}; max features {sqrt, 0.05}; class weight none or balanced subsample (8 candidates, 200 trees)",
        "XGBoost": "learning rate {0.03, 0.1}; depth {3, 6}; scale_pos_weight {1, 7.8} (8 candidates, 300 trees)"}
rows = []
for m in tune:
    rows.append([m["model"], grid[m["model"]], m["best parameters"].replace("'", ""), f"{m['CV PR AUC']:.3f} +/- {m['sd']:.3f}", f"{m['train PR AUC']:.3f}"])
table(["Model", "Grid searched (summary)", "Best values", "CV PR AUC", "Train PR AUC"], rows, widths=[2.8, 5.0, 4.6, 2.2, 1.6], size=9,
      caption="Table 3. Hyperparameter tuning (grid search, four expanding-window folds, scored by PR AUC). "
              "The exact grids are in src/modeling.py.")
bullets([
    ("The three best models are close. ", "XGBoost (0.307), Random Forest (0.293) and Logistic Regression (0.293) differ by less than the fold-to-fold standard deviation of 0.011-0.013. The decision tree (0.236) and Naive Bayes (0.224) are clearly behind."),
    ("Overfitting shows in the train-CV gap. ", "Random forest 0.73 against 0.29; with a minimum leaf of 2 it scores 0.99 on training data but 0.28 in CV, so a leaf of 10 was better. Too little flexibility also hurt: logistic regression with C = 0.03 scored 0.25."),
    ("Class weights did not help the ranking score. ", "Every best configuration uses no weighting. Weights shift the predicted probabilities, not their order, and PR AUC depends only on the order. Imbalance is handled by choosing the threshold on validation data instead."),
])
h("D.5 Comparison and final model", 2)
cols = ["Logistic Regression", "Naive Bayes (Bernoulli)", "Decision Tree", "Random Forest", "XGBoost"]
rows = []
for name in ["Baseline (prior)"] + cols:
    r = t[name]
    rows.append([name, f"{r['threshold']:.3f}", f"{r['TPR (recall)']:.3f}", f"{r['TNR']:.3f}", f"{r['Precision']:.3f}", f"{r['F1']:.3f}",
                 f"{r['ROC AUC']:.3f}", f"{r['PR AUC']:.3f}", f"{r['Brier']:.3f}"])
table(["Model", "Thresh.", "TPR", "TNR", "Prec.", "F1", "ROC AUC", "PR AUC", "Brier"], rows, widths=[3.9, 1.4, 1.4, 1.4, 1.4, 1.4, 1.7, 1.7, 1.4],
      size=9, caption="Table 4. Test period (July-December 2025, 15,274 applications, 1,627 refused). Thresholds were set on validation data (maximum F1).")
rows = []
for name in ["Baseline (prior)"] + cols:
    r = v[name]
    rows.append([name, f"{r['TPR (recall)']:.3f}", f"{r['TNR']:.3f}", f"{r['Precision']:.3f}", f"{r['ROC AUC']:.3f}", f"{r['PR AUC']:.3f}"])
table(["Model", "TPR", "TNR", "Prec.", "ROC AUC", "PR AUC"], rows, widths=[4.6, 2.2, 2.2, 2.2, 2.4, 2.4], size=9,
      caption="Table 5. Validation period (January-June 2025), used to choose the final model.")
figure("c59.png", "ROC and precision-recall curves on the test period. The three leading models are close; the tree and Naive Bayes lag.", 15.5)
figure("c60.png", "Confusion matrices of the two best models at their thresholds and calibration of three models on the test period.", 15.5)
para(f"Choice of the final model. By the rule fixed beforehand, the highest validation PR AUC, the Random Forest ({v['Random Forest']['PR AUC']:.3f}) was selected; "
     f"XGBoost was a tie ({v['XGBoost']['PR AUC']:.3f}). On the test period XGBoost was slightly better ({t['XGBoost']['PR AUC']:.3f} against "
     f"{t['Random Forest']['PR AUC']:.3f}); a bootstrap of 1,000 resamples gave a PR AUC difference of -0.012 (95% interval -0.022 to -0.002) "
     "in XGBoost's favour. I kept the Random Forest because switching after seeing the test result would use the test set for selection; "
     "the practical difference is small and I state plainly that XGBoost was at least as good.")
para(f"The Brier scores of the random forest, XGBoost and logistic regression (0.087-0.090) are close to that of the baseline (0.095), and the calibration "
     "curves lie near the diagonal, so the probabilities are usable. Naive Bayes reaches the highest recall (0.650) only by flagging 4,652 granted "
     "applications, and its Brier score (0.219) shows badly overconfident probabilities.")

h("E. Findings and interpretation")
h("E.1 Key results", 2)
bullets([
    f"The final model reaches test PR AUC {f['PR AUC']:.3f} (baseline {t['Baseline (prior)']['PR AUC']:.3f}, about 2.4 times higher) and ROC AUC {f['ROC AUC']:.3f}.",
    f"At the validation threshold of {f['threshold']:.3f} it finds {f['TPR (recall)']:.1%} of refusals (892 of 1,627), leaves {f['TNR']:.1%} of granted applications alone, and {f['Precision']:.1%} of its flags are real refusals (about 2.2 times the base rate).",
    "Reviewing the 10% of applications with the highest predicted risk finds 28% of all refusals; 30% of that group are refused, against 10.7% overall.",
    "Performance is modest: a refusal depends largely on the planner's judgement, local policy and site conditions that are not in the register.",
])
h("E.2 What drives the predictions", 2)
para("The description text carries most of the signal. Removing the text and keyword features drops the validation PR AUC from 0.281 to 0.199 "
     "(ROC AUC 0.764 to 0.668); text and keywords alone reach 0.231, so the other fields add information. Removing authority and location "
     "costs little (0.264). Permutation importance agrees: shuffling the description lowers validation PR AUC by 0.135, far more than longitude "
     "(0.032) or application type (0.031).")
figure("c67.png", "Permutation importance on the validation period: drop in PR AUC when one original column is shuffled.", 11)
para("In the logistic regression, words such as advertising, mobile, apartments, bedrooms and cabin point towards refusal, while window, "
     "sunroom, porch and school point towards a grant. Extension of duration, outline permission and several authorities (Fingal, South Dublin, "
     "Louth, Wexford) raise the refusal odds; permission consequent and authorities such as Leitrim and Donegal lower them. These are "
     "associations in this data, not causes.")
h("E.3 Limitations, ethics and future work", 2)
bullets([
    ("Selection of cases. ", "Only applications that reached a grant or a refusal are modelled; about 19% had no decision recorded, mostly incomplete or withdrawn. The model describes decided applications, not all submissions."),
    ("Recording practice. ", "Authorities record data differently, and the share of unusable labels differs between them (up to about 39%). Part of the signal is recording habit."),
    ("Small leakage risk. ", "About 6% of descriptions end with process notes such as 'AI rcvd 13/03/24' (additional information received), added after submission. Removing such words changed a text-only model little (validation PR AUC 0.227 to 0.221), but they are a risk."),
    ("Uneven performance. ", "Flag rates range from about 7% (Tipperary) to 63% (Wexford) and within-authority ROC AUC from 0.58 to 0.79: the model partly reproduces how often each authority refuses. For extension of duration and outline permission almost everything is flagged (recall 1.0, precision 0.16 and 0.31), so the model only states that category's high base rate."),
    ("Test below validation. ", "PR AUC fell for the Random Forest from 0.280 to 0.252, and the test set has only 1,627 refusals. No model was retuned after seeing the test period."),
    ("Threshold depends on cost. ", "Weighting false alarms more (F0.5) finds 18.9% of refusals with 31.8% of flags correct; weighting missed refusals more (F2) finds 74.7% but only 19.2% of flags are correct and 5,104 granted applications are flagged. The app lets the user move the threshold."),
])
para("Ethics. Using the planning authority and location as features carries regional differences in refusal practice into the scores and could make "
     "applicants in some places look systematically riskier. Applicant names and addresses were deliberately not downloaded or used. Any use should be "
     "advisory, explainable to the applicant, audited for differences between areas, and never decide an application. Descriptions are public text "
     "but must still be handled under data-protection rules.")
para("Future work: remove post-submission notes from the text; test word embeddings or a pre-trained language model; add information known at "
     "submission such as zoning, flood risk and protected-structure flags from other public registers; calibrate the probabilities; and evaluate "
     "separately for each authority with more data.")
h("E.4 Deployment and reproducibility", 2)
para(f"The model is deployed in a six-page Streamlit app (dashboard, data exploration, preprocessing, model training, evaluation, prediction) at "
     f"{APP_URL}. The prediction page scores one application or a CSV batch and shows a risk scale with the flag threshold; the training page "
     f"refits a chosen algorithm on a sample live. The repository ({REPO_URL}) contains the notebook, the pipeline code in src/, the saved "
     "model, a requirements file, a uv lock file, a Dockerfile and a README with run and deploy instructions.")

h("References")
refs = [
    "Breiman, L. (2001) 'Random forests', Machine Learning, 45(1), pp. 5-32.",
    "Brier, G.W. (1950) 'Verification of forecasts expressed in terms of probability', Monthly Weather Review, 78(1), pp. 1-3.",
    "Chen, T. and Guestrin, C. (2016) 'XGBoost: a scalable tree boosting system', Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 785-794.",
    "Cramer, H. (1946) Mathematical methods of statistics. Princeton: Princeton University Press.",
    "Davis, J. and Goadrich, M. (2006) 'The relationship between precision-recall and ROC curves', Proceedings of the 23rd International Conference on Machine Learning, pp. 233-240.",
    "Department of Housing, Local Government and Heritage (n.d.) National Planning Applications. Available at: https://data.gov.ie/dataset/national-planning-applications (Accessed: 1 December 2026). Licence: CC BY 4.0.",
    "Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', Journal of Machine Learning Research, 12, pp. 2825-2830.",
    "Saito, T. and Rehmsmeyer, M. (2015) 'The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets', PLoS ONE, 10(3), e0118432.",
]
for r in refs:
    p = para(r)
    p.paragraph_format.left_indent = Cm(1.0)
    p.paragraph_format.first_line_indent = Cm(-1.0)

doc.core_properties.author = ID
doc.core_properties.last_modified_by = ID
doc.core_properties.comments = ""
doc.core_properties.title = "Predicting the refusal of planning applications in Ireland"
out = ROOT / "report" / "MLDA_CW1_report.docx"
doc.save(out)
print("saved", out)
