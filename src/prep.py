from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
KEY = ["PlanningAuthority", "ApplicationNumber"]
TARGET = "Refused"


def load_raw(raw: Path = RAW) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = ["ReceivedDate", "WithdrawnDate", "DecisionDate", "FIRequestDate"]
    apps = pd.read_csv(raw / "applications.csv.gz", low_memory=False, parse_dates=dates,
                       dtype={"ApplicationNumber": str})
    sites = pd.read_csv(raw / "sites.csv.gz", dtype={"ApplicationNumber": str})
    return apps, sites


def tidy(text: pd.Series) -> pd.Series:
    out = text.astype("string").str.upper().str.replace(r"\s+", " ", regex=True).str.strip()
    return out.mask(out == "")


def join_sites(apps: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    a = apps.assign(key_no=tidy(apps["ApplicationNumber"]))
    s = sites.assign(key_no=tidy(sites["ApplicationNumber"]))
    s = s.groupby(["PlanningAuthority", "key_no"], as_index=False)["Shape__Area"].median()
    out = a.merge(s, on=["PlanningAuthority", "key_no"], how="left", validate="many_to_one")
    assert len(out) == len(apps), "join changed the number of rows"
    out["PolygonHa"] = out["Shape__Area"] * np.cos(np.radians(out["Latitude"])) ** 2 / 10_000
    return out.drop(columns="Shape__Area")


def decision_group(decision: pd.Series) -> pd.Series:
    d = tidy(decision).fillna("")
    rules = [
        (d == "", "no decision recorded"),
        (d.str.contains("INVA"), "invalid"),
        (d.str.contains("WITHDR"), "withdrawn"),
        (d.str.contains(r"EXEMPT|^S5|SECTION 5", regex=True), "exemption ruling"),
        (d.str.contains("SPLIT") | (d.str.contains("GRANT") & d.str.contains("REF(?:USE|USAL)?\\b|REFUS", regex=True)),
         "split decision"),
        (d.str.startswith("REFUS"), "refused"),
        (d.str.contains(r"CONDITIONAL|GRANT|^APPROV|PART 8 APPROVED", regex=True), "granted"),
    ]
    out = pd.Series("other / not a final decision", index=decision.index, dtype="object")
    done = pd.Series(False, index=decision.index)
    for mask, name in rules:
        hit = mask.astype(bool) & ~done
        out[hit] = name
        done |= hit
    return out


def application_type(kind: pd.Series) -> pd.Series:
    t = tidy(kind).fillna("")
    rules = [(r"SECTION 5|SECT\. 5|EXEMPT|PART V|PART 8|PART X|PART V|179|SUB-ARTICLE|PART 10|LICENCE|AREA PLAN",
              "not a planning application"),
             (r"EXTENSION OF DURATION|EXTENSION OF DUR", "extension of duration"),
             (r"OUTLINE.*(?:CONSEQUENT|FOOT|GRANT)|CONSEQUENT|FOLLOWING GRANT|ON FOOT", "permission consequent"),
             (r"OUTLINE", "outline permission"),
             (r"PERMISSION AND RETENTION", "permission and retention"),
             (r"RETENTION", "retention"),
             (r"LRD|SDZ|STRATEGIC", "large-scale / strategic"),
             (r"PERM|APPROVAL", "permission")]
    out = pd.Series("unknown", index=kind.index, dtype="object")
    done = pd.Series(False, index=kind.index)
    for pattern, name in rules:
        hit = t.str.contains(pattern, regex=True).astype(bool) & ~done
        out[hit] = name
        done |= hit
    return out


def area_units(df: pd.DataFrame) -> pd.Series:
    ratio = (df["AreaofSite"] / df["PolygonHa"]).replace([np.inf, -np.inf], np.nan)
    med = ratio.where(ratio > 0).groupby(df["PlanningAuthority"]).median()
    return med.map(lambda r: "square metres" if r > 1000 else ("unknown" if pd.isna(r) else "hectares"))


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    log: list[tuple[str, int]] = [("rows after join", len(df))]
    df = df.copy()
    df["Outcome"] = decision_group(df["Decision"])
    df["Type"] = application_type(df["ApplicationType"])

    conflict = df.groupby(["PlanningAuthority", "key_no"])["Outcome"].transform("nunique") > 1
    log.append(("removed: duplicate key with contradictory outcomes", int(conflict.sum())))
    df = df[~conflict]
    before = len(df)
    df = df.sort_values("OBJECTID").drop_duplicates(["PlanningAuthority", "key_no"], keep="last")
    log.append(("removed: repeated authority + application number", before - len(df)))

    bad_type = df["Type"] == "not a planning application"
    log.append(("removed: not a planning application (exemption certificates, Part 8 etc.)", int(bad_type.sum())))
    df = df[~bad_type]
    for reason, n in df.loc[~df["Outcome"].isin(["granted", "refused"]), "Outcome"].value_counts().items():
        log.append((f"removed: {reason}", int(n)))
    df = df[df["Outcome"].isin(["granted", "refused"])].copy()
    df[TARGET] = (df["Outcome"] == "refused").astype(int)

    impossible = df["DecisionDate"].notna() & ((df["DecisionDate"] < df["ReceivedDate"])
                                               | (df["DecisionDate"] > pd.Timestamp("2026-12-01")))
    log.append(("flagged: impossible decision date (before receipt or in the future)", int(impossible.sum())))

    units = area_units(df)
    in_m2 = df["PlanningAuthority"].map(units) == "square metres"
    df["SiteHa"] = df["AreaofSite"].where(~in_m2, df["AreaofSite"] / 10_000)
    log.append(("site area converted from m2 to hectares", int((in_m2 & df["AreaofSite"].notna()).sum())))
    bad = (df["SiteHa"] <= 0) | (df["SiteHa"] > 1000)
    log.append(("site area set missing: zero or above 1,000 ha", int(bad.sum())))
    df.loc[bad, "SiteHa"] = np.nan
    poly = df["PolygonHa"].where((df["PolygonHa"] >= 0.001) & (df["PolygonHa"] <= 1000))
    disagree = df["SiteHa"].notna() & poly.notna() & ((df["SiteHa"] / poly > 10) | (df["SiteHa"] / poly < 0.1))
    log.append(("site area replaced by polygon area: differs more than tenfold", int(disagree.sum())))
    df.loc[disagree, "SiteHa"] = poly[disagree]
    fill = df["SiteHa"].isna() & poly.notna()
    log.append(("site area filled from polygon area", int(fill.sum())))
    df.loc[fill, "SiteHa"] = poly[fill]
    log.append(("site area still missing (imputed later from training data)", int(df["SiteHa"].isna().sum())))

    huge = df["FloorArea"] > 500_000
    log.append(("floor area set missing: above 500,000 m2", int(huge.sum())))
    df.loc[huge, "FloorArea"] = np.nan

    outside = ~(df["Latitude"].between(51.3, 55.5) & df["Longitude"].between(-10.7, -5.9))
    log.append(("coordinates set missing: outside Ireland", int(outside.sum())))
    df.loc[outside, ["Latitude", "Longitude"]] = np.nan

    one_off = tidy(df["OneOffHouse"])
    df["OneOffHouse"] = np.select([one_off.isin(["Y", "YES", "ONE", "SINGLE HOUSE"]).fillna(False),
                                   one_off.isin(["N", "NO"]).fillna(False)], ["yes", "no"], default="not recorded")
    df["Description"] = df["DevelopmentDescription"].fillna("").str.lower().str.replace(r"\s+", " ", regex=True)
    log.append(("rows in modelling table", len(df)))
    return df.reset_index(drop=True), log


KEYWORDS = {"kw_retention": r"retention|retain", "kw_extension": r"\bexten", "kw_new_dwelling":
            r"(?:new|construct\w*|erect\w*)[^.]{0,60}(?:dwelling|house|bungalow)", "kw_septic":
            r"septic|waste ?water|effluent|percolation", "kw_demolition": r"demoli", "kw_apartments": r"apartment",
            "kw_agricultural": r"agricultur|slatted|farm|livestock", "kw_signage": r"\bsign", "kw_protected":
            r"protected structure|conservation area", "kw_change_use": r"change of use"}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Month"] = df["ReceivedDate"].dt.month
    df["Weekday"] = df["ReceivedDate"].dt.dayofweek
    df["DescWords"] = df["Description"].str.split().str.len()
    df["UnitsPerHa"] = df["NumResidentialUnits"] / df["SiteHa"]
    df["FloorToSite"] = df["FloorArea"] / (df["SiteHa"] * 10_000)
    df["HasFloorArea"] = (df["FloorArea"] > 0).astype(int)
    df["HasUnits"] = (df["NumResidentialUnits"] > 0).astype(int)
    for name, pattern in KEYWORDS.items():
        df[name] = df["Description"].str.contains(pattern, regex=True).astype(int)
    return df


SKEWED = ["SiteHa", "FloorArea", "NumResidentialUnits", "DescWords", "UnitsPerHa", "FloorToSite"]
PLAIN = ["Latitude", "Longitude"]
BINARY = ["HasFloorArea", "HasUnits", *KEYWORDS]
CATEGORICAL = ["PlanningAuthority", "Type", "OneOffHouse", "Month", "Weekday"]
TEXT = "Description"
FEATURES = SKEWED + PLAIN + BINARY + CATEGORICAL + [TEXT]


def time_split(df: pd.DataFrame):
    received = df["ReceivedDate"]
    train = df[received < "2025-01-01"]
    valid = df[(received >= "2025-01-01") & (received < "2025-07-01")]
    test = df[received >= "2025-07-01"]
    return train, valid, test


def make_preprocessor(text_features: int = 2000) -> ColumnTransformer:
    skewed = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                       ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                       ("scale", StandardScaler())])
    plain = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer([
        ("skewed", skewed, SKEWED),
        ("plain", plain, PLAIN),
        ("binary", "passthrough", BINARY),
        ("categorical", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
        ("text", TfidfVectorizer(max_features=text_features, min_df=20, ngram_range=(1, 2), stop_words="english",
                                 sublinear_tf=True), TEXT),
    ])
