import time
from pathlib import Path

import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
BASE = ("https://services.arcgis.com/NzlPQPKn5QF9v2US/arcgis/rest/services/"
        "IrishPlanningApplications/FeatureServer")
WHERE = "ReceivedDate >= DATE '2023-01-01' AND ReceivedDate < DATE '2026-01-01'"
POINT_FIELDS = ["OBJECTID", "PlanningAuthority", "ApplicationNumber", "DevelopmentDescription", "ApplicationStatus",
                "ApplicationType", "Decision", "LandUseCode", "AreaofSite", "NumResidentialUnits", "OneOffHouse",
                "FloorArea", "ReceivedDate", "WithdrawnDate", "DecisionDate", "AppealDecision", "FIRequestDate"]
SITE_FIELDS = ["OBJECTID", "PlanningAuthority", "ApplicationNumber", "Shape__Area"]


def fetch(layer: int, fields: list[str], geometry: bool) -> pd.DataFrame:
    rows, last = [], 0
    while True:
        params = {"where": f"({WHERE}) AND OBJECTID > {last}", "outFields": ",".join(fields),
                  "orderByFields": "OBJECTID", "resultRecordCount": 2000, "f": "json",
                  "returnGeometry": str(geometry).lower(), "outSR": 4326}
        for attempt in range(5):
            try:
                features = requests.get(f"{BASE}/{layer}/query", params=params, timeout=120).json()["features"]
                break
            except (requests.RequestException, KeyError, ValueError) as error:
                print(f"layer {layer} retry {attempt + 1}: {type(error).__name__}")
                time.sleep(5)
        else:
            raise SystemExit(f"layer {layer}: download failed after 5 attempts")
        if not features:
            return pd.DataFrame(rows)
        for f in features:
            row = f["attributes"]
            if geometry:
                point = f.get("geometry") or {}
                row["Longitude"], row["Latitude"] = point.get("x"), point.get("y")
            rows.append(row)
        last = features[-1]["attributes"]["OBJECTID"]


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for layer, name, fields, geometry in [(0, "applications", POINT_FIELDS, True), (1, "sites", SITE_FIELDS, False)]:
        start = time.time()
        data = fetch(layer, fields, geometry)
        for column in [c for c in data.columns if c.endswith("Date")]:
            data[column] = pd.to_datetime(data[column], unit="ms", errors="coerce")
        data.to_csv(RAW / f"{name}.csv.gz", index=False)
        print(f"{name}: {len(data):,} rows, {data.shape[1]} columns, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
