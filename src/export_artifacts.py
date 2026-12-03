import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

import modeling as M
import prep as P

OUT = Path(__file__).resolve().parents[1] / "models"


def main() -> None:
    data, _ = P.clean(P.join_sites(*P.load_raw()))
    train, valid, test = P.time_split(P.add_features(data))
    fitted, summary, _ = M.load_or_tune(train)
    p_valid, p_test = M.probabilities(fitted, valid), M.probabilities(fitted, test)
    thresholds = {n: M.best_threshold(valid[P.TARGET], p) for n, p in p_valid.items()}
    evaluation = {"thresholds": thresholds,
                  "validation": {n: M.metrics(valid[P.TARGET], p, thresholds[n]) for n, p in p_valid.items()},
                  "test": {n: M.metrics(test[P.TARGET], p, thresholds[n]) for n, p in p_test.items()}}
    final = max((n for n in p_valid if n != "Baseline (prior)"), key=lambda n: evaluation["validation"][n]["PR AUC"])
    evaluation["final_model"] = final
    (OUT / "evaluation.json").write_text(json.dumps(evaluation, indent=1), encoding="utf-8")
    summary["best parameters"] = summary["best parameters"].astype(str)
    summary.reset_index().to_json(OUT / "tuning_summary.json", orient="records", indent=1)
    for name, frame, scores in (("valid", valid, p_valid), ("test", test, p_test)):
        table = pd.DataFrame({"OBJECTID": frame["OBJECTID"].to_numpy(), "refused": frame[P.TARGET].to_numpy(),
                              "authority": frame["PlanningAuthority"].to_numpy(), "type": frame["Type"].to_numpy(),
                              **{n: np.round(p, 5) for n, p in scores.items()}})
        table.to_csv(OUT / f"{name}_scores.csv", index=False)
    imp = permutation_importance(fitted[final], valid[P.FEATURES], valid[P.TARGET], scoring="average_precision",
                                 n_repeats=5, random_state=M.SEED, n_jobs=4)
    (OUT / "importance.json").write_text(json.dumps(dict(sorted(zip(P.FEATURES, map(float, imp.importances_mean)),
                                                                key=lambda kv: -kv[1]))), encoding="utf-8")
    flagged = test.assign(p=p_test[final], flag=(p_test[final] >= thresholds[final]).astype(int))
    rows = []
    for authority, g in flagged.groupby("PlanningAuthority"):
        rows.append({"authority": authority, "applications": len(g), "refused %": g.Refused.mean() * 100,
                     "flagged %": g.flag.mean() * 100, "recall": g.loc[g.Refused == 1, "flag"].mean(),
                     "precision": g.loc[g.flag == 1, "Refused"].mean(),
                     "ROC AUC": roc_auc_score(g.Refused, g.p) if g.Refused.nunique() == 2 else np.nan})
    pd.DataFrame(rows).round(3).to_csv(OUT / "by_authority.csv", index=False)
    print("final model", final, "| files:", sorted(f.name for f in OUT.iterdir()))


if __name__ == "__main__":
    main()
