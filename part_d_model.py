"""Part D: churn model, leakage check and outreach threshold chosen in rupees.

Run (after Part B):  python part_d_model.py
Reads outputs/subscriber_features.csv in its file order (by subscriber_id); every random choice uses 42.

SMOTE: the script uses imbalanced-learn's SMOTE when the package is installed. When it is not, it falls back to
`smote_fit_resample` below, a local copy of the same algorithm (k_neighbors=5, one uniform step per synthetic row,
RandomState(42)). The implementation used is written to outputs/split_and_baseline.json as `smote_implementation`.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_IMPLEMENTATION = "imbalanced-learn SMOTE"
except ImportError:                                   # pragma: no cover - only where imbalanced-learn is missing
    SMOTE = None
    SMOTE_IMPLEMENTATION = "local re-implementation (imbalanced-learn not installed)"

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d", "avg_resolution_hours",
           "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
CANDIDATES = NUMERIC + CATEGORICAL
# economics (fixed by the brief)
CONTACT_COST, RETAIN_RATE, CUSTOMER_VALUE = 500, 0.35, 4800
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]            # 0.10 ... 0.70


def write_csv(df, name):
    os.makedirs("outputs", exist_ok=True)
    df.to_csv("outputs/%s" % name, index=False, lineterminator="\n")


def make_pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def lr():
    return LogisticRegression(max_iter=1000, random_state=SEED)


def smote_fit_resample(X, y, random_state=SEED, k_neighbors=5):
    """SMOTE for a binary problem, following imbalanced-learn's algorithm: for each synthetic row pick a minority row and
    one of its k nearest minority neighbours at random and move a uniform random fraction of the way towards it."""
    rs = check_random_state(random_state)
    y = np.asarray(y)
    counts = np.bincount(y)
    minority = int(counts.argmin())
    n_new = int(counts.max() - counts.min())
    X_min = X[np.flatnonzero(y == minority)]
    neighbours = NearestNeighbors(n_neighbors=k_neighbors + 1).fit(X_min).kneighbors(X_min, return_distance=False)[:, 1:]
    picks = rs.randint(low=0, high=neighbours.size, size=n_new)
    steps = rs.uniform(size=n_new)[:, np.newaxis]
    rows, cols = np.floor_divide(picks, neighbours.shape[1]), np.mod(picks, neighbours.shape[1])
    X_new = X_min[rows] + steps * (X_min[neighbours[rows, cols]] - X_min[rows])
    return np.vstack([X, X_new]), np.hstack([y, np.full(n_new, minority)])


def oversample(X, y):
    if SMOTE is not None:
        return SMOTE(random_state=SEED).fit_resample(X, y)
    return smote_fit_resample(X, y)


def single_feature_auc(y, values):
    a = roc_auc_score(y, values)
    return max(a, 1 - a)                                # direction-free


def metrics_row(name, y_true, pred, proba):
    return {"strategy": name, "accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0), "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0), "roc_auc": roc_auc_score(y_true, proba)}


def whole_or_round(v, digits=4):
    v = round(float(v), digits)                   # 56 * 0.35 * 4800 is 94079.99999999999 in floating point
    return int(v) if v == int(v) else v


def main():
    df = pd.read_csv("outputs/subscriber_features.csv")                 # file order, never sorted or shuffled
    df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)   # no ticket = 0
    y = df["churned"]
    X = pd.get_dummies(df[CANDIDATES], columns=CATEGORICAL, drop_first=True).astype(float)      # 12 numeric columns
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    leaks = pd.DataFrame({"retention_offer_declined": df["retention_offer_declined"].astype(float),
                          "cancellation_reason": df["cancellation_reason"].notna().astype(float)})   # "is not empty"

    # ---- Task 1: split and baseline (smote_* keys are added after Task 4)
    summary = {"train_rows": len(X_train), "test_rows": len(X_test), "train_churners": int(y_train.sum()),
               "test_churners": int(y_test.sum()), "lazy_accuracy": round(float(1 - y_test.mean()), 4), "lazy_recall": 0}

    # ---- Task 2: leakage hunt
    scan_frame = pd.concat([df[NUMERIC].assign(avg_resolution_hours=df["avg_resolution_hours"].fillna(df["avg_resolution_hours"].median())),
                            leaks], axis=1)
    scan = [{"feature": c, "single_feature_auc": round(single_feature_auc(y, scan_frame[c]), 4)} for c in scan_frame.columns]
    for row in scan:
        row["flagged"] = row["single_feature_auc"] >= 0.90
    write_csv(pd.DataFrame(scan), "leakage_scan.csv")

    comparison = []
    for variant, frame in (("clean", X), ("with_leaks", X.join(leaks))):
        pipe = make_pipe(lr()).fit(frame.loc[X_train.index], y_train)
        coefs = pd.Series(np.abs(pipe[-1].coef_[0]), index=frame.columns)
        comparison.append({"variant": variant,
                           "test_auc": round(roc_auc_score(y_test, pipe.predict_proba(frame.loc[X_test.index])[:, 1]), 4),
                           "largest_abs_coefficient": round(float(coefs.max()), 4),
                           "median_abs_other_coefficients": round(float(coefs.drop(coefs.idxmax()).median()), 4)})
    write_csv(pd.DataFrame(comparison), "leakage_model_comparison.csv")

    # ---- Task 3: sixteen models, 5-fold cross-validation on the training rows
    models = {"lr": lr()}
    for k in (3, 5, 7, 9, 11):
        models["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
    models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in (10, 20, 50, 100):
        models["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for rate in (0.1, 0.5):
        models["gb_lr%s" % rate] = GradientBoostingClassifier(learning_rate=rate, max_depth=3, n_estimators=100, random_state=SEED)
    rows = []
    for name, model in models.items():
        cv = cross_validate(make_pipe(model), X_train, y_train, cv=skf, return_train_score=True,
                            scoring={"f1": "f1", "auc": "roc_auc", "acc": "accuracy"})
        auc_mean, auc_std = cv["test_auc"].mean(), cv["test_auc"].std(ddof=1)
        rows.append({"model": name, "cv_f1_mean": cv["test_f1"].mean(), "cv_f1_std": cv["test_f1"].std(ddof=1),
                     "cv_auc_mean": auc_mean, "cv_auc_std": auc_std, "cv_auc_low": auc_mean - 2 * auc_std,
                     "cv_auc_high": auc_mean + 2 * auc_std, "cv_accuracy_mean": cv["test_acc"].mean(),
                     "train_accuracy_mean": cv["train_acc"].mean(), "fit_seconds_mean": cv["fit_time"].mean()})
    write_csv(pd.DataFrame(rows).round(4), "model_comparison.csv")

    # ---- Task 4: three ways to handle the imbalance (logistic regression, 0.5 cut-off, 478 test rows)
    plain = make_pipe(lr()).fit(X_train, y_train)
    prep = plain[:-1]                                                   # imputer + scaler fitted on the training rows only
    Xtr_s, Xte_s = prep.transform(X_train), prep.transform(X_test)
    balanced = LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced").fit(Xtr_s, y_train)
    X_smote, y_smote = oversample(Xtr_s, y_train.to_numpy())            # training rows only, never the test rows
    smoted = lr().fit(X_smote, y_smote)
    imbalance = [metrics_row(name, y_test, m.predict(Xte_s), m.predict_proba(Xte_s)[:, 1])
                 for name, m in (("none", plain[-1]), ("class_weight_balanced", balanced), ("smote", smoted))]
    write_csv(pd.DataFrame(imbalance).round(4), "imbalance_comparison.csv")
    summary.update(smote_train_rows=int(len(y_smote)), smote_train_churners=int(y_smote.sum()),
                   smote_implementation=SMOTE_IMPLEMENTATION)
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ---- Task 5: the threshold, chosen by money
    proba = plain.predict_proba(X_test)[:, 1]
    table, doubled = [], []
    for t in THRESHOLDS:
        contact = proba >= t
        tp = int((contact & (y_test.to_numpy() == 1)).sum())
        fp = int((contact & (y_test.to_numpy() == 0)).sum())
        fn = int((~contact & (y_test.to_numpy() == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        gain = tp * RETAIN_RATE * CUSTOMER_VALUE
        table.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4), "recall": round(recall, 4),
                      "f1": round(f1, 4), "net_value_inr": whole_or_round(gain - (tp + fp) * CONTACT_COST)})
        doubled.append({"threshold": t, "net_value_inr": whole_or_round(gain - (tp + fp) * 2 * CONTACT_COST)})
    tdf = pd.DataFrame(table)
    write_csv(tdf, "threshold_table.csv")
    write_csv(pd.DataFrame(doubled), "threshold_table_doubled_cost.csv")      # extra file for README D-4
    best = tdf.loc[tdf["net_value_inr"].idxmax()]                            # first (lowest) threshold on a tie
    best_f1 = tdf.loc[tdf["f1"].idxmax()]
    best_doubled = max(doubled, key=lambda r: r["net_value_inr"])
    chosen = {"threshold": float(best["threshold"]), "net_value_inr": whole_or_round(best["net_value_inr"]),
              "f1_optimal_threshold": float(best_f1["threshold"]), "net_value_at_f1_optimal_inr": whole_or_round(best_f1["net_value_inr"]),
              "threshold_at_doubled_cost": best_doubled["threshold"], "net_value_at_doubled_cost_inr": best_doubled["net_value_inr"]}
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)

    # ---- Task 6: read the model, then score everyone out-of-fold
    write_csv(pd.DataFrame({"feature": X.columns, "coefficient": plain[-1].coef_[0].round(4)}), "lr_coefficients.csv")
    oof = cross_val_predict(make_pipe(lr()), X, y, cv=skf, method="predict_proba")[:, 1]
    T = chosen["threshold"]
    band = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))
    write_csv(pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": np.round(oof, 4), "risk_band": band}),
              "churn_scores.csv")
    scored = pd.DataFrame({"band": band, "churned": y})
    summary_scores = {"oof_roc_auc": round(float(roc_auc_score(y, oof)), 4), "threshold": T,
                      "rows_per_band": {b: int((scored["band"] == b).sum()) for b in ("High", "Medium", "Low")},
                      "churn_rate_per_band": {b: round(float(scored.loc[scored["band"] == b, "churned"].mean()), 4)
                                              for b in ("High", "Medium", "Low")}}
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_scores, f, indent=2)

    for name in ["split_and_baseline.json", "leakage_scan.csv", "leakage_model_comparison.csv", "imbalance_comparison.csv",
                 "threshold_table.csv", "chosen_threshold.json", "lr_coefficients.csv", "churn_scores_summary.json"]:
        print("==", name)
        print(open("outputs/" + name).read())


if __name__ == "__main__":
    main()
