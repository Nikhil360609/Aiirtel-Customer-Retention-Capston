"""Part D: churn model, leakage check and outreach threshold chosen in rupees.

Run after part_b_reconcile.py:  python part_d_model.py
Reads outputs/subscriber_features.csv in file order (by subscriber_id) and never sorts or shuffles it.
Every random choice uses 42.
"""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
LEAK_CANDIDATES = ["retention_offer_declined", "cancellation_reason"]
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]  # 0.10, 0.15, ..., 0.70

# the fixed economics of a retention call
CONTACT_COST_INR = 500
RETAIN_RATE = 0.35
RETAINED_VALUE_INR = 4800


def make_cv():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def lr_pipeline(**kwargs):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, random_state=SEED, **kwargs))


# ---------- set-up ----------

def load_data():
    df = pd.read_csv("outputs/subscriber_features.csv")
    for col in ["tickets_90d", "high_priority_tickets"]:
        df[col] = df[col].fillna(0)  # an empty count means no ticket
    y = df["churned"].astype(int)
    # encode before the split, exactly as the brief says
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True).astype(float)
    return df, X, y


# ---------- Task 1 ----------

def split_and_baseline(X_train, X_test, y_train, y_test):
    return {
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()), "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(1 - y_test.mean()), 4),  # predicts "does not churn" for everyone
        "lazy_recall": 0,
    }


# ---------- Task 2: leakage ----------

def leakage_scan(df, y):
    cols = {c: df[c] for c in NUMERIC}
    cols["avg_resolution_hours"] = df["avg_resolution_hours"].fillna(df["avg_resolution_hours"].median())
    cols["retention_offer_declined"] = df["retention_offer_declined"]
    cols["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)  # "is not empty"
    rows = []
    for name, values in cols.items():
        a = roc_auc_score(y, values)
        auc = max(a, 1 - a)  # direction-free
        rows.append((name, round(float(auc), 4), bool(auc >= 0.90)))
    return pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])


def leakage_model_comparison(df, X, y, X_train, X_test, y_train, y_test):
    leaks = pd.DataFrame({"retention_offer_declined": df["retention_offer_declined"].astype(float),
                          "cancellation_reason": df["cancellation_reason"].notna().astype(float)})
    variants = {"clean": X, "with_leaks": pd.concat([X, leaks], axis=1)}
    rows = []
    for name, features in variants.items():
        pipe = lr_pipeline().fit(features.loc[X_train.index], y_train)
        auc = roc_auc_score(y_test, pipe.predict_proba(features.loc[X_test.index])[:, 1])
        coefs = pd.Series(np.abs(pipe[-1].coef_[0]), index=features.columns)
        biggest = coefs.idxmax()
        rows.append((name, round(float(auc), 4), round(float(coefs.max()), 4),
                     round(float(coefs.drop(biggest).median()), 4)))
    return pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                                       "median_abs_other_coefficients"])


# ---------- Task 3: sixteen models ----------

def model_zoo():
    return {
        "lr": LogisticRegression(max_iter=1000, random_state=SEED),
        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=SEED),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=SEED),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=SEED),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=SEED),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "gb_lr0.1": GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=SEED),
        "gb_lr0.5": GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=SEED),
    }


def compare_models(X_train, y_train):
    rows = []
    for name, model in model_zoo().items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
        cv = cross_validate(pipe, X_train, y_train, cv=make_cv(), return_train_score=True,
                            scoring={"f1": "f1", "auc": "roc_auc", "acc": "accuracy"})
        auc_mean, auc_std = cv["test_auc"].mean(), cv["test_auc"].std(ddof=1)
        rows.append({
            "model": name,
            "cv_f1_mean": cv["test_f1"].mean(), "cv_f1_std": cv["test_f1"].std(ddof=1),
            "cv_auc_mean": auc_mean, "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std, "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": cv["test_acc"].mean(), "train_accuracy_mean": cv["train_acc"].mean(),
            "fit_seconds_mean": cv["fit_time"].mean(),
        })
    return pd.DataFrame(rows).round(4)


# ---------- Task 4: imbalance ----------

def scores_at_half(y_true, proba):
    pred = (proba >= 0.5).astype(int)
    return (round(accuracy_score(y_true, pred), 4), round(precision_score(y_true, pred, zero_division=0), 4),
            round(recall_score(y_true, pred), 4), round(f1_score(y_true, pred), 4),
            round(roc_auc_score(y_true, proba), 4))


def imbalance_comparison(X_train, X_test, y_train, y_test):
    rows = []
    for strategy, kwargs in [("none", {}), ("class_weight_balanced", {"class_weight": "balanced"})]:
        pipe = lr_pipeline(**kwargs).fit(X_train, y_train)
        rows.append((strategy,) + scores_at_half(y_test, pipe.predict_proba(X_test)[:, 1]))

    # SMOTE: imputer and scaler are fitted on the training rows; only the scaled training rows are oversampled
    imputer, scaler = SimpleImputer(strategy="median"), StandardScaler()
    train_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    test_scaled = scaler.transform(imputer.transform(X_test))
    smote_X, smote_y = SMOTE(random_state=SEED).fit_resample(train_scaled, y_train)
    model = LogisticRegression(max_iter=1000, random_state=SEED).fit(smote_X, smote_y)
    rows.append(("smote",) + scores_at_half(y_test, model.predict_proba(test_scaled)[:, 1]))
    table = pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"])
    return table, int(len(smote_y)), int(np.sum(smote_y == 1))


# ---------- Task 5: threshold by money ----------

def threshold_table(y_test, proba, contact_cost=CONTACT_COST_INR):
    y = np.asarray(y_test)
    rows = []
    for t in THRESHOLDS:
        contacted = proba >= t
        tp = int(np.sum(contacted & (y == 1)))
        fp = int(np.sum(contacted & (y == 0)))
        fn = int(np.sum(~contacted & (y == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        net = tp * RETAIN_RATE * RETAINED_VALUE_INR - (tp + fp) * contact_cost
        rows.append((t, tp, fp, fn, round(precision, 4), round(recall, 4), round(f1, 4), round(net, 2)))
    return pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"])


def choose_threshold(table):
    best = table.loc[table["net_value_inr"].idxmax()]  # on a tie idxmax takes the lower threshold
    f1_key = table["f1"].round(10)
    f1_best = table.loc[f1_key[f1_key == f1_key.max()].index[0]]  # on a tie take the lower threshold
    return {"threshold": float(best["threshold"]), "net_value_inr": float(best["net_value_inr"]),
            "f1_optimal_threshold": float(f1_best["threshold"]),
            "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"])}


# ---------- Task 6: coefficients and out-of-fold scores ----------

def risk_band(p, threshold):
    if p >= threshold:
        return "High"
    if p >= threshold / 2:
        return "Medium"
    return "Low"


def main():
    os.makedirs("outputs", exist_ok=True)
    df, X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    baseline = split_and_baseline(X_train, X_test, y_train, y_test)
    print("Features: %d rows, %d columns | train %d, test %d | churn rate %.4f"
          % (len(X), X.shape[1], len(X_train), len(X_test), y.mean()))

    scan = leakage_scan(df, y)
    scan.to_csv("outputs/leakage_scan.csv", index=False)
    leak_cmp = leakage_model_comparison(df, X, y, X_train, X_test, y_train, y_test)
    leak_cmp.to_csv("outputs/leakage_model_comparison.csv", index=False)
    print("\nLeakage scan (flagged at 0.90):\n" + scan.to_string(index=False))
    print("\nLeakage model comparison:\n" + leak_cmp.to_string(index=False))

    models = compare_models(X_train, y_train)
    models.to_csv("outputs/model_comparison.csv", index=False)
    print("\nModel comparison (5-fold CV on the training rows):\n" + models[
        ["model", "cv_f1_mean", "cv_auc_mean", "cv_auc_std", "cv_accuracy_mean", "train_accuracy_mean"]].to_string(index=False))

    imbalance, smote_rows, smote_churners = imbalance_comparison(X_train, X_test, y_train, y_test)
    imbalance.to_csv("outputs/imbalance_comparison.csv", index=False)
    baseline["smote_train_rows"], baseline["smote_train_churners"] = smote_rows, smote_churners
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2)
    print("\nImbalance (test rows, cut-off 0.5):\n" + imbalance.to_string(index=False))

    plain = lr_pipeline().fit(X_train, y_train)
    proba_test = plain.predict_proba(X_test)[:, 1]
    table = threshold_table(y_test, proba_test)
    table.to_csv("outputs/threshold_table.csv", index=False)
    chosen = choose_threshold(table)
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)
    print("\nThreshold table:\n" + table.to_string(index=False))
    print("\nChosen:", chosen)
    doubled = threshold_table(y_test, proba_test, contact_cost=2 * CONTACT_COST_INR)  # for README answer D-4
    best_doubled = choose_threshold(doubled)
    print("With the contact cost doubled to INR %d: best threshold %.2f, net value INR %.0f (grid stops at 0.70)"
          % (2 * CONTACT_COST_INR, best_doubled["threshold"], best_doubled["net_value_inr"]))

    coefs = pd.DataFrame({"feature": X.columns, "coefficient": plain[-1].coef_[0].round(4)})
    coefs.to_csv("outputs/lr_coefficients.csv", index=False)
    print("\nLogistic regression coefficients (standardised):\n" + coefs.to_string(index=False))

    # out-of-fold probabilities for every subscriber: nobody is scored by a model that saw them
    oof = cross_val_predict(lr_pipeline(), X, y, cv=make_cv(), method="predict_proba")[:, 1].round(4)
    T = chosen["threshold"]
    scores = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof})
    scores["risk_band"] = [risk_band(p, T) for p in oof]
    scores.to_csv("outputs/churn_scores.csv", index=False)
    bands = ["High", "Medium", "Low"]
    summary = {
        "oof_roc_auc": round(float(roc_auc_score(y, oof)), 4),
        "threshold": T,
        "rows_per_band": {b: int((scores["risk_band"] == b).sum()) for b in bands},
        "churn_rate_per_band": {b: round(float(y[scores["risk_band"] == b].mean()), 4) for b in bands},
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nchurn_scores_summary.json:", json.dumps(summary))


if __name__ == "__main__":
    main()
