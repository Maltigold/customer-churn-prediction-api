"""Train, compare and save churn models.

* Compares logistic regression, random forest and XGBoost with 5-fold stratified
  cross-validation on the training set (80%), then scores the chosen model once
  on the untouched test set (20%).
* Every run is logged to MLflow (parameters, metrics, the model and its charts).
* Chooses a decision threshold from a simple retention-cost model instead of the
  default 0.5 (see business_threshold).
* Saves the final pipeline to models/churn_model.joblib for the API.
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from churn.data import CATEGORICAL, FEATURES, NUMERIC, ROOT, TARGET, load

SEED = 42
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"

# Business assumptions for choosing the threshold (stated in the README):
# offering a retention discount to a customer costs £50; a customer who churns
# loses about £500 of future revenue; an offer saves 30% of the customers who
# would otherwise have left.
OFFER_COST, CUSTOMER_VALUE, SAVE_RATE = 50, 500, 0.30


def preprocessor(scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ], verbose_feature_names_out=False)


def candidates(pos_weight: float) -> dict:
    return {
        "logistic_regression": Pipeline([
            ("prep", preprocessor(scale=True)),
            ("model", LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")),
        ]),
        "random_forest": Pipeline([
            ("prep", preprocessor(scale=False)),
            ("model", RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                             class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ]),
        "xgboost": Pipeline([
            ("prep", preprocessor(scale=False)),
            ("model", XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                                    colsample_bytree=0.8, scale_pos_weight=pos_weight,
                                    eval_metric="logloss", random_state=SEED, n_jobs=4)),
        ]),
    }


def business_threshold(y_true, proba):
    """Pick the threshold that maximises expected net saving from retention offers."""
    best = (0.5, -np.inf)
    for t in np.arange(0.05, 0.96, 0.01):
        pred = proba >= t
        tp = np.sum(pred & (y_true == 1))
        offers = np.sum(pred)
        saving = tp * SAVE_RATE * CUSTOMER_VALUE - offers * OFFER_COST
        if saving > best[1]:
            best = (round(float(t), 2), float(saving))
    return best


def main():
    df = load()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("telco-churn")
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "recall": "recall", "f1": "f1"}

    results = {}
    for name, pipe in candidates(pos_weight).items():
        with mlflow.start_run(run_name=f"cv_{name}"):
            s = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=1)
            metrics = {f"cv_{k}": float(np.mean(s[f"test_{k}"])) for k in scoring}
            mlflow.log_params({"model": name, **{k: v for k, v in pipe.named_steps["model"].get_params().items()
                                                 if isinstance(v, (int, float, str)) and v is not None}})
            mlflow.log_metrics(metrics)
            results[name] = metrics
            print(f"{name:20s} " + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

    table = pd.DataFrame(results).T.sort_values("cv_roc_auc", ascending=False)
    best_name = table.index[0]
    print(f"\nbest by cross-validated ROC-AUC: {best_name}")

    final = candidates(pos_weight)[best_name].fit(X_tr, y_tr)
    proba = final.predict_proba(X_te)[:, 1]
    threshold = business_threshold_cv(best_name, pos_weight, X_tr, y_tr, cv)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    saving_model = tp * SAVE_RATE * CUSTOMER_VALUE - (tp + fp) * OFFER_COST
    saving_all = y_te.sum() * SAVE_RATE * CUSTOMER_VALUE - len(y_te) * OFFER_COST

    test = {
        "test_roc_auc": roc_auc_score(y_te, proba),
        "test_pr_auc": average_precision_score(y_te, proba),
        "test_recall": recall_score(y_te, pred),
        "test_precision": precision_score(y_te, pred),
        "test_f1": f1_score(y_te, pred),
        "threshold": threshold,
        "test_net_saving_gbp": float(saving_model),
        "test_net_saving_offer_everyone_gbp": float(saving_all),
        "test_customers": int(len(y_te)),
        "test_churners": int(y_te.sum()),
        "true_positives": int(tp), "false_positives": int(fp), "false_negatives": int(fn), "true_negatives": int(tn),
    }
    print("\nheld-out test set:\n" + json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in test.items()}, indent=2))

    # ---- charts ----
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fpr, tpr, _ = roc_curve(y_te, proba)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, color="#4F6FFF", lw=2.5, label=f"{best_name} (AUC {test['test_roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="random guess")
    ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve, held-out test set")
    ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(FIG_DIR / "roc_curve.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    table[["cv_roc_auc", "cv_pr_auc", "cv_recall", "cv_f1"]].plot.bar(ax=ax, color=["#4F6FFF", "#22D3EE", "#F5B14C", "#94A3B8"], rot=0)
    ax.set(ylim=(0, 1), title="Model comparison (5-fold cross-validation)", ylabel="score")
    ax.legend(["ROC-AUC", "PR-AUC", "Recall", "F1"], ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "model_comparison.png", dpi=150); plt.close(fig)

    # SHAP explanations
    prep, model = final.named_steps["prep"], final.named_steps["model"]
    X_te_t = pd.DataFrame(prep.transform(X_te), columns=prep.get_feature_names_out())
    if best_name == "logistic_regression":
        explainer = shap.LinearExplainer(model, pd.DataFrame(prep.transform(X_tr), columns=X_te_t.columns))
    else:
        explainer = shap.TreeExplainer(model)
    sv = explainer(X_te_t)
    shap.plots.beeswarm(sv, max_display=12, show=False)
    plt.title("What drives churn (SHAP values, test set)"); plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close("all")
    importance = pd.Series(np.abs(sv.values).mean(0), index=X_te_t.columns).sort_values(ascending=False)

    # ---- save ----
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODELS_DIR / "churn_model.joblib")
    meta = {"model": best_name, "threshold": threshold, "features": FEATURES, "cv_results": table.round(4).to_dict(),
            "test_metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in test.items()},
            "top_drivers": importance.head(10).round(4).to_dict(),
            "business_assumptions": {"offer_cost_gbp": OFFER_COST, "customer_value_gbp": CUSTOMER_VALUE, "save_rate": SAVE_RATE}}
    (MODELS_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2))

    with mlflow.start_run(run_name=f"final_{best_name}"):
        mlflow.log_params({"model": best_name, "threshold": threshold, **meta["business_assumptions"]})
        mlflow.log_metrics({k: v for k, v in test.items() if isinstance(v, (int, float))})
        for f in FIG_DIR.glob("*.png"):
            mlflow.log_artifact(str(f), "figures")
        mlflow.sklearn.log_model(final, name="model", input_example=X_te.head(3),
                                 skops_trusted_types=["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"])
    print("\nsaved models/churn_model.joblib and models/model_meta.json")


def business_threshold_cv(name, pos_weight, X_tr, y_tr, cv):
    """Choose the threshold on out-of-fold predictions so the test set stays untouched."""
    oof = np.zeros(len(y_tr))
    for tr, va in cv.split(X_tr, y_tr):
        m = candidates(pos_weight)[name].fit(X_tr.iloc[tr], y_tr.iloc[tr])
        oof[va] = m.predict_proba(X_tr.iloc[va])[:, 1]
    t, saving = business_threshold(y_tr.values, oof)
    print(f"business threshold from out-of-fold predictions: {t} (net saving on training folds £{saving:,.0f})")
    return t


if __name__ == "__main__":
    main()
