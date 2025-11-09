import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, GradientBoostingClassifier

# Optional models
HAS_XGB = True
HAS_LGBM = True
try:
    from xgboost import XGBClassifier  # type: ignore
except Exception:
    HAS_XGB = False
try:
    from lightgbm import LGBMClassifier  # type: ignore
except Exception:
    HAS_LGBM = False

# UCI Cleveland heart disease dataset (processed)
# Reference: https://archive.ics.uci.edu/dataset/45/heart+disease
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
CACHE_PATH = DATA_DIR / "heart_cleveland.csv"


def load_or_fetch_data() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    col_names = [
        "age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal","num"
    ]
    if CACHE_PATH.exists():
        df = pd.read_csv(CACHE_PATH)
    else:
        # Load directly from UCI, handle missing values marked as '?'
        df = pd.read_csv(UCI_URL, header=None, names=col_names, na_values="?")
        # Convert target to binary: 0 -> 0 (no disease), 1-4 -> 1 (disease)
        df["target"] = (df["num"].astype(float) > 0).astype(int)
        df = df.drop(columns=["num"])
        df.to_csv(CACHE_PATH, index=False)
    # Ensure correct dtypes after cache load
    if "target" not in df.columns and "num" in df.columns:
        df["target"] = (df["num"].astype(float) > 0).astype(int)
        df = df.drop(columns=["num"]) 
    return df


def build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, List[str]]:
    # All columns are numeric in this dataset, but we still robustly impute and scale for linear models
    num_cols = X.columns.tolist()
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
        ],
        remainder="drop",
    )
    return preprocessor, num_cols


def get_base_models(random_state: int) -> List[Tuple[str, object]]:
    base: List[Tuple[str, object]] = []

    # Logistic Regression with scaling inside its own pipeline
    lr_clf = Pipeline([
        ("scale", StandardScaler(with_mean=True, with_std=True)),
        ("clf", LogisticRegression(max_iter=2000, solver="lbfgs", n_jobs=None, random_state=random_state)),
    ])
    base.append(("logreg", lr_clf))

    # Random Forest (robust baseline)
    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        n_jobs=-1,
        random_state=random_state,
    )
    base.append(("rf", rf))

    # Gradient Boosting (fallback if XGBoost/LightGBM unavailable)
    gbdt = GradientBoostingClassifier(random_state=random_state)
    base.append(("gbdt", gbdt))

    if HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=random_state,
        )
        base.append(("xgb", xgb))

    if HAS_LGBM:
        lgbm = LGBMClassifier(
            n_estimators=700,
            num_leaves=31,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=-1,
        )
        base.append(("lgbm", lgbm))

    return base


def simple_blend_probas(proba_list: List[np.ndarray], weights: List[float] = None) -> np.ndarray:
    if weights is None:
        weights = [1.0] * len(proba_list)
    w = np.array(weights, dtype=float)
    w = w / w.sum()
    # proba_list entries are arrays of shape (n_samples, 2); return prob of class 1
    stacked = np.stack([p[:, 1] for p in proba_list], axis=1)
    blended = (stacked * w).sum(axis=1)
    return np.c_[1 - blended, blended]


def evaluate_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
    y_pred = (y_proba[:, 1] >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, y_proba[:, 1]),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
    }


def main(seed: int, test_size: float):
    print("Loading data ...")
    df = load_or_fetch_data()
    assert "target" in df.columns, "Dataset must contain 'target' column"

    # Coerce numeric columns and impute later if any NaNs
    for c in df.columns:
        if c != "target":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    X = df.drop(columns=["target"])  # All numeric after coercion
    y = df["target"].astype(int).values

    print("Splitting train/test ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    preprocessor, _ = build_preprocessor(X_train)

    base_models = get_base_models(seed)
    print(f"Using base models: {[name for name, _ in base_models]}")

    # Build pipelines for tree/boosting models with imputation only (no scaling needed)
    def make_pipeline_for(model_name: str, est: object) -> Pipeline:
        if model_name in {"logreg"}:
            # Already includes scaler inside its pipeline; still ensure imputer
            return Pipeline([
                ("prep", ColumnTransformer([("num", SimpleImputer(strategy="median"), X_train.columns.tolist())], remainder="drop")),
                ("model", est),
            ])
        else:
            return Pipeline([
                ("prep", ColumnTransformer([("num", SimpleImputer(strategy="median"), X_train.columns.tolist())], remainder="drop")),
                ("model", est),
            ])

    fitted: Dict[str, Pipeline] = {}
    test_probas: Dict[str, np.ndarray] = {}
    metrics: Dict[str, Dict[str, float]] = {}

    # Train base models
    for name, est in base_models:
        pipe = make_pipeline_for(name, est)
        print(f"Training {name} ...")
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)
        fitted[name] = pipe
        test_probas[name] = proba
        metrics[name] = evaluate_metrics(y_test, proba)

    # Simple mean blend
    print("Building simple mean blend ...")
    blend_proba = simple_blend_probas(list(test_probas.values()))
    metrics["blend_mean"] = evaluate_metrics(y_test, blend_proba)

    # Stacking with Logistic Regression meta-learner over the same base estimators
    print("Training stacking ensemble ...")
    stack_estimators = [(n, fitted[n].named_steps["model"]) if n == "logreg" else (n, fitted[n].named_steps["model"]) for n in fitted]
    # Rebuild clean estimators for stacking to avoid leakage of previous fitted state
    stack_estimators = get_base_models(seed)

    stack = StackingClassifier(
        estimators=stack_estimators,
        final_estimator=LogisticRegression(max_iter=2000, solver="lbfgs"),
        stack_method="predict_proba",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        n_jobs=-1,
        passthrough=False,
    )

    stack_pipe = Pipeline([
        ("prep", ColumnTransformer([("num", SimpleImputer(strategy="median"), X_train.columns.tolist())], remainder="drop")),
        ("model", stack),
    ])
    stack_pipe.fit(X_train, y_train)
    stack_proba = stack_pipe.predict_proba(X_test)
    metrics["stacking_lr"] = evaluate_metrics(y_test, stack_proba)

    # Summarize metrics
    print("\nResults (higher ROC-AUC is better):")
    rows = []
    for k, v in metrics.items():
        rows.append((k, v["roc_auc"], v["accuracy"], v["f1"], v["precision"], v["recall"]))
    rows.sort(key=lambda x: x[1], reverse=True)
    for r in rows:
        print(f"{r[0]:<15} | AUC: {r[1]:.4f} | Acc: {r[2]:.4f} | F1: {r[3]:.4f} | P: {r[4]:.4f} | R: {r[5]:.4f}")

    # Pick best by ROC-AUC
    best_name = rows[0][0]
    if best_name == "blend_mean":
        best_artifact = {
            "type": "blend_mean",
            "base_models": list(fitted.keys()),
            "weights": [1.0] * len(fitted),
        }
    elif best_name == "stacking_lr":
        best_artifact = stack_pipe
    else:
        best_artifact = fitted[best_name]

    # Save artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = MODELS_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({k: {m: float(vv) for m, vv in metrics[k].items()} for k in metrics}, f, indent=2)

    model_path = MODELS_DIR / "best_model.pkl"
    if isinstance(best_artifact, (Pipeline,)):
        dump(best_artifact, model_path)
    else:
        # Save a lightweight descriptor for the simple blend
        with open(MODELS_DIR / "best_model_blend.json", "w", encoding="utf-8") as f:
            json.dump(best_artifact, f, indent=2)
    print(f"\nSaved metrics to {metrics_path}")
    print(f"Saved best model to {model_path if isinstance(best_artifact, Pipeline) else MODELS_DIR / 'best_model_blend.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Advanced ensemble/blending for heart disease prediction")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    main(seed=args.seed, test_size=args.test_size)
