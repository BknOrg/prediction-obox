import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.data.config import PROJECT_ROOT, RANDOM_SEED, SYNTHETIC_ORDERS_CSV
from src.model.preprocessing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_preprocessor,
    filter_target_outliers_iqr,
)

MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "prep_time_model.joblib"
COMPARISON_PATH = MODELS_DIR / "model_comparison.json"


def get_candidate_models() -> dict[str, object]:
    return {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=3,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=RANDOM_SEED,
        ),
    }


def train_and_evaluate(dataset_csv: str | Path = SYNTHETIC_ORDERS_CSV) -> dict:
    df = pd.read_csv(dataset_csv)
    df = df.dropna(subset=[TARGET_COLUMN]).copy()

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=RANDOM_SEED
    )

    train_clean, outlier_stats = filter_target_outliers_iqr(train_df)

    X_train = train_clean[FEATURE_COLUMNS]
    y_train = train_clean[TARGET_COLUMN]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    results = []
    trained_pipelines = {}

    for name, estimator in get_candidate_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        cv_mae = float(-np.mean(cv_scores))

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        test_mae = float(mean_absolute_error(y_test, y_pred))
        test_rmse = float(root_mean_squared_error(y_test, y_pred))
        test_r2 = float(r2_score(y_test, y_pred))

        results.append(
            {
                "model": name,
                "cv_mae": round(cv_mae, 3),
                "test_mae": round(test_mae, 3),
                "test_rmse": round(test_rmse, 3),
                "test_r2": round(test_r2, 4),
            }
        )
        trained_pipelines[name] = pipeline

    results.sort(key=lambda r: float(r["test_mae"]))
    best_result = results[0]
    best_model_name = str(best_result["model"])
    best_pipeline = trained_pipelines[best_model_name]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    summary = {
        "dataset": str(dataset_csv),
        "total_rows": len(df),
        "train_rows_after_outlier_filter": len(train_clean),
        "test_rows": len(test_df),
        "outlier_filter": outlier_stats,
        "features": FEATURE_COLUMNS,
        "best_model": best_model_name,
        "comparison": results,
    }
    COMPARISON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Ringkasan Preprocessing ===")
    print(
        f"Total data: {len(df)} | Train: {len(train_df)} -> {len(train_clean)} "
        f"(outlier dihapus: {outlier_stats['removed']}, batas: {outlier_stats['lower_bound']}-{outlier_stats['upper_bound']} menit) "
        f"| Test: {len(test_df)}"
    )

    print("\n=== Perbandingan Model (diurutkan dari Test MAE terendah) ===")
    print("| Model | CV MAE (menit) | Test MAE (menit) | Test RMSE (menit) | Test R2 |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| {r['model']} | {r['cv_mae']:.3f} | {r['test_mae']:.3f} | "
            f"{r['test_rmse']:.3f} | {r['test_r2']:.4f} |"
        )

    print(f"\nModel terbaik: {best_model_name} (Test MAE = {best_result['test_mae']:.3f} menit)")
    print(f"Artefak model disimpan ke: {BEST_MODEL_PATH}")
    print(f"Laporan evaluasi disimpan ke: {COMPARISON_PATH}")
    return summary


if __name__ == "__main__":
    train_and_evaluate()
