from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.config import PEAK_HOURS

NUMERIC_FEATURES = [
    "total_items",
    "n_makanan",
    "n_minuman",
    "n_paket",
    "sum_base_time",
    "max_base_time",
    "max_station_time",
    "avg_complexity",
    "max_complexity",
    "high_complexity_count",
    "unique_stations",
    "preprep_count",
    "n_stasiun_fryer",
    "n_stasiun_kompor",
    "n_stasiun_panggangan",
    "n_stasiun_bar",
    "n_stasiun_blender",
    "n_stasiun_mesin_kopi",
    "n_stasiun_beberapa",
    "n_metode_goreng",
    "n_metode_tumis",
    "n_metode_bakar",
    "n_metode_rebus",
    "n_metode_espresso",
    "n_metode_blender",
    "n_metode_seduh",
    "n_metode_campur",
    "order_hour",
    "current_queue",
]

BINARY_FEATURES = [
    "has_preprep",
    "is_peak_hour",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + BINARY_FEATURES
TARGET_COLUMN = "actual_prep_time"


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("bin", binary_pipeline, BINARY_FEATURES),
        ]
    )


def filter_target_outliers_iqr(
    df: pd.DataFrame, target_col: str = TARGET_COLUMN, factor: float = 1.5
) -> tuple[pd.DataFrame, dict]:
    q1 = float(df[target_col].quantile(0.25))
    q3 = float(df[target_col].quantile(0.75))
    iqr = q3 - q1
    lower = max(1.0, q1 - factor * iqr)
    upper = q3 + factor * iqr

    filtered = df[(df[target_col] >= lower) & (df[target_col] <= upper)].copy()
    stats = {
        "rows_before": len(df),
        "rows_after": len(filtered),
        "removed": len(df) - len(filtered),
        "lower_bound": round(lower, 2),
        "upper_bound": round(upper, 2),
    }
    return filtered, stats


def compute_order_features(
    sampled_df: pd.DataFrame,
    order_hour: int,
    current_queue: int,
) -> dict:
    stasiun = sampled_df["stasiun"].astype(str)
    metode = sampled_df["metode_masak"].astype(str)
    preprep_count = int((sampled_df["pre_prep"] == "Ya").sum())
    station_times = sampled_df.groupby("stasiun")["waktu_persiapan"].sum()

    return {
        "total_items": len(sampled_df),
        "n_makanan": int((sampled_df["tipe_item"] == "Makanan").sum()),
        "n_minuman": int((sampled_df["tipe_item"] == "Minuman").sum()),
        "n_paket": int((sampled_df["tipe_item"] == "Paket").sum()),
        "sum_base_time": float(sampled_df["waktu_persiapan"].sum()),
        "max_base_time": float(sampled_df["waktu_persiapan"].max()),
        "max_station_time": float(station_times.max()),
        "avg_complexity": round(float(sampled_df["kompleksitas"].mean()), 2),
        "max_complexity": int(sampled_df["kompleksitas"].max()),
        "high_complexity_count": int((sampled_df["kompleksitas"] >= 3).sum()),
        "unique_stations": int(sampled_df["stasiun"].nunique()),
        "preprep_count": preprep_count,
        "n_stasiun_fryer": int((stasiun == "Fryer").sum()),
        "n_stasiun_kompor": int((stasiun == "Kompor").sum()),
        "n_stasiun_panggangan": int((stasiun == "Panggangan").sum()),
        "n_stasiun_bar": int((stasiun == "Bar").sum()),
        "n_stasiun_blender": int((stasiun == "Blender").sum()),
        "n_stasiun_mesin_kopi": int((stasiun == "Mesin Kopi").sum()),
        "n_stasiun_beberapa": int((stasiun == "Beberapa").sum()),
        "n_metode_goreng": int((metode == "Goreng").sum()),
        "n_metode_tumis": int((metode == "Tumis").sum()),
        "n_metode_bakar": int((metode == "Bakar/Panggang").sum()),
        "n_metode_rebus": int((metode == "Rebus").sum()),
        "n_metode_espresso": int((metode == "Espresso").sum()),
        "n_metode_blender": int((metode == "Blender").sum()),
        "n_metode_seduh": int((metode == "Seduh").sum()),
        "n_metode_campur": int(metode.isin(["Campur", "Campuran"]).sum()),
        "order_hour": int(order_hour),
        "current_queue": int(current_queue),
        "has_preprep": int(preprep_count > 0),
        "is_peak_hour": int(int(order_hour) in PEAK_HOURS),
    }


def extract_features_from_items(
    item_identifiers: list[str | int],
    menu_df: pd.DataFrame,
    order_hour: int,
    current_queue: int,
) -> tuple[pd.DataFrame, list[str | int]]:
    name_lookup = menu_df.set_index(menu_df["nama_menu"].str.lower().str.strip())
    id_lookup = (
        menu_df.set_index(menu_df["menu_id"].str.lower().str.strip())
        if "menu_id" in menu_df.columns
        else None
    )
    matched_rows = []
    unknown_items = []

    for ident in item_identifiers:
        row = None
        if isinstance(ident, int) and 0 <= ident < len(menu_df):
            row = menu_df.iloc[ident]
        else:
            key = str(ident).lower().strip()
            if key.isdigit() and 0 <= int(key) < len(menu_df):
                row = menu_df.iloc[int(key)]
            elif id_lookup is not None and key in id_lookup.index:
                row = id_lookup.loc[key]
            elif key in name_lookup.index:
                row = name_lookup.loc[key]

        if row is not None:
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            matched_rows.append(row)
        else:
            unknown_items.append(ident)

    if not matched_rows:
        raise ValueError(f"Tidak ada menu valid yang ditemukan: {unknown_items}")

    matched_df = pd.DataFrame(matched_rows)
    features = compute_order_features(matched_df, order_hour, current_queue)
    return pd.DataFrame([features])[FEATURE_COLUMNS], unknown_items
