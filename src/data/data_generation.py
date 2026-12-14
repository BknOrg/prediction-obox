from pathlib import Path

import numpy as np
import pandas as pd

from src.data.config import (
    CLEAN_MENU_CSV,
    RANDOM_SEED,
    RAW_MENU_CSV,
    SYNTHETIC_ORDERS_CSV,
    SYNTHETIC_ORDERS_RAW_FORMAT_CSV,
)
from src.data.simulator import simulate_chronological_orders


def clean_menu_csv(raw_csv: str | Path, clean_csv: str | Path) -> pd.DataFrame:
    df = pd.read_csv(raw_csv, skiprows=3)

    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    df = df.rename(
        columns={
            "Kategori": "kategori",
            "Nama Menu": "nama_menu",
            "Harga Hot / Normal (Rp)": "harga_normal",
            "Harga Ice (Rp)": "harga_ice",
            "Waktu Persiapan (menit)": "waktu_persiapan",
            "Tipe Item": "tipe_item",
            "Metode Masak Utama": "metode_masak",
            "Stasiun / Alat Utama": "stasiun",
            "Kompleksitas (1-5)": "kompleksitas",
            "Perlu Pre-prep / Marinasi": "pre_prep",
            "Keterangan": "keterangan",
        }
    )

    df = df.dropna(subset=["kategori", "nama_menu", "waktu_persiapan"]).copy()

    for col in ["harga_normal", "harga_ice"]:
        cleaned = df[col].astype(str).str.replace(",", "", regex=False).str.strip()
        df[col] = pd.to_numeric(cleaned, errors="coerce")

    df["waktu_persiapan"] = df["waktu_persiapan"].astype(float)
    df["kompleksitas"] = df["kompleksitas"].astype(int)
    df["stasiun"] = df["stasiun"].fillna("-").astype(str).str.strip()
    df["pre_prep"] = df["pre_prep"].fillna("Tidak").astype(str).str.strip()
    df["tipe_item"] = df["tipe_item"].astype(str).str.strip()
    df["keterangan"] = df["keterangan"].fillna("").astype(str).str.strip()

    df = df.reset_index(drop=True)
    df.insert(0, "menu_id", [f"menu.{i}" for i in range(len(df))])
    df.insert(0, "menu_index", list(range(len(df))))

    clean_path = Path(clean_csv)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(clean_path, index=False)
    print(f"Berhasil membersihkan {len(df)} item menu ke {clean_path}")
    return df


def build_synthetic_dataset(
    raw_menu_csv: str | Path = RAW_MENU_CSV,
    clean_menu_out: str | Path = CLEAN_MENU_CSV,
    output_csv: str | Path = SYNTHETIC_ORDERS_CSV,
    raw_format_out: str | Path = SYNTHETIC_ORDERS_RAW_FORMAT_CSV,
    n_rows: int = 2000,
) -> pd.DataFrame:
    menu_df = clean_menu_csv(raw_menu_csv, clean_menu_out)
    rng = np.random.default_rng(RANDOM_SEED)

    raw_df, result_df = simulate_chronological_orders(menu_df, rng, n_rows=n_rows)

    raw_path = Path(raw_format_out)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(raw_path, index=False)

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(out_path, index=False)
    print(f"Berhasil membuat {len(raw_df)} baris format asli di {raw_path}")
    print(
        f"Berhasil membuat {len(result_df)} baris fitur latih di {out_path} "
        f"(rata-rata waktu: {result_df['actual_prep_time'].mean():.1f} menit, "
        f"min: {result_df['actual_prep_time'].min():.1f}, max: {result_df['actual_prep_time'].max():.1f})"
    )
    return result_df


if __name__ == "__main__":
    build_synthetic_dataset(n_rows=2000)