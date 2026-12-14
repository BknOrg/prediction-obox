from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.data.config import (
    COMPLEXITY_PENALTY_MINUTES,
    DAILY_VOLUME_MULTIPLIER,
    HOURLY_WEIGHTS_BY_DAY,
    NOISE_STD_MINUTES,
    OPERATING_HOURS,
    PREPREP_PENALTY_MINUTES,
    QUEUE_DELAY_PER_ORDER,
    TOTAL_TABLES,
)
from src.model.preprocessing import compute_order_features

BULAN_ID = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}


def _format_tanggal_id(dt: datetime) -> str:
    return f"{dt.day} {BULAN_ID[dt.month]} {dt.year}"


def _format_jam_titik(dt: datetime) -> str:
    return dt.strftime("%H.%M")


def _sample_order_items(
    menu_subset: pd.DataFrame, rng: np.random.Generator, max_distinct: int = 4
) -> tuple[pd.DataFrame, str]:
    n_distinct = int(rng.integers(1, min(max_distinct, len(menu_subset)) + 1))
    chosen_indices = rng.choice(len(menu_subset), size=n_distinct, replace=False)

    expanded_rows = []
    pesanan_parts = []
    for idx in chosen_indices:
        row = menu_subset.iloc[int(idx)]
        qty = int(rng.choice([1, 2, 3], p=[0.65, 0.25, 0.10]))
        pesanan_parts.append(f"{row['nama_menu']} ({qty})")
        for _ in range(qty):
            expanded_rows.append(row)

    return pd.DataFrame(expanded_rows), ", ".join(pesanan_parts)


def simulate_chronological_orders(
    menu_df: pd.DataFrame,
    rng: np.random.Generator,
    n_rows: int = 2000,
    start_date: str = "2026-11-01",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    makanan_df = menu_df[menu_df["tipe_item"].isin(["Makanan", "Paket"])].reset_index(drop=True)
    minuman_df = menu_df[menu_df["tipe_item"] == "Minuman"].reset_index(drop=True)

    hours = np.array(OPERATING_HOURS)
    base_date = datetime.strptime(start_date, "%Y-%m-%d")
    base_orders_per_day = max(35, int(np.ceil(n_rows / 40)))

    feature_rows: list[dict] = []
    log_rows: list[dict] = []

    order_counter = 1
    day_offset = 0

    while len(feature_rows) < n_rows:
        current_day = base_date + timedelta(days=day_offset)
        day_offset += 1
        weekday = current_day.weekday()

        raw_weights = np.array(HOURLY_WEIGHTS_BY_DAY[weekday], dtype=float)
        weights = raw_weights / raw_weights.sum()

        scaled_daily = int(round(base_orders_per_day * DAILY_VOLUME_MULTIPLIER[weekday]))
        n_visits = int(rng.integers(max(20, scaled_daily - 8), scaled_daily + 10))
        visit_hours = rng.choice(hours, size=n_visits, p=weights)
        visit_minutes = rng.integers(0, 60, size=n_visits)
        arrivals = sorted(
            current_day.replace(hour=int(h), minute=int(m), second=0)
            for h, m in zip(visit_hours, visit_minutes)
        )

        active_end_times: list[datetime] = []

        for arrival_dt in arrivals:
            if len(feature_rows) >= n_rows:
                break

            table_no = f"Meja {int(rng.integers(1, TOTAL_TABLES + 1))}"

            visit_mode = str(rng.choice(["split_food_drink", "combined", "drink_only"], p=[0.45, 0.35, 0.20]))

            if visit_mode == "split_food_drink":
                tickets = [
                    ("Makanan", _sample_order_items(makanan_df, rng, max_distinct=3)),
                    ("Minuman", _sample_order_items(minuman_df, rng, max_distinct=3)),
                ]
            elif visit_mode == "combined":
                tickets = [("Campuran", _sample_order_items(menu_df, rng, max_distinct=4))]
            else:
                tickets = [("Minuman", _sample_order_items(minuman_df, rng, max_distinct=3))]

            for ticket_type, (expanded_df, pesanan_str) in tickets:
                if len(feature_rows) >= n_rows:
                    break

                active_end_times = [t for t in active_end_times if t > arrival_dt]
                current_queue = len(active_end_times)

                features = compute_order_features(
                    expanded_df,
                    order_hour=arrival_dt.hour,
                    current_queue=current_queue,
                )

                base_parallel_time = features["max_station_time"]
                complexity_penalty = (
                    max(0, features["high_complexity_count"] - 1) * COMPLEXITY_PENALTY_MINUTES
                )
                preprep_penalty = features["preprep_count"] * PREPREP_PENALTY_MINUTES
                queue_penalty = current_queue * QUEUE_DELAY_PER_ORDER
                noise = float(rng.normal(0, NOISE_STD_MINUTES))

                actual_prep_time = max(
                    1.0,
                    round(
                        base_parallel_time
                        + complexity_penalty
                        + preprep_penalty
                        + queue_penalty
                        + noise,
                        1,
                    ),
                )

                finish_dt = arrival_dt + timedelta(minutes=actual_prep_time)
                active_end_times.append(finish_dt)

                no_pesanan = f"Pesanan {order_counter}"
                order_counter += 1

                tanggal_str = _format_tanggal_id(arrival_dt)
                jam_masuk_str = _format_jam_titik(arrival_dt)
                jam_keluar_str = _format_jam_titik(finish_dt)

                log_rows.append(
                    {
                        "No. Pesanan": no_pesanan,
                        "No. Meja": table_no,
                        "Tipe Tiket": ticket_type,
                        "Tanggal": tanggal_str,
                        "Pesanan": pesanan_str,
                        "Jam Pesanan Masuk": jam_masuk_str,
                        "Jam Pesanan Keluar": jam_keluar_str,
                        "Durasi (menit)": actual_prep_time,
                        "Antrean Aktif": current_queue,
                        "data_source": "synthetic",
                    }
                )

                feature_rows.append(
                    {
                        "No. Pesanan": no_pesanan,
                        "No. Meja": table_no,
                        "Tanggal": tanggal_str,
                        "Pesanan": pesanan_str,
                        "Jam Pesanan Masuk": jam_masuk_str,
                        "Jam Pesanan Keluar": jam_keluar_str,
                        **features,
                        "actual_prep_time": actual_prep_time,
                        "data_source": "synthetic",
                    }
                )

    return pd.DataFrame(log_rows), pd.DataFrame(feature_rows)
