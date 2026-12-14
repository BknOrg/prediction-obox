from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_MENU_CSV = PROJECT_ROOT / "data" / "raw" / "MenuOboxFinal_Updated - Menu.csv"
CLEAN_MENU_CSV = PROJECT_ROOT / "data" / "processed" / "menu_clean.csv"
SYNTHETIC_ORDERS_CSV = PROJECT_ROOT / "data" / "processed" / "synthetic_orders.csv"
SYNTHETIC_ORDERS_RAW_FORMAT_CSV = (
    PROJECT_ROOT / "data" / "processed" / "synthetic_orders_raw_format.csv"
)

OPERATING_HOURS = list(range(11, 23))
PEAK_HOURS = [18, 19, 20, 21, 22]

HOURLY_WEIGHTS_BY_DAY: dict[int, list[int]] = {
    0: [20, 32, 42, 48, 52, 58, 62, 72, 82, 90, 88, 82],
    1: [20, 26, 30, 38, 42, 52, 60, 72, 82, 90, 86, 78],
    2: [18, 24, 30, 40, 52, 60, 65, 78, 86, 90, 92, 88],
    3: [18, 25, 32, 42, 46, 54, 62, 74, 84, 92, 95, 82],
    4: [18, 26, 34, 42, 46, 54, 62, 76, 86, 92, 96, 86],
    5: [40, 44, 46, 46, 48, 58, 66, 80, 92, 98, 100, 92],
    6: [30, 34, 38, 42, 45, 55, 64, 76, 88, 95, 98, 88],
}

DAILY_VOLUME_MULTIPLIER: dict[int, float] = {
    0: 0.90,
    1: 0.90,
    2: 0.95,
    3: 0.95,
    4: 1.05,
    5: 1.25,
    6: 1.15,
}

TOTAL_TABLES = 15
QUEUE_DELAY_PER_ORDER = 1.5
COMPLEXITY_PENALTY_MINUTES = 2.5
PREPREP_PENALTY_MINUTES = 1.0
NOISE_STD_MINUTES = 2.0
RANDOM_SEED = 42