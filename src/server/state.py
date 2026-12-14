import difflib
from typing import Any

import joblib
import pandas as pd

from src.data.config import CLEAN_MENU_CSV, PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "models" / "prep_time_model.joblib"

MENU_ALIASES = {
    "nasgor telur": "Nasi Goreng Telur",
    "nasgor telor": "Nasi Goreng Telur",
    "nasgor ayam": "Nasi Goreng Ayam",
    "nasgor spesial": "Nasi Goreng Spesial",
    "nasgor hijau": "Nasi Goreng Hijau",
    "es teh": "Teh Manis/Tawar",
    "es teh manis": "Teh Manis/Tawar",
    "teh manis": "Teh Manis/Tawar",
    "tahu krispi": "Tahu Crispy",
    "jamur krispi": "Jamur Crispy",
    "kentang goreng": "French Fries",
    "ayam geprek": "Nasi Ayam Geprek",
    "katsu": "Nasi Chicken Katsu",
}

state: dict[str, Any] = {
    "model": None,
    "menu_df": None,
    "index_to_info": {},
    "id_to_name": {},
    "name_to_id": {},
    "menu_lookup": {},
    "menu_names": [],
}


def load_artifacts() -> None:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"File model tidak ditemukan di {MODEL_PATH}")
    if not CLEAN_MENU_CSV.exists():
        raise RuntimeError(f"File menu tidak ditemukan di {CLEAN_MENU_CSV}")

    menu_df = pd.read_csv(CLEAN_MENU_CSV).reset_index(drop=True)
    if "menu_index" not in menu_df.columns:
        menu_df.insert(0, "menu_index", list(range(len(menu_df))))
    if "menu_id" not in menu_df.columns:
        menu_df.insert(1, "menu_id", [f"menu.{i}" for i in range(len(menu_df))])

    state["model"] = joblib.load(MODEL_PATH)
    state["menu_df"] = menu_df
    state["menu_names"] = menu_df["nama_menu"].astype(str).tolist()
    state["index_to_info"] = {
        int(row["menu_index"]): (
            int(row["menu_index"]),
            str(row["menu_id"]).strip(),
            str(row["nama_menu"]).strip(),
        )
        for _, row in menu_df.iterrows()
    }
    state["id_to_name"] = {
        str(row["menu_id"]).lower().strip(): (
            int(row["menu_index"]),
            str(row["menu_id"]).strip(),
            str(row["nama_menu"]).strip(),
        )
        for _, row in menu_df.iterrows()
    }
    state["name_to_id"] = {
        str(row["nama_menu"]).lower().strip(): (
            int(row["menu_index"]),
            str(row["menu_id"]).strip(),
            str(row["nama_menu"]).strip(),
        )
        for _, row in menu_df.iterrows()
    }
    state["menu_lookup"] = {
        name.lower().strip(): name for name in state["menu_names"]
    }


def resolve_menu(identifier: str | int) -> tuple[int, str, str] | None:
    if isinstance(identifier, int):
        return state["index_to_info"].get(identifier)

    key = str(identifier).lower().strip()
    if key.isdigit():
        return state["index_to_info"].get(int(key))
    if key in state["id_to_name"]:
        return state["id_to_name"][key]
    if key in state["name_to_id"]:
        return state["name_to_id"][key]
    if key in MENU_ALIASES and MENU_ALIASES[key].lower() in state["name_to_id"]:
        return state["name_to_id"][MENU_ALIASES[key].lower()]
    matches = difflib.get_close_matches(key, state["name_to_id"].keys(), n=1, cutoff=0.78)
    if matches:
        return state["name_to_id"][matches[0]]
    return None
