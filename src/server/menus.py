from fastapi import APIRouter, Query

from src.server.state import state

router = APIRouter()


@router.get("/menus")
async def list_menus(
    kategori: str | None = Query(default=None, description="Filter berdasarkan kategori menu"),
    search: str | None = Query(default=None, description="Cari berdasarkan nama menu"),
):
    df = state["menu_df"].copy()
    if kategori:
        df = df[df["kategori"].str.lower() == kategori.lower().strip()]
    if search:
        df = df[df["nama_menu"].str.contains(search.strip(), case=False, na=False)]
    cols = [
        "menu_index",
        "menu_id",
        "kategori",
        "nama_menu",
        "tipe_item",
        "stasiun",
        "metode_masak",
        "waktu_persiapan",
    ]
    return {"total": len(df), "menus": df[cols].to_dict(orient="records")}
