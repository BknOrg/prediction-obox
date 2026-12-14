import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import httpx2
    import marimo as mo
    import pandas as pd

    BASE_URL = "http://127.0.0.1:8000"

    def call_api(method: str, path: str, **kwargs):
        try:
            resp = httpx2.request(method, f"{BASE_URL}{path}", timeout=15.0, **kwargs)
            print(f"{method} {path} -> status: {resp.status_code}")
            return resp.json()
        except httpx2.ConnectError:
            print("Server FastAPI belum berjalan. Jalankan `uv run server` di terminal terlebih dahulu.")
            return None

    return call_api, mo, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Uji Semua Endpoint FastAPI (OrangeBox AI Service)

    Pastikan server berjalan terlebih dahulu di terminal dengan perintah:
    ```bash
    uv run server
    ```
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. `GET /` — Root
    """)
    return


@app.cell
def _(call_api):
    call_api("GET", "/")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. `GET /health` — Health Check
    """)
    return


@app.cell
def _(call_api):
    call_api("GET", "/health")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. `GET /menus` — Daftar Menu (Semua & Filter)
    """)
    return


@app.cell
def _(call_api, pd):
    _res = call_api("GET", "/menus")
    menu_df = pd.DataFrame(_res["menus"]) if _res else pd.DataFrame()
    if not menu_df.empty:
        pd.set_option("display.max_rows", 150)
    menu_df
    return


@app.cell
def _(call_api):
    # Contoh filter berdasarkan parameter query `search` dan/atau `kategori`
    call_api("GET", "/menus", params={"search": "nasi"})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. `POST /predict-prep-time` — Prediksi Waktu Penyiapan
    """)
    return


@app.cell
def _(call_api):
    call_api(
        "POST",
        "/predict-prep-time",
        json={
            "items": [
                {"menu_index": 9, "qty": 2},
                {"menu_index": 15, "qty": 5},
                {"menu_index": 26, "qty": 1},
                {"menu_index": 141, "qty": 2},
            ],
            "order_hour": 11,
            "current_queue": 1,
        },
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. `POST /parse-order` — Ekstraksi Pesanan Teks Bebas
    """)
    return


@app.cell
def _(call_api):
    call_api(
        "POST",
        "/parse-order",
        json={
            "text": "Meja 4 pesan 2 nasgor telor, 1 tahu krispi, dan 2 es teh manis",
        },
    )
    return


if __name__ == "__main__":
    app.run()
