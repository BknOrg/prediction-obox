from pydantic import BaseModel, Field, model_validator


class OrderItemInput(BaseModel):
    menu_index: int | None = Field(
        default=None,
        ge=0,
        description="Index menu 0-based (contoh: 5 untuk Tahu Crispy)",
    )
    menu_id: str | None = Field(
        default=None,
        description="ID menu sesuai daftar OrangeBox (contoh: 'menu.5' untuk Tahu Crispy)",
    )
    nama_menu: str | None = Field(
        default=None,
        description="Nama menu opsional jika tidak memakai menu_index / menu_id",
    )
    qty: int = Field(1, ge=1, le=50, description="Jumlah porsi menu")

    @model_validator(mode="after")
    def check_menu_identifier(self):
        has_index = self.menu_index is not None
        has_id = bool(self.menu_id and self.menu_id.strip())
        has_name = bool(self.nama_menu and self.nama_menu.strip())
        if not (has_index or has_id or has_name):
            raise ValueError(
                "Isi minimal salah satu: 'menu_index' (mis. 5), 'menu_id' (mis. 'menu.5'), atau 'nama_menu'."
            )
        return self


class ResolvedOrderItem(BaseModel):
    menu_index: int
    menu_id: str
    nama_menu: str
    qty: int


class PredictRequest(BaseModel):
    items: list[OrderItemInput] = Field(..., min_length=1, description="Daftar item pesanan")
    order_hour: int = Field(..., ge=0, le=23, description="Jam pesanan masuk (0-23)")
    current_queue: int = Field(0, ge=0, le=100, description="Jumlah pesanan aktif di antrean dapur")


class EstimatedRange(BaseModel):
    min: int
    max: int


class PredictResponse(BaseModel):
    estimated_minutes: float
    estimated_range: EstimatedRange
    total_items: int
    matched_items: list[ResolvedOrderItem]
    unknown_items: list[str]
    model_used: str


class ParseOrderRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=500, description="Catatan teks bebas dari waiter")


class ParseOrderResponse(BaseModel):
    table_number: int | None
    items: list[ResolvedOrderItem]
    unmatched_text: list[str]
    source: str
    fallback_reason: str | None = None
