from fastapi import APIRouter, HTTPException

from src.model.preprocessing import extract_features_from_items
from src.server.schemas import (
    EstimatedRange,
    PredictRequest,
    PredictResponse,
    ResolvedOrderItem,
)
from src.server.state import resolve_menu, state

router = APIRouter()


@router.post("/predict-prep-time", response_model=PredictResponse)
async def predict_prep_time(req: PredictRequest):
    expanded_indices: list[int] = []
    matched_items: list[ResolvedOrderItem] = []
    unknown_items: list[str] = []

    for item in req.items:
        ident: int | str = (
            item.menu_index
            if item.menu_index is not None
            else (item.menu_id or item.nama_menu or "").strip()
        )
        resolved = resolve_menu(ident)
        if resolved:
            menu_index, menu_id, nama_menu = resolved
            matched_items.append(
                ResolvedOrderItem(
                    menu_index=menu_index,
                    menu_id=menu_id,
                    nama_menu=nama_menu,
                    qty=item.qty,
                )
            )
            expanded_indices.extend([menu_index] * item.qty)
        else:
            unknown_items.append(str(ident))

    if not expanded_indices:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Tidak ada menu valid yang ditemukan dalam pesanan.",
                "unknown_items": unknown_items,
            },
        )

    X_input, _ = extract_features_from_items(
        expanded_indices,
        state["menu_df"],
        order_hour=req.order_hour,
        current_queue=req.current_queue,
    )
    model = state["model"]
    pred = max(1.0, float(model.predict(X_input)[0]))
    rounded = round(pred, 1)

    return PredictResponse(
        estimated_minutes=rounded,
        estimated_range=EstimatedRange(
            min=max(1, int(round(rounded - 2))),
            max=int(round(rounded + 2)),
        ),
        total_items=len(expanded_indices),
        matched_items=matched_items,
        unknown_items=unknown_items,
        model_used=type(model.named_steps["model"]).__name__,
    )
