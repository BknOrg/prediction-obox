import os

from fastapi import APIRouter

from src.server.state import state

router = APIRouter()


@router.get("/")
async def root():
    return {
        "service": "OrangeBox AI Service",
        "status": "ok",
        "docs": "/docs",
    }


@router.get("/health")
async def health():
    model = state["model"]
    return {
        "status": "healthy" if model is not None else "unready",
        "model_used": type(model.named_steps["model"]).__name__ if model is not None else None,
        "total_menus": len(state["menu_names"]),
        "gemini_configured": bool(
            os.getenv("GEMINI_API_KEY", "").strip()
            and os.getenv("GEMINI_API_KEY", "").strip() != "your_gemini_api_key_here"
        ),
    }
