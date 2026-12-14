import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.server.health import router as health_router
from src.server.menus import router as menus_router
from src.server.parse_order import router as parse_order_router
from src.server.predict import router as predict_router
from src.server.state import load_artifacts


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="OrangeBox AI Service",
    description="REST API estimasi waktu penyiapan pesanan (ML) dan ekstraksi pesanan teks bebas (Gemini API).",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = [
    o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(menus_router)
app.include_router(predict_router)
app.include_router(parse_order_router)
