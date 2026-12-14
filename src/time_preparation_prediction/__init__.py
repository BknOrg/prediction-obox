import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _ensure_project_root() -> None:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))


def run_data_generation() -> None:
    _ensure_project_root()
    from src.data.data_generation import build_synthetic_dataset

    build_synthetic_dataset(n_rows=2000)


def run_train() -> None:
    _ensure_project_root()
    from src.model.train import train_and_evaluate

    train_and_evaluate()


def run_server() -> None:
    _ensure_project_root()
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    reload_enabled = os.getenv("RELOAD", "true").lower() == "true"

    uvicorn.run(
        "src.server.main:app",
        host=host,
        port=port,
        reload=reload_enabled,
    )
