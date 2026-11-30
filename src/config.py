"""Project configuration, paths, and environment overrides."""

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _path_from_env(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    """Configuration shared by training and serving."""

    dataset_name: str = os.getenv("PROMPTSHIELD_DATASET", "deepset/prompt-injections")
    model_name: str = os.getenv("PROMPTSHIELD_MODEL_NAME", "microsoft/deberta-v3-small")
    model_dir: Path = _path_from_env(
        "PROMPTSHIELD_MODEL_DIR", PROJECT_ROOT / "artifacts" / "model"
    )
    onnx_dir: Path = _path_from_env(
        "PROMPTSHIELD_ONNX_DIR", PROJECT_ROOT / "artifacts" / "onnx"
    )
    asset_dir: Path = _path_from_env("PROMPTSHIELD_ASSET_DIR", PROJECT_ROOT / "assets")
    max_length: int = int(os.getenv("PROMPTSHIELD_MAX_LENGTH", "256"))
    batch_size: int = int(os.getenv("PROMPTSHIELD_BATCH_SIZE", "16"))
    epochs: int = int(os.getenv("PROMPTSHIELD_EPOCHS", "3"))
    learning_rate: float = float(os.getenv("PROMPTSHIELD_LEARNING_RATE", "2e-5"))
    weight_decay: float = float(os.getenv("PROMPTSHIELD_WEIGHT_DECAY", "0.01"))
    seed: int = int(os.getenv("PROMPTSHIELD_SEED", "42"))
    threshold: float = float(os.getenv("PROMPTSHIELD_THRESHOLD", "0.85"))
    onnx_intra_op_threads: int = int(os.getenv("PROMPTSHIELD_ONNX_THREADS", "1"))


settings = Settings()
