from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from ultralytics import YOLO

# Root directory of the repository (independent of current working directory)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Canonical vehicle classes from the CRISP-DM training dataset
VEHICLE_CLASSES: list[str] = ["bus", "car", "motorcycle", "truck"]

# Static research & validation metadata synchronized with
# Project_FGD_Deteksi_Dan_Tracking_Kendaraan.ipynb (CRISP-DM Phase 3, 4 & 5)
MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "YOLOv12n (GA-Optimized)": {
        "key": "yolov12",
        "weights_filename": "best_v12.pt",
        "weights_path": PROJECT_ROOT / "best_v12.pt",
        "architecture": "YOLOv12n (Attention-Centric)",
        "layers": 159,
        "parameters": 2_557_508,
        "params_m": 2.56,
        "gflops": 6.3,
        "default_imgsz": 480,
        "ga_hyperparameters": {
            "lr0": 0.0063,
            "batch": 8,
            "imgsz": 480,
            "epochs": 50,
            "population": 4,
            "generations": 2,
        },
        "validation_metrics": {
            "mAP50": 0.8437,
            "mAP50-95": 0.6967,
            "Precision": 0.9087,
            "Recall": 0.7196,
        },
        "per_class_map50": {
            "bus": 0.995,
            "car": 0.937,
            "motorcycle": 0.932,
            "truck": 0.511,
        },
        "strength_summary": (
            "Presisi 90.9% (minim salah deteksi), parameter 15% lebih ramping "
            "(2.56M params, 6.3 GFLOPs, resolusi 480px)."
        ),
    },
    "YOLOv8n (GA-Optimized)": {
        "key": "yolov8",
        "weights_filename": "best_v8.pt",
        "weights_path": PROJECT_ROOT / "best_v8.pt",
        "architecture": "YOLOv8n (CNN Anchor-Free)",
        "layers": 72,
        "parameters": 3_006_428,
        "params_m": 3.01,
        "gflops": 8.1,
        "default_imgsz": 640,
        "ga_hyperparameters": {
            "lr0": 0.0060,
            "batch": 16,
            "imgsz": 640,
            "epochs": 50,
            "population": 4,
            "generations": 2,
        },
        "validation_metrics": {
            "mAP50": 0.8698,
            "mAP50-95": 0.6961,
            "Precision": 0.8183,
            "Recall": 0.8050,
        },
        "per_class_map50": {
            "bus": 0.995,
            "car": 0.928,
            "motorcycle": 0.950,
            "truck": 0.606,
        },
        "strength_summary": (
            "Recall 80.5% & mAP50 87.0%, menangkap lebih banyak objek kecil atau jauh "
            "pada resolusi 640px."
        ),
    },
}

# Backward-compatible aliases (e.g. legacy names or filenames)
_MODEL_ALIASES: dict[str, str] = {
    "YOLOv12n (GA-Optimized)": "YOLOv12n (GA-Optimized)",
    "YOLO v12 Final": "YOLOv12n (GA-Optimized)",
    "yolov12": "YOLOv12n (GA-Optimized)",
    "best_v12.pt": "YOLOv12n (GA-Optimized)",
    "YOLOv8n (GA-Optimized)": "YOLOv8n (GA-Optimized)",
    "YOLO v8 Final": "YOLOv8n (GA-Optimized)",
    "yolov8": "YOLOv8n (GA-Optimized)",
    "best_v8.pt": "YOLOv8n (GA-Optimized)",
}

# Summary of CRISP-DM Phase 2–4 experimentation from the reference notebook
CRISP_DM_METHODOLOGY: dict[str, Any] = {
    "dataset": {
        "split_strategy": "Stratified Train-Validation Split (80% : 20%)",
        "train_images": 128,
        "val_images": 32,
        "augmented_images_generated": 768,
        "classes": VEHICLE_CLASSES,
    },
    "denoising_autoencoder": {
        "architecture": "2D Convolutional Encoder-Decoder (32 -> 16 -> 16 -> 32 filters, 128x128 RGB)",
        "noise_factor": 0.4,
        "epochs": 15,
        "batch_size": 32,
        "initial_val_loss": 0.0795,
        "final_val_loss": 0.0207,
    },
    "augmentations": [
        "RandomBrightnessContrast (limit=0.3)",
        "HueSaturationValue (hue=10, sat=15, val=15)",
        "HorizontalFlip",
        "MotionBlur",
        "GaussNoise",
        "Affine (scale 0.9-1.1, rotate -10°..10°, shear -5°..5°)",
    ],
    "genetic_algorithm": {
        "library": "DEAP",
        "search_space": {
            "lr0": "[0.001, 0.01]",
            "batch": "{8, 16}",
            "imgsz": "{480, 640}",
        },
        "population_size": 4,
        "generations": 2,
        "proxy_epochs": 12,
        "selection": "Tournament Selection (tournsize=2)",
        "crossover": "One-Point Crossover (cxOnePoint)",
        "mutation": "Gaussian Mutation (indpb=0.3)",
        "fitness_metric": "Validation mAP50",
    },
}

_MODEL_CACHE: dict[str, YOLO] = {}
_HISTORY_CACHE: dict[str, pd.DataFrame] = {}
_CACHE_LOCK = threading.Lock()


def resolve_model_name(choice_or_path: str) -> str:
    """Normalize a UI model label, short key, or filename to its canonical registry key."""
    cleaned = str(choice_or_path).strip()
    if cleaned in _MODEL_ALIASES:
        return _MODEL_ALIASES[cleaned]
    basename = Path(cleaned).name
    if basename in _MODEL_ALIASES:
        return _MODEL_ALIASES[basename]
    raise KeyError(
        f"Unknown model identifier '{choice_or_path}'. "
        f"Available models: {list(MODEL_REGISTRY.keys())}"
    )


def resolve_model_path(choice_or_path: str | Path) -> Path:
    """Resolve model weights path reliably relative to repository root."""
    p = Path(choice_or_path)
    if p.is_Absolute() if hasattr(p, "is_Absolute") else p.is_absolute():
        if p.exists():
            return p
    try:
        canonical = resolve_model_name(str(choice_or_path))
        weights_path = MODEL_REGISTRY[canonical]["weights_path"]
    except KeyError:
        weights_path = PROJECT_ROOT / p.name

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model weights file not found at '{weights_path}'. "
            f"Ensure 'best_v12.pt' and 'best_v8.pt' exist in {PROJECT_ROOT}."
        )
    return weights_path


def load_model(choice_or_path: str | Path) -> YOLO:
    """Load and cache a YOLO model instance in memory (thread-safe singleton per weights file)."""
    weights_path = resolve_model_path(choice_or_path)
    cache_key = str(weights_path.resolve())

    with _CACHE_LOCK:
        if cache_key not in _MODEL_CACHE:
            model = YOLO(str(weights_path))
            # Perform a lightweight warmup pass so first-frame inference timing isn't skewed
            try:
                import numpy as np

                canonical = resolve_model_name(str(choice_or_path))
                imgsz = int(MODEL_REGISTRY[canonical].get("default_imgsz", 640))
                model.predict(np.zeros((imgsz, imgsz, 3), dtype=np.uint8), imgsz=imgsz, verbose=False)
            except Exception:
                pass
            _MODEL_CACHE[cache_key] = model
        return _MODEL_CACHE[cache_key]


def get_model_info(choice_or_path: str) -> dict[str, Any]:
    """Return static research & validation metadata for the selected model."""
    canonical = resolve_model_name(choice_or_path)
    return MODEL_REGISTRY[canonical]


def get_benchmark_comparison_df() -> pd.DataFrame:
    """Return validation benchmark comparison table (Notebook Cell 42)."""
    v12 = MODEL_REGISTRY["YOLOv12n (GA-Optimized)"]["validation_metrics"]
    v8 = MODEL_REGISTRY["YOLOv8n (GA-Optimized)"]["validation_metrics"]
    metrics = ["mAP50", "mAP50-95", "Precision", "Recall"]
    return pd.DataFrame(
        {
            "Metric": metrics,
            "YOLOv12n (GA)": [v12[m] for m in metrics],
            "YOLOv8n (GA)": [v8[m] for m in metrics],
            "Delta (v12 - v8)": [round(v12[m] - v8[m], 4) for m in metrics],
        }
    )


def get_checkpoint_training_history(choice_or_path: str) -> pd.DataFrame:
    """Extract per-epoch training & validation history embedded inside the .pt checkpoint."""
    canonical = resolve_model_name(choice_or_path)
    if canonical in _HISTORY_CACHE:
        return _HISTORY_CACHE[canonical].copy()

    weights_path = MODEL_REGISTRY[canonical]["weights_path"]
    if not weights_path.exists():
        return pd.DataFrame()

    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    train_results = ckpt.get("train_results")
    if isinstance(train_results, dict) and train_results:
        df = pd.DataFrame(train_results)
        _HISTORY_CACHE[canonical] = df
        return df.copy()

    return pd.DataFrame()
