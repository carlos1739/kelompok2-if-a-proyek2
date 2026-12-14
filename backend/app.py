"""FastAPI inference service for the Proyek 2 fruit classifier."""

from __future__ import annotations

import io
import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

IMAGE_SIZE = 224
TOP_K = 5
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(8 * 1024 * 1024)))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "20000000"))
MODEL_FILENAME = "efficientnetb0_finetune_terbaik.keras"
MODEL_NAME = "EfficientNetB0 fine-tuned"
VALIDATION_ACCURACY = 0.9873684048652649
CLASS_NAMES = (
    "Busuk Anggur",
    "Busuk Apel",
    "Busuk Bidara",
    "Busuk Delima",
    "Busuk Jambu biji",
    "Busuk Jeruk",
    "Busuk Pisang",
    "Busuk Stroberi",
    "Segar Anggur",
    "Segar Apel",
    "Segar Bidara",
    "Segar Delima",
    "Segar Jambu biji",
    "Segar Jeruk",
    "Segar Pisang",
    "Segar Stroberi",
)

_HERE = Path(__file__).resolve().parent
_MODEL_CANDIDATES = (
    _HERE / "models" / MODEL_FILENAME,
    _HERE.parent / "models" / MODEL_FILENAME,
)
MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(next((path for path in _MODEL_CANDIDATES if path.is_file()), _MODEL_CANDIDATES[0])),
    )
).expanduser()

_model: Any | None = None
_model_lock = threading.Lock()
_inference_lock = threading.Lock()


class ModelUnavailableError(RuntimeError):
    """Raised when the saved classifier cannot be loaded or does not match the API."""


def _load_model() -> Any:
    if not MODEL_PATH.is_file():
        raise ModelUnavailableError(
            f"Model belum tersedia. Letakkan {MODEL_FILENAME} di folder models/ "
            "atau atur MODEL_PATH."
        )

    try:
        import tensorflow as tf

        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    except (ImportError, OSError, TypeError, ValueError) as error:
        logger.exception("Gagal memuat model klasifikasi.")
        raise ModelUnavailableError("Model klasifikasi gagal dimuat.") from error

    input_shape = tuple(model.input_shape)
    output_shape = tuple(model.output_shape)
    if input_shape[-3:] != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ModelUnavailableError("Ukuran input model tidak sesuai dengan API.")
    if output_shape[-1] != len(CLASS_NAMES):
        raise ModelUnavailableError("Jumlah kelas model tidak sesuai dengan metadata API.")
    return model


def _get_model() -> Any:
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = _load_model()
    return _model


def _cors_origins() -> list[str]:
    configured = os.getenv("CORS_ORIGINS", "*").strip()
    if configured == "*":
        return ["*"]
    return [origin.strip() for origin in configured.split(",") if origin.strip()]


app = FastAPI(title="Fruit Freshness Prediction API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "Fruit Freshness Prediction API", "docs": "/docs"}


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if MODEL_PATH.is_file() else "model_missing",
        "model": MODEL_NAME,
        "model_loaded": _model is not None,
    }


@app.post("/api/predict")
def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran gambar melebihi batas unggahan.")
    if not contents:
        raise HTTPException(status_code=400, detail="File gambar kosong.")

    try:
        with Image.open(io.BytesIO(contents)) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Resolusi gambar terlalu besar untuk diproses.",
                )
            image = ImageOps.exif_transpose(source).convert("RGB")
            image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    except (Image.DecompressionBombError, OSError, UnidentifiedImageError) as error:
        raise HTTPException(
            status_code=400,
            detail="File tidak dapat dibaca sebagai gambar. Gunakan gambar JPG, PNG, atau WEBP.",
        ) from error

    # The notebook's input pipeline supplies RGB pixels scaled to 0-1.
    batch = np.asarray(image, dtype=np.float32)[np.newaxis, ...] / np.float32(255.0)

    try:
        model = _get_model()
    except ModelUnavailableError as error:
        logger.error("Model inference tidak tersedia: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error

    with _inference_lock:
        scores = np.asarray(model.predict(batch, verbose=0), dtype=np.float64)
    if scores.shape != (1, len(CLASS_NAMES)) or not np.isfinite(scores).all():
        logger.error("Output model memiliki bentuk atau nilai yang tidak valid: %s", scores.shape)
        raise HTTPException(status_code=503, detail="Output model tidak valid.")

    probabilities = scores[0]
    top_indices = np.argsort(probabilities)[::-1][:TOP_K]
    return {
        "model": MODEL_NAME,
        "validation_accuracy": VALIDATION_ACCURACY,
        "top_predictions": [
            {
                "class_name": CLASS_NAMES[int(index)],
                "confidence": float(probabilities[index]),
            }
            for index in top_indices
        ],
    }
