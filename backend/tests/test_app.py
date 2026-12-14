import io
import unittest
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException
from PIL import Image
from starlette.datastructures import UploadFile

from backend import app as api


def make_upload(color: tuple[int, int, int] = (127, 64, 255)) -> UploadFile:
    image = Image.new("RGB", (32, 24), color)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    stream.seek(0)
    return UploadFile(filename="sample.png", file=stream)


class FakeModel:
    def __init__(self) -> None:
        self.batch: np.ndarray | None = None

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        if verbose != 0:
            raise AssertionError("Prediction should run without Keras progress output.")
        self.batch = batch
        scores = np.zeros((1, len(api.CLASS_NAMES)), dtype=np.float32)
        scores[0, 9] = 0.97
        scores[0, 1] = 0.02
        scores[0, 15] = 0.01
        return scores


class PredictionApiTests(unittest.TestCase):
    def test_prediction_uses_rgb_unit_range_and_flutter_response_shape(self) -> None:
        model = FakeModel()
        with patch.object(api, "_get_model", return_value=model):
            response = api.predict(make_upload())

        self.assertEqual(response["model"], api.MODEL_NAME)
        self.assertEqual(response["validation_accuracy"], api.VALIDATION_ACCURACY)
        self.assertEqual(
            response["top_predictions"][0],
            {"class_name": "Segar Apel", "confidence": float(np.float32(0.97))},
        )
        self.assertEqual(len(response["top_predictions"]), api.TOP_K)
        self.assertEqual(model.batch.shape, (1, 224, 224, 3))
        np.testing.assert_allclose(
            model.batch[0, 0, 0],
            np.asarray([127, 64, 255], dtype=np.float32) / np.float32(255.0),
        )

    def test_rejects_non_image_upload(self) -> None:
        upload = UploadFile(filename="invalid.png", file=io.BytesIO(b"not an image"))
        with self.assertRaises(HTTPException) as raised:
            api.predict(upload)
        self.assertEqual(raised.exception.status_code, 400)

    def test_rejects_upload_over_configured_limit(self) -> None:
        upload = UploadFile(filename="large.png", file=io.BytesIO(b"0123456789"))
        with patch.object(api, "MAX_UPLOAD_BYTES", 5):
            with self.assertRaises(HTTPException) as raised:
                api.predict(upload)
        self.assertEqual(raised.exception.status_code, 413)

    def test_reports_missing_model_as_service_unavailable(self) -> None:
        with patch.object(
            api, "_get_model", side_effect=api.ModelUnavailableError("Model belum tersedia.")
        ):
            with self.assertRaises(HTTPException) as raised:
                api.predict(make_upload())
        self.assertEqual(raised.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
