import unittest
from unittest.mock import patch

import gradio as gr
from PIL import Image

from backend import gradio_app


class GradioAppTests(unittest.TestCase):
    def test_prediction_formats_model_response_for_web_ui(self) -> None:
        result = {
            "model": "EfficientNetB0 fine-tuned",
            "validation_accuracy": 0.9873684048652649,
            "top_predictions": [
                {"class_name": "Segar Apel", "confidence": 0.98},
                {"class_name": "Busuk Apel", "confidence": 0.01},
            ],
        }
        with patch.object(gradio_app.inference_api, "predict", return_value=result) as predict:
            labels, model_name, accuracy = gradio_app.predict_for_ui(Image.new("RGB", (32, 32)))

        self.assertEqual(labels, {"Segar Apel": 0.98, "Busuk Apel": 0.01})
        self.assertEqual(model_name, result["model"])
        self.assertIn("98.74%", accuracy)
        predict.assert_called_once()

    def test_requires_an_uploaded_image(self) -> None:
        with self.assertRaises(gr.Error):
            gradio_app.predict_for_ui(None)


if __name__ == "__main__":
    unittest.main()
