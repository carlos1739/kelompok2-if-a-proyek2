"""Single-process Gradio web app for fruit freshness prediction."""

from __future__ import annotations

import io
import os

import gradio as gr
from fastapi import HTTPException
from PIL import Image
from starlette.datastructures import UploadFile

if __package__:
    from . import app as inference_api
else:
    import app as inference_api


def predict_for_ui(image: Image.Image | None) -> tuple[dict[str, float], str, str]:
    if image is None:
        raise gr.Error("Pilih gambar buah terlebih dahulu.")

    stream = io.BytesIO()
    try:
        image.save(stream, format="PNG")
        stream.seek(0)
        upload = UploadFile(filename="upload.png", file=stream)
        result = inference_api.predict(upload)
    except HTTPException as error:
        raise gr.Error(str(error.detail)) from error
    finally:
        stream.close()

    top_predictions = {
        prediction["class_name"]: prediction["confidence"]
        for prediction in result["top_predictions"]
    }
    accuracy = f"{result['validation_accuracy'] * 100:.2f}% (akurasi validation; bukan test)"
    return top_predictions, result["model"], accuracy


with gr.Blocks(title="Prediksi Kesegaran Buah", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Prediksi Kesegaran Buah\n"
        "Unggah foto untuk mengklasifikasikan jenis dan kondisi buah."
    )
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(
                label="Gambar buah",
                type="pil",
                sources=["upload"],
                height=360,
            )
            predict_button = gr.Button("Prediksi", variant="primary")
        with gr.Column():
            prediction_output = gr.Label(label="Top 5 prediksi", num_top_classes=5)
            model_output = gr.Textbox(label="Model")
            accuracy_output = gr.Textbox(label="Performa validation")

    predict_button.click(
        fn=predict_for_ui,
        inputs=image_input,
        outputs=[prediction_output, model_output, accuracy_output],
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        show_error=True,
    )
