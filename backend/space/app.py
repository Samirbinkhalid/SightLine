import io
import os
import time
from contextlib import asynccontextmanager
from typing import Any

import gradio as gr
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    RetinaNet_ResNet50_FPN_V2_Weights,
    SSDLite320_MobileNet_V3_Large_Weights,
    fasterrcnn_resnet50_fpn_v2,
    retinanet_resnet50_fpn_v2,
    ssdlite320_mobilenet_v3_large,
)
from ultralytics import YOLO

MAX_IMAGE_BYTES = 10 * 1024 * 1024
CONFIDENCE_THRESHOLD = 0.25
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_IDS = ("yolov5", "retinanet", "ssdlite", "fasterrcnn")
MODEL_NAMES = {
    "yolov5": "YOLOv5u (COCO pretrained)",
    "retinanet": "RetinaNet ResNet-50 FPN V2 (COCO pretrained)",
    "ssdlite": "SSDLite MobileNetV3 Large (COCO pretrained)",
    "fasterrcnn": "Faster R-CNN ResNet-50 FPN V2 (COCO pretrained)",
}
models: dict[str, Any] = {}
model_labels: dict[str, list[str]] = {}


def load_models() -> None:
    models.clear()
    model_labels.clear()
    models["yolov5"] = YOLO("yolov5su.pt")
    torchvision_models = (
        ("retinanet", RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT, retinanet_resnet50_fpn_v2),
        (
            "ssdlite",
            SSDLite320_MobileNet_V3_Large_Weights.DEFAULT,
            ssdlite320_mobilenet_v3_large,
        ),
        (
            "fasterrcnn",
            FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
            fasterrcnn_resnet50_fpn_v2,
        ),
    )
    for model_id, weights, constructor in torchvision_models:
        models[model_id] = constructor(weights=weights).to(DEVICE).eval()
        model_labels[model_id] = weights.meta["categories"]


def run_yolo(image: Image.Image) -> dict[str, Any]:
    started = time.perf_counter()
    result = models["yolov5"].predict(
        source=image,
        conf=CONFIDENCE_THRESHOLD,
        imgsz=640,
        device=str(DEVICE),
        verbose=False,
    )[0]
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000
    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            detections.append(
                {
                    "label": str(result.names[class_id]),
                    "score": float(box.conf.item()),
                    "box": [round(float(value), 2) for value in box.xyxy[0].tolist()],
                }
            )
    return {
        "id": "yolov5",
        "name": MODEL_NAMES["yolov5"],
        "inference_ms": round(elapsed_ms, 2),
        "detections": detections,
    }


def run_torchvision_model(model_id: str, image: Image.Image) -> dict[str, Any]:
    from torchvision.transforms.functional import pil_to_tensor

    started = time.perf_counter()
    tensor = pil_to_tensor(image.convert("RGB")).to(DEVICE).float() / 255.0
    with torch.inference_mode():
        prediction = models[model_id]([tensor])[0]
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000
    detections = []
    for box, label_id, score in zip(
        prediction["boxes"].cpu(),
        prediction["labels"].cpu(),
        prediction["scores"].cpu(),
    ):
        confidence = float(score.item())
        if confidence < CONFIDENCE_THRESHOLD:
            continue
        class_id = int(label_id.item())
        detections.append(
            {
                "label": model_labels[model_id][class_id],
                "score": confidence,
                "box": [round(float(value), 2) for value in box.tolist()],
            }
        )
    return {
        "id": model_id,
        "name": MODEL_NAMES[model_id],
        "inference_ms": round(elapsed_ms, 2),
        "detections": detections,
    }


def compare(image: Image.Image) -> dict[str, Any]:
    rgb_image = image.convert("RGB")
    return {
        "models": [
            run_yolo(rgb_image),
            *[run_torchvision_model(model_id, rgb_image) for model_id in MODEL_IDS[1:]],
        ]
    }


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_models()
    yield


app = FastAPI(
    title="Sightline Model Comparison API",
    description=(
        "Experimental comparison of four COCO-pretrained object detectors. "
        "Not for real-world mobility decisions."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    if any(model_id not in models for model_id in MODEL_IDS):
        raise HTTPException(status_code=503, detail="Detection models are still loading.")
    return {"status": "ready", "device": str(DEVICE)}


@app.post("/api/compare")
def compare_image(image: UploadFile = File(...)) -> dict[str, Any]:
    if any(model_id not in models for model_id in MODEL_IDS):
        raise HTTPException(status_code=503, detail="Detection models are not ready.")
    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, or WEBP image.")
    content = image.file.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB limit.")
    try:
        with Image.open(io.BytesIO(content)) as opened:
            opened.verify()
        with Image.open(io.BytesIO(content)) as opened:
            opened.load()
            image_rgb = opened.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from error
    if image_rgb.width * image_rgb.height > 25_000_000:
        raise HTTPException(status_code=413, detail="Image dimensions exceed the 25-megapixel limit.")
    return compare(image_rgb)


def gradio_compare(image: Image.Image) -> dict[str, Any]:
    if image is None:
        raise gr.Error("Upload an image first.")
    return compare(image)


demo = gr.Interface(
    fn=gradio_compare,
    inputs=gr.Image(type="pil", label="Scene image"),
    outputs=gr.JSON(label="Four-model detection results"),
    title="Sightline: compare four object detectors",
    description=(
        "Upload an image to compare live COCO-pretrained detections. "
        "Experimental only; never rely on results for navigation or safety."
    ),
    api_name="compare",
)

app = gr.mount_gradio_app(app, demo, path="/")
