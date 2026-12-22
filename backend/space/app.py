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
    RetinaNet_ResNet50_FPN_V2_Weights,
    retinanet_resnet50_fpn_v2,
)
from ultralytics import YOLO

MAX_IMAGE_BYTES = 10 * 1024 * 1024
CONFIDENCE_THRESHOLD = 0.25
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
models: dict[str, Any] = {}
retinanet_labels: list[str] = []


def load_models() -> None:
    global retinanet_labels
    models["yolov5"] = YOLO("yolov5su.pt")
    weights = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT
    models["retinanet"] = retinanet_resnet50_fpn_v2(weights=weights).to(DEVICE).eval()
    retinanet_labels = weights.meta["categories"]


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
        "name": "YOLOv5u (COCO pretrained)",
        "inference_ms": round(elapsed_ms, 2),
        "detections": detections,
    }


def run_retinanet(image: Image.Image) -> dict[str, Any]:
    from torchvision.transforms.functional import pil_to_tensor

    started = time.perf_counter()
    tensor = pil_to_tensor(image.convert("RGB")).to(DEVICE).float() / 255.0
    with torch.inference_mode():
        prediction = models["retinanet"]([tensor])[0]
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
                "label": retinanet_labels[class_id],
                "score": confidence,
                "box": [round(float(value), 2) for value in box.tolist()],
            }
        )
    return {
        "id": "retinanet",
        "name": "RetinaNet ResNet-50 FPN (COCO pretrained)",
        "inference_ms": round(elapsed_ms, 2),
        "detections": detections,
    }


def compare(image: Image.Image) -> dict[str, Any]:
    rgb_image = image.convert("RGB")
    return {"models": [run_yolo(rgb_image), run_retinanet(rgb_image)]}


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_models()
    yield


app = FastAPI(
    title="Sightline Model Comparison API",
    description="Experimental object-detection comparison. Not for real-world mobility decisions.",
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
    if len(models) != 2:
        raise HTTPException(status_code=503, detail="Detection models are still loading.")
    return {"status": "ready", "device": str(DEVICE)}


@app.post("/api/compare")
def compare_image(image: UploadFile = File(...)) -> dict[str, Any]:
    if len(models) != 2:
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
    outputs=gr.JSON(label="YOLOv5 and RetinaNet detections"),
    title="Sightline: compare two object detectors",
    description=(
        "Upload an image to compare live COCO-pretrained detections. "
        "Experimental only; never rely on results for navigation or safety."
    ),
    api_name="compare",
)

app = gr.mount_gradio_app(app, demo, path="/")
