import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    RetinaNet_ResNet50_FPN_V2_Weights,
    SSDLite320_MobileNet_V3_Large_Weights,
    fasterrcnn_resnet50_fpn_v2,
    retinanet_resnet50_fpn_v2,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.transforms.functional import pil_to_tensor
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate all four Sightline detectors on the same COCO instances split."
    )
    parser.add_argument("--images", required=True, type=Path, help="COCO image directory")
    parser.add_argument("--annotations", required=True, type=Path, help="COCO instances JSON")
    parser.add_argument("--limit", type=int, default=0, help="Image limit (0 evaluates the full split)")
    parser.add_argument("--output", type=Path, default=Path("evaluation/results"))
    parser.add_argument("--confidence", type=float, default=0.001)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def weight_size_mb(model: torch.nn.Module) -> float:
    return sum(tensor.numel() * tensor.element_size() for tensor in model.state_dict().values()) / 1e6


def append_torchvision_predictions(
    output: list[dict],
    image_id: int,
    category_names: list[str],
    prediction: dict,
    category_name_to_id: dict[str, int],
    confidence: float,
) -> None:
    for box, label_id, score in zip(
        prediction["boxes"].cpu(),
        prediction["labels"].cpu(),
        prediction["scores"].cpu(),
    ):
        score_value = float(score.item())
        if score_value < confidence:
            continue
        class_name = category_names[int(label_id.item())]
        category_id = category_name_to_id.get(class_name)
        if category_id is None:
            continue
        x1, y1, x2, y2 = [float(value) for value in box.tolist()]
        output.append(
            {
                "image_id": image_id,
                "category_id": category_id,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": score_value,
            }
        )


def main() -> None:
    args = parse_args()
    if not args.images.is_dir() or not args.annotations.is_file():
        raise SystemExit("COCO image directory or annotation file does not exist.")
    if args.limit < 0:
        raise SystemExit("--limit must be zero (full split) or a positive image count.")
    if not 0 <= args.confidence <= 1:
        raise SystemExit("--confidence must be between 0 and 1.")
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    coco = COCO(str(args.annotations))
    image_ids = sorted(coco.getImgIds())
    if args.limit > 0:
        image_ids = image_ids[: args.limit]
    category_name_to_id = {
        category["name"]: category["id"] for category in coco.loadCats(coco.getCatIds())
    }

    yolo = YOLO("yolov5su.pt")
    retina_weights = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT
    ssdlite_weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    fasterrcnn_weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    torchvision_models = {
        "retinanet": (
            retinanet_resnet50_fpn_v2(
                weights=retina_weights, score_thresh=args.confidence
            ).to(device).eval(),
            retina_weights.meta["categories"],
        ),
        "ssdlite": (
            ssdlite320_mobilenet_v3_large(
                weights=ssdlite_weights, score_thresh=args.confidence
            ).to(device).eval(),
            ssdlite_weights.meta["categories"],
        ),
        "fasterrcnn": (
            fasterrcnn_resnet50_fpn_v2(
                weights=fasterrcnn_weights, box_score_thresh=args.confidence
            ).to(device).eval(),
            fasterrcnn_weights.meta["categories"],
        ),
    }
    models = {
        "yolov5": {"size_mb": weight_size_mb(yolo.model), "predictions": [], "times": []},
        **{
            model_id: {
                "size_mb": weight_size_mb(model),
                "predictions": [],
                "times": [],
            }
            for model_id, (model, _) in torchvision_models.items()
        },
    }

    for image_id in image_ids:
        metadata = coco.loadImgs([image_id])[0]
        image_path = args.images / metadata["file_name"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing COCO image: {image_path}")
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        started = time.perf_counter()
        yolo_result = yolo.predict(
            source=image,
            conf=args.confidence,
            imgsz=640,
            device=str(device),
            verbose=False,
        )[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        models["yolov5"]["times"].append((time.perf_counter() - started) * 1000)
        if yolo_result.boxes is not None:
            for box in yolo_result.boxes:
                class_name = str(yolo_result.names[int(box.cls.item())])
                category_id = category_name_to_id.get(class_name)
                if category_id is None:
                    continue
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                models["yolov5"]["predictions"].append(
                    {
                        "image_id": image_id,
                        "category_id": category_id,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(box.conf.item()),
                    }
                )

        for model_id, (model, category_names) in torchvision_models.items():
            started = time.perf_counter()
            tensor = pil_to_tensor(image).to(device).float() / 255.0
            with torch.inference_mode():
                prediction = model([tensor])[0]
            if device.type == "cuda":
                torch.cuda.synchronize()
            models[model_id]["times"].append((time.perf_counter() - started) * 1000)
            append_torchvision_predictions(
                models[model_id]["predictions"],
                image_id,
                category_names,
                prediction,
                category_name_to_id,
                args.confidence,
            )

    summary = {
        "dataset": str(args.annotations),
        "image_count": len(image_ids),
        "confidence_threshold": args.confidence,
        "device": str(device),
        "image_size": (
            "Original input; YOLO uses 640 and torchvision detectors apply their "
            "model-default resizing."
        ),
        "warmup": "No separate warm-up pass; first measured request may include setup overhead.",
        "models": {},
    }
    for model_name, data in models.items():
        prediction_path = args.output / f"{model_name}_predictions.json"
        prediction_path.write_text(json.dumps(data["predictions"]), encoding="utf-8")
        if not data["predictions"]:
            raise RuntimeError(f"No {model_name} predictions were generated.")
        results = coco.loadRes(str(prediction_path))
        evaluator = COCOeval(coco, results, "bbox")
        evaluator.params.imgIds = image_ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        summary["models"][model_name] = {
            "coco_map_50_95": float(evaluator.stats[0]),
            "coco_map_50": float(evaluator.stats[1]),
            "avg_inference_ms_per_image": sum(data["times"]) / len(data["times"]),
            "state_dict_size_mb": data["size_mb"],
            "prediction_count": len(data["predictions"]),
        }

    summary_path = args.output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary_path.resolve())


if __name__ == "__main__":
    main()
