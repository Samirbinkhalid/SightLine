# Sightline: Intelligent Visual Assistant

Sightline is an assistive-technology project prototype for exploring indoor and
outdoor scenes. It runs four object detectors on the same uploaded image,
compares their live detections in a Three.js scene, and can read a concise
summary aloud.

> **Safety:** This is a research/demo prototype, not a mobility aid. Detection
> results can be delayed, incomplete, or wrong. Do not rely on it to cross roads,
> avoid obstacles, or replace a cane, guide dog, or trained assistance.

## What is included

- `frontend/`: Three.js comparison interface with image upload, live API calls,
  loading/error states, keyboard-accessible controls, and speech synthesis.
- `backend/space/`: FastAPI inference service. `POST /api/compare` returns
  detections from all four models; `GET /health` reports readiness.
- `evaluation/`: COCO evaluation script that runs all four detectors against the
  same COCO annotation file and reports mAP, inference time, and model size.
- `report/`: structured report draft; results that require local evaluation are
  clearly marked as pending, not fabricated.
- `presentation/`: a short class-presentation outline.

## Run locally on Windows (no Docker)

Install **Python 3.12** and **Node.js 20 or newer**. If the Windows `py`
command is already available, open PowerShell and run `py install 3.12`.
Otherwise, install Python from the link below and enable the Python Launcher:

- [Download Python](https://www.python.org/downloads/).
- [Download Node.js](https://nodejs.org/).

Then clone this repository and double-click `run-local.bat` in the project
folder. It sets up the required packages, starts all four models, and opens the app
at **http://127.0.0.1:5173**. The first run needs an internet connection to
download packages and model weights and may take several minutes. Leave the
two opened service windows running while using the app. Press Enter in the
launcher window to stop it. After updating the project, stop and rerun the
launcher so the API reloads the updated models.

The local launcher uses CPU-only PyTorch and does not require Docker or a
graphics card. Keep several GB of free disk space for the Python packages and
model weights.

### Optional: run with Docker

If Docker Desktop is already installed, run `docker compose up --build` from
the project folder and open **http://localhost:8080**. Press Ctrl+C to stop.

## Papers and implementation scope

1. Ben Atitallah et al. (2024), *An effective obstacle detection system using
   deep learning advantages to aid blind and visually impaired navigation*,
   Ain Shams Engineering Journal 15, 102387.
   [DOI: 10.1016/j.asej.2023.102387](https://doi.org/10.1016/j.asej.2023.102387)
2. Lin et al. (2017), *Focal Loss for Dense Object Detection*, ICCV 2017.
   [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)

The attached paper reports a modified YOLOv5 trained on IODR + selected COCO
classes. The paper does not provide its trained checkpoint in the attachment.
This project therefore uses Ultralytics' public YOLOv5u checkpoint as a
**YOLOv5-family proxy**, not a reproduction of the paper's width-scaled,
pruned, and quantized model. RetinaNet uses torchvision's public COCO weights
to represent the second paper's detector.

The demo also includes two extra baselines that are not in the selected papers:
torchvision SSDLite MobileNetV3 Large and Faster R-CNN ResNet-50 FPN V2. All
four detectors use public COCO-pretrained weights and receive the same image in
the live demo. The two papers' reported results are not directly
comparable: the papers use different datasets, evaluation protocols, hardware,
and metrics. Instructor approval of the paper pair is still required.

## Manual developer setup

Requirements: Node.js 20+ and Python 3.10-3.12.

### Start the inference API

```powershell
cd backend\space
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 7860
```

The API downloads pretrained weights at startup; allow time and disk space for
the initial download. Check `http://127.0.0.1:7860/health`.

### Start the Three.js frontend

In another terminal (using the direct Node command also avoids npm's Windows
script-path issue when this folder is under a path containing a caret):

```powershell
cd frontend
npm install
node .\node_modules\vite\bin\vite.js --host 0.0.0.0
```

By default, the frontend calls `http://127.0.0.1:7860`. To use another API,
create `frontend/.env.local` and set:

```text
VITE_API_URL=https://YOUR-SPACE.hf.space
```

No Hugging Face token is needed for a public Space. Do not commit credentials.

## Evaluate all four models on the same COCO split

Install the evaluation requirements from the project root, download the COCO
validation images and matching instances annotations. In the environment that
will run the evaluation, install CPU PyTorch first, then the project evaluation
requirements:

```powershell
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r evaluation\requirements.txt
```

Then run:

```powershell
python evaluation\evaluate_coco.py `
  --images C:\datasets\coco\val2017 `
  --annotations C:\datasets\coco\annotations\instances_val2017.json `
  --limit 0
```

Use `--limit 100` for a quick smoke test (not a reportable benchmark). The
script writes a JSON summary and per-model COCO predictions under
`evaluation\results\`. Report the full validation split for official metrics.
The benchmark runs four models sequentially and can take considerably longer
than the live four-model demo.
Inference speed depends on hardware; include hardware, image size, confidence
threshold, warm-up policy, and dataset subset alongside all reported numbers.
The reported size is the in-memory state-dict tensor size, not the compressed
download/checkpoint file size.

## Deploy

### Hugging Face Space

Create a new **Docker Space**, then upload the contents of `backend/space/` to
the Space repository. The Dockerfile serves the interactive Gradio API at
`/` and JSON inference at `/api/compare`. Confirm `/health` and test an image
before configuring the frontend. The models are downloaded from their public
upstream sources at Space startup; this starter does not publish custom weights
to the Hugging Face Model Hub.

### GitHub Pages

Push the repository to GitHub, then enable **Settings → Pages → GitHub Actions**.
The included workflow builds and publishes the frontend on pushes to `main`.
Set `VITE_API_URL` in the workflow/repository Actions variables to your public
Space URL before deployment. The live site URL will be
`https://samirbinkhalid.github.io/ML_Project/`.

The public GitHub repository already exists, but the latest local commits must
still be pushed with `git push -u origin main`. A hosted frontend needs both
GitHub Pages enabled and a public inference API URL; neither a Hugging Face
Space nor a live demo URL has been created yet.

## API

`POST /api/compare` accepts multipart form data with one `image` file:

```powershell
curl.exe -X POST "http://127.0.0.1:7860/api/compare" `
  -F "image=@sample.jpg"
```

Example response format (latency values are illustrative, not benchmark results):

```json
{
  "models": [
    {
      "id": "yolov5",
      "name": "YOLOv5u (COCO pretrained)",
      "inference_ms": 31.2,
      "detections": [
        {"label": "person", "score": 0.91, "box": [12, 24, 180, 400]}
      ]
    },
    {
      "id": "retinanet",
      "name": "RetinaNet ResNet-50 FPN V2 (COCO pretrained)",
      "inference_ms": 74.6,
      "detections": []
    },
    {
      "id": "ssdlite",
      "name": "SSDLite MobileNetV3 Large (COCO pretrained)",
      "inference_ms": 22.8,
      "detections": []
    },
    {
      "id": "fasterrcnn",
      "name": "Faster R-CNN ResNet-50 FPN V2 (COCO pretrained)",
      "inference_ms": 96.4,
      "detections": []
    }
  ]
}
```

`box` coordinates are `[x_min, y_min, x_max, y_max]` in original-image pixels.
The example values above only illustrate the response shape; live values come
from the models.

## References

- Ben Atitallah, A. et al. (2024). *An effective obstacle detection system using
  deep learning advantages to aid blind and visually impaired navigation*.
  Ain Shams Engineering Journal, 15, 102387.
- Lin, T.-Y. et al. (2017). *Focal Loss for Dense Object Detection*. ICCV.
- Ultralytics. YOLOv5 documentation and pretrained checkpoints:
  <https://docs.ultralytics.com/models/yolov5/>
- Torchvision. RetinaNet model documentation:
  <https://pytorch.org/vision/stable/models/retinanet.html>
- Torchvision. SSDLite MobileNetV3 Large documentation:
  <https://pytorch.org/vision/stable/models/ssdlite.html>
- Torchvision. Faster R-CNN documentation:
  <https://pytorch.org/vision/stable/models/faster_rcnn.html>
- COCO dataset: <https://cocodataset.org/>
- Three.js: <https://threejs.org/>
- FastAPI: <https://fastapi.tiangolo.com/>
- Hugging Face Spaces: <https://huggingface.co/docs/hub/spaces>
