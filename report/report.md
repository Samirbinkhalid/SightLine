# Sightline: An Intelligent Visual Assistant Prototype

**Status:** report draft. Replace every marked evaluation field after running
the full COCO validation experiment. Paper approval and deployment links remain
pending; the demo is not a validated mobility aid.

## 1. Introduction

Blind and visually impaired people can benefit from timely information about
objects in their surroundings. This project explores object detection as one
possible component of an assistive visual interface. It compares four object
detectors on the same uploaded image and presents their outputs in an interactive
Three.js visualization, with optional speech output.

The prototype is intended for research and classroom demonstration only. It
does not estimate collision risk, distance, safe paths, or navigability and
must not be used as a substitute for established mobility aids.

## 2. Research papers

### Paper A: Modified YOLOv5 for BVI obstacle detection

Ben Atitallah et al. propose a YOLOv5-based system to detect indoor and outdoor
landmark objects. They use IODR for indoor objects and selected MS COCO classes
for outdoor objects. Their approach scales model width to 0.33, then applies
channel pruning and post-training quantization for an embedded deployment
target. The paper reports 81.02% mAP at 67 FPS before compression and 76.41% mAP
at 89 FPS after compression. The paper describes 40 selected classes, 2.1M
parameters before compression and 1.7M after compression. Reported speed and
accuracy depend on the paper's data, setup, and evaluation protocol.

### Paper B: RetinaNet and focal loss

Lin et al. introduce focal loss to address foreground/background imbalance in
dense object detection and evaluate RetinaNet on COCO. The paper reports
39.1 AP on COCO test-dev for a ResNet-101-FPN configuration at 5 FPS. These
results are from the paper's own model and hardware; they are not a direct
comparison to Paper A's mAP/FPS values.

### Additional detector baselines

The live comparison and COCO experiment also include SSDLite MobileNetV3 Large
and Faster R-CNN ResNet-50 FPN V2 from torchvision. These are supplemental
COCO-pretrained baselines, not models proposed by either selected paper. They
add a lightweight mobile-oriented detector and a two-stage detector to the
comparison.

### Paper comparison

| Aspect | Paper A: modified YOLOv5 | Paper B: RetinaNet |
|---|---|---|
| Motivation | Lightweight indoor/outdoor BVI obstacle detection | Improve dense one-stage detection with focal loss |
| Architecture | YOLOv5 with width scaling; pruning and quantization | RetinaNet with ResNet-FPN and focal loss |
| Data | IODR and selected COCO classes | MS COCO |
| Reported metric | 81.02% mAP; compressed 76.41% mAP | 39.1 COCO AP for cited configuration |
| Reported speed | 67 FPS; compressed 89 FPS | 5 FPS for cited configuration |
| Strength | Explicit lightweight/embedded focus and indoor landmarks | Well-established detector and imbalance-aware loss |
| Limitation | Dataset and reported results are not directly comparable to COCO test-dev | Original paper's speed/accuracy depend on the chosen backbone and hardware |

## 3. Experimental setup

The demo applies public COCO-pretrained weights for YOLOv5u, RetinaNet
ResNet-50 FPN V2, SSDLite MobileNetV3 Large, and Faster R-CNN ResNet-50 FPN V2
to the same image. Outputs use the same display confidence threshold (0.25)
and are shown as class labels, scores, and measured per-request inference
times. The benchmark script evaluates all four on one COCO split with
COCOeval; its confidence threshold defaults to 0.001 for standard COCO
evaluation.

This is a reuse-based comparison, not a reproduction of the papers' training.
The attached paper's custom checkpoint is not included in the attachment, and
the project does not recreate its IODR training or model compression.

**Hardware:** [fill in CPU, GPU, RAM, OS]

**Dataset split and image count:** [fill in]

**Software versions:** [fill in from environment]

**Warm-up and timing policy:** see benchmark JSON; report whether first-call
overhead was excluded if you rerun with a warm-up modification.

## 4. Results

Run `evaluation/evaluate_coco.py` on the full COCO validation split and paste
the generated `summary.json` values below. Do not use a limited smoke-test run
as a final benchmark.

| Model | COCO mAP@[.50:.95] | mAP@.50 | Mean inference (ms/image) | State-dict size (MB) |
|---|---:|---:|---:|---:|
| YOLOv5u | Pending measurement | Pending | Pending | Pending |
| RetinaNet ResNet-50 FPN V2 | Pending measurement | Pending | Pending | Pending |
| SSDLite MobileNetV3 Large | Pending measurement | Pending | Pending | Pending |
| Faster R-CNN ResNet-50 FPN V2 | Pending measurement | Pending | Pending | Pending |

The implementation's results should be compared only with these same-dataset
measurements, not treated as replications of the papers' reported scores.

## 5. Discussion

The live API demonstrates four different detectors responding to the same
image and exposes differences in labels, confidence, and inference time. The 3D
visualization is an explanatory interface: point height and size encode model
confidence, not physical distance or collision risk. The application cannot
infer whether a path is safe.

Results will vary with checkpoint, image content, preprocessing, threshold,
hardware, and software versions. The pretrained COCO models may miss indoor
landmark classes that are important to the reference study. A fair extension would obtain the IODR dataset and the paper's exact
model/checkpoint, agree on class mappings, and evaluate the models on the same
annotated test split.

## 6. Conclusion

Sightline combines an image-based four-model inference API with a Three.js
comparison frontend and a reproducible COCO evaluation script. It offers an
educational demonstration of model trade-offs while explicitly avoiding
unverified claims about safety or navigation performance. Full benchmark
results, instructor paper approval, and hosted deployment are outstanding.

## References

1. Ben Atitallah, A. et al. (2024). An effective obstacle detection system
   using deep learning advantages to aid blind and visually impaired
   navigation. *Ain Shams Engineering Journal*, 15, 102387.
   https://doi.org/10.1016/j.asej.2023.102387
2. Lin, T.-Y. et al. (2017). Focal Loss for Dense Object Detection. *IEEE
   International Conference on Computer Vision (ICCV)*. arXiv:1708.02002.
   https://arxiv.org/abs/1708.02002
3. Ultralytics. YOLOv5 model documentation. https://docs.ultralytics.com/models/yolov5/
4. Torchvision maintainers. RetinaNet ResNet-50 FPN v2 documentation.
   https://pytorch.org/vision/stable/models/retinanet.html
5. Torchvision maintainers. SSDLite MobileNetV3 Large documentation.
   https://pytorch.org/vision/stable/models/ssdlite.html
6. Torchvision maintainers. Faster R-CNN documentation.
   https://pytorch.org/vision/stable/models/faster_rcnn.html
7. Lin, T.-Y. et al. (2014). Microsoft COCO: Common Objects in Context. ECCV.
