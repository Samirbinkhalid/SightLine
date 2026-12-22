---
marp: true
theme: default
paginate: true
---

# Sightline
## An Intelligent Visual Assistant Prototype

**Live comparison of four COCO-pretrained detectors**

---

## Why this problem?

- Object awareness can support independent exploration.
- This project tests image-based detection as one assistive interface component.
- Research demo only: not a mobility aid and not safety-validated.

---

## Two research approaches

| Modified YOLOv5 (2024 paper) | RetinaNet (Lin et al., 2017) |
|---|---|
| Landmark obstacle detection for indoor/outdoor scenes | Dense one-stage object detection |
| IODR + selected COCO classes | COCO |
| Width scaling, channel pruning, quantization | Focal loss for class imbalance |

Instructor approval of paper selection: **pending**

---

## Proposed system

1. User uploads one scene image.
2. API runs four COCO-pretrained detectors: YOLOv5u, RetinaNet, SSDLite, and
   Faster R-CNN.
3. Frontend presents labels/confidence and a live 3D comparison.
4. Optional speech reads model detections with an explicit safety disclaimer.

---

## Experimental design

- Same COCO images and COCOeval metrics for all four models.
- Report mAP@[.50:.95], mAP@.50, inference time, and state-dict size.
- Document device, software versions, threshold, and warm-up policy.
- Current numbers: **pending full validation-set evaluation**.

---

## Findings and caveats

- Reference paper reports modified YOLOv5: 81.02% mAP at 67 FPS;
  compressed: 76.41% mAP at 89 FPS.
- RetinaNet paper reports 39.1 COCO test-dev AP at 5 FPS for its cited setup.
- These paper figures use different protocols and are not a head-to-head result.
- Public pretrained checkpoints here are proxies, not exact paper reproductions.
- SSDLite MobileNetV3 Large and Faster R-CNN ResNet-50 FPN V2 are extra
  baselines, not models from the selected papers.

---

## Demo and next steps

- Demonstrate upload, live API response, 3D controls, and speech output.
- Run full COCO benchmark and replace pending report values.
- Obtain instructor approval; investigate IODR data/model access.
- Publish Hugging Face Space and GitHub Pages after account authentication.

---

## References

- Ben Atitallah et al., *Ain Shams Engineering Journal*, 15 (2024), 102387.
- Lin et al., “Focal Loss for Dense Object Detection,” ICCV 2017.
- Ultralytics YOLOv5; torchvision RetinaNet, SSDLite, Faster R-CNN; COCO;
  Three.js; FastAPI.
