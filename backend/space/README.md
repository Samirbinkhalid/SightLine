---
title: Sightline Object Detector Comparison
emoji: 👁️
colorFrom: teal
colorTo: indigo
sdk: docker
pinned: false
---

An experimental API comparing four COCO-pretrained detectors: YOLOv5u,
RetinaNet ResNet-50 FPN V2, SSDLite MobileNetV3 Large, and Faster R-CNN
ResNet-50 FPN V2. `GET /health` checks readiness; `POST /api/compare` accepts
an image file. Results are not suitable for real-world mobility or safety
decisions.
