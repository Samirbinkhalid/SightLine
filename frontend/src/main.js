import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import "./style.css";

const apiBase = (import.meta.env.VITE_API_URL || "http://127.0.0.1:7860").replace(/\/$/, "");
const input = document.querySelector("#image-input");
const dropZone = document.querySelector("#drop-zone");
const preview = document.querySelector("#image-preview");
const previewWrap = document.querySelector("#preview-wrap");
const analyzeButton = document.querySelector("#analyze-button");
const buttonLabel = document.querySelector("#button-label");
const statusMessage = document.querySelector("#status-message");
const sceneContainer = document.querySelector("#scene");
const emptyState = document.querySelector("#scene-empty");
const tooltip = document.querySelector("#scene-tooltip");
const resultsContainer = document.querySelector("#results");
const speakButton = document.querySelector("#speak-button");
let selectedFile = null;
let comparison = null;
let currentUrl = null;

const scene = new THREE.Scene();
scene.background = new THREE.Color("#080a18");
scene.fog = new THREE.Fog("#080a18", 8, 25);
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
camera.position.set(0, 5.2, 13.6);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
sceneContainer.prepend(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.minDistance = 6;
controls.maxDistance = 26;
controls.maxPolarAngle = Math.PI * 0.48;
controls.target.set(0, 1.1, 0);

scene.add(new THREE.HemisphereLight("#d5e8ff", "#24113b", 2.1));
const keyLight = new THREE.DirectionalLight("#c7fff8", 3);
keyLight.position.set(-4, 8, 6);
keyLight.castShadow = true;
scene.add(keyLight);
const fillLight = new THREE.PointLight("#2de6ff", 22, 16);
fillLight.position.set(2, 4, -2);
scene.add(fillLight);
const accentLight = new THREE.PointLight("#bd59ff", 20, 15);
accentLight.position.set(-4, 3, 1);
scene.add(accentLight);

const ground = new THREE.Mesh(
  new THREE.PlaneGeometry(30, 30),
  new THREE.MeshStandardMaterial({ color: "#0d1020", roughness: 0.78, metalness: 0.14 }),
);
ground.rotation.x = -Math.PI / 2;
ground.position.y = -0.02;
ground.receiveShadow = true;
scene.add(ground);

const grid = new THREE.GridHelper(16, 32, "#744d9b", "#17465c");
grid.position.y = 0.005;
scene.add(grid);

const groups = [];
const interactiveMeshes = [];
const modelDefinitions = [
  { id: "yolov5", label: "YOLOv5u", sceneLabel: "YOLOv5u", color: "#66e4d3", className: "model-a-text" },
  { id: "retinanet", label: "RetinaNet", sceneLabel: "RETINANET", color: "#ffb36b", className: "model-b-text" },
  {
    id: "ssdlite",
    label: "SSDLite MobileNetV3 Large",
    sceneLabel: "SSDLITE",
    color: "#bd9cff",
    className: "model-c-text",
  },
  {
    id: "fasterrcnn",
    label: "Faster R-CNN ResNet-50 FPN V2",
    sceneLabel: "FASTER R-CNN",
    color: "#76b7ff",
    className: "model-d-text",
  },
];

function makePedestal(x, color, label) {
  const group = new THREE.Group();
  group.position.x = x;
  const ringMaterial = new THREE.MeshStandardMaterial({
    color,
    emissive: color,
    emissiveIntensity: 0.25,
    metalness: 0.45,
    roughness: 0.35,
  });
  const base = new THREE.Mesh(new THREE.CylinderGeometry(1.35, 1.55, 0.18, 48), ringMaterial);
  base.position.y = 0.1;
  base.receiveShadow = true;
  group.add(base);
  const inner = new THREE.Mesh(
    new THREE.CylinderGeometry(1.12, 1.12, 0.08, 48),
    new THREE.MeshStandardMaterial({ color: "#12152b", metalness: 0.45, roughness: 0.52 }),
  );
  inner.position.y = 0.22;
  group.add(inner);
  const ring = new THREE.Mesh(new THREE.TorusGeometry(1.23, 0.018, 8, 64), ringMaterial);
  ring.rotation.x = Math.PI / 2;
  ring.position.y = 0.25;
  group.add(ring);
  const labelCanvas = document.createElement("canvas");
  labelCanvas.width = 512;
  labelCanvas.height = 96;
  const context = labelCanvas.getContext("2d");
  context.fillStyle = "#d9e7e8";
  context.font = "600 34px monospace";
  context.textAlign = "center";
  context.fillText(label, 256, 57);
  const texture = new THREE.CanvasTexture(labelCanvas);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true }));
  sprite.scale.set(2.6, 0.5, 1);
  sprite.position.y = 0.45;
  group.add(sprite);
  scene.add(group);
  groups.push(group);
  return group;
}

const modelGroups = modelDefinitions.map((model, index) => {
  const x = (index - (modelDefinitions.length - 1) / 2) * 3.2;
  return makePedestal(x, model.color, model.sceneLabel);
});

function resizeScene() {
  const width = sceneContainer.clientWidth;
  const height = sceneContainer.clientHeight;
  if (!width || !height) return;
  camera.position.set(0, width < 600 ? 6.2 : 5.2, width < 600 ? 18 : 13.6);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height, false);
}
new ResizeObserver(resizeScene).observe(sceneContainer);
resizeScene();

function animate() {
  requestAnimationFrame(animate);
  for (const group of groups) group.children[2].rotation.z += 0.0012;
  controls.update();
  renderer.render(scene, camera);
}
animate();

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
renderer.domElement.addEventListener("pointermove", (event) => {
  const bounds = renderer.domElement.getBoundingClientRect();
  pointer.x = ((event.clientX - bounds.left) / bounds.width) * 2 - 1;
  pointer.y = -((event.clientY - bounds.top) / bounds.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const hit = raycaster.intersectObjects(interactiveMeshes, false)[0];
  if (!hit) {
    tooltip.hidden = true;
    return;
  }
  const { label, score } = hit.object.userData;
  tooltip.textContent = `${label} · ${(score * 100).toFixed(0)}%`;
  tooltip.hidden = false;
  tooltip.style.left = `${Math.min(event.clientX - bounds.left + 12, bounds.width - 155)}px`;
  tooltip.style.top = `${Math.max(event.clientY - bounds.top - 24, 8)}px`;
});
renderer.domElement.addEventListener("pointerleave", () => { tooltip.hidden = true; });

function clearDetections() {
  for (const object of [...interactiveMeshes]) {
    object.parent.remove(object);
    object.geometry.dispose();
    object.material.dispose();
  }
  interactiveMeshes.length = 0;
}

function addDetections(models) {
  clearDetections();
  models.forEach((model, modelIndex) => {
    const host = modelGroups[modelIndex];
    const color = modelDefinitions[modelIndex].color;
    const items = model.detections.slice(0, 24);
    items.forEach((detection, index) => {
      const score = Math.max(0.08, Math.min(1, detection.score));
      const angle = (index / Math.max(items.length, 1)) * Math.PI * 2 + modelIndex * 0.35;
      const radialDistance = 0.4 + (index % 4) * 0.16;
      const radius = 0.075 + score * 0.075;
      const geometry = new THREE.SphereGeometry(radius, 18, 14);
      const material = new THREE.MeshStandardMaterial({
        color,
        emissive: color,
        emissiveIntensity: 0.4 + score * 0.6,
        roughness: 0.25,
        metalness: 0.18,
      });
      const node = new THREE.Mesh(geometry, material);
      node.position.set(
        Math.cos(angle) * radialDistance,
        0.35 + score * 1.55,
        Math.sin(angle) * radialDistance,
      );
      node.castShadow = true;
      node.userData = { label: detection.label, score };
      host.add(node);
      interactiveMeshes.push(node);
    });
  });
  emptyState.hidden = models.some((model) => model.detections.length > 0);
}

function renderResults(models) {
  resultsContainer.replaceChildren();
  models.forEach((model, index) => {
    const definition = modelDefinitions[index];
    const card = document.createElement("article");
    card.className = "result-card";
    const label = document.createElement("span");
    label.className = `model-label ${definition.className}`;
    label.textContent = `MODEL ${String.fromCharCode(65 + index)}`;
    const title = document.createElement("h3");
    title.textContent = model.name;
    const meta = document.createElement("div");
    meta.className = "result-meta";
    meta.textContent = `${model.detections.length} detections · ${model.inference_ms.toFixed(1)} ms`;
    const list = document.createElement("div");
    list.className = "detection-list";
    const sorted = [...model.detections].sort((a, b) => b.score - a.score).slice(0, 8);
    if (!sorted.length) {
      const none = document.createElement("p");
      none.className = "no-detections";
      none.textContent = "No objects above the confidence threshold.";
      list.append(none);
    }
    sorted.forEach((detection) => {
      const chip = document.createElement("span");
      chip.className = "detection-chip";
      chip.append(document.createTextNode(detection.label));
      const score = document.createElement("small");
      score.textContent = `${(detection.score * 100).toFixed(0)}%`;
      chip.append(score);
      list.append(chip);
    });
    if (model.detections.length > sorted.length) {
      const summary = document.createElement("small");
      summary.className = "detection-summary";
      summary.textContent = `Showing top ${sorted.length} of ${model.detections.length} by confidence.`;
      list.append(summary);
    }
    card.append(label, title, meta, list);
    resultsContainer.append(card);
  });
}

function renderWaitingResults() {
  resultsContainer.replaceChildren();
  modelDefinitions.forEach((model, index) => {
    const card = document.createElement("article");
    card.className = "result-card placeholder";
    const label = document.createElement("span");
    label.className = `model-label ${model.className}`;
    label.textContent = `MODEL ${String.fromCharCode(65 + index)}`;
    const title = document.createElement("h3");
    title.textContent = model.label;
    const message = document.createElement("p");
    message.textContent = "Waiting for an image";
    card.append(label, title, message);
    resultsContainer.append(card);
  });
}

function setSelectedFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    setStatus("Choose an image file (JPG, PNG, or WEBP).", true);
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    setStatus("Image is larger than 10 MB. Choose a smaller file.", true);
    return;
  }
  selectedFile = file;
  if (currentUrl) URL.revokeObjectURL(currentUrl);
  currentUrl = URL.createObjectURL(file);
  preview.src = currentUrl;
  previewWrap.hidden = false;
  dropZone.hidden = true;
  analyzeButton.disabled = false;
  setStatus("Image ready. Analyze to compare all four models.");
}

function setStatus(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.classList.toggle("error", isError);
}

input.addEventListener("change", (event) => setSelectedFile(event.target.files?.[0]));
dropZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    input.click();
  }
});
for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
  });
}
dropZone.addEventListener("drop", (event) => setSelectedFile(event.dataTransfer.files?.[0]));

document.querySelector("#clear-image").addEventListener("click", () => {
  selectedFile = null;
  input.value = "";
  preview.src = "";
  previewWrap.hidden = true;
  dropZone.hidden = false;
  analyzeButton.disabled = true;
  comparison = null;
  speakButton.disabled = true;
  clearDetections();
  emptyState.hidden = false;
  renderWaitingResults();
  setStatus("Select an image to begin.");
});

analyzeButton.addEventListener("click", async () => {
  if (!selectedFile) return;
  analyzeButton.disabled = true;
  analyzeButton.classList.add("loading");
  buttonLabel.textContent = "Analyzing image…";
  setStatus("Running all four detectors. The first request may take longer while models load.");
  const body = new FormData();
  body.append("image", selectedFile);
  try {
    const response = await fetch(`${apiBase}/api/compare`, { method: "POST", body });
    if (!response.ok) {
      const details = await response.json().catch(() => ({}));
      throw new Error(details.detail || `The inference API returned HTTP ${response.status}.`);
    }
    const data = await response.json();
    if (!Array.isArray(data.models)) {
      throw new Error("The API response did not contain a model result list.");
    }
    if (data.models.length !== modelDefinitions.length) {
      throw new Error(
        `The API returned ${data.models.length} models; four are expected. Stop and restart run-local.bat to load the updated backend.`,
      );
    }
    comparison = data;
    addDetections(data.models);
    renderResults(data.models);
    speakButton.disabled = false;
    setStatus("Live predictions received from all four models.");
  } catch (error) {
    setStatus(`${error.message} Check the API URL and Space status, then try again.`, true);
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.classList.remove("loading");
    buttonLabel.textContent = "Analyze scene";
  }
});

speakButton.addEventListener("click", () => {
  if (!comparison || !("speechSynthesis" in window)) {
    setStatus("Speech synthesis is not available in this browser.", true);
    return;
  }
  const summary = comparison.models.map((model) => {
    const labels = [...new Set(model.detections.map((detection) => detection.label))];
    return `${model.name} detected ${labels.length ? labels.join(", ") : "no objects above threshold"}.`;
  }).join(" ");
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(new SpeechSynthesisUtterance(
    `${summary} This is an experimental demo. Do not rely on it for navigation.`,
  ));
});

window.addEventListener("beforeunload", () => {
  if (currentUrl) URL.revokeObjectURL(currentUrl);
  renderer.dispose();
});
