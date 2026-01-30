import * as tf from "@tensorflow/tfjs-core";
import "@tensorflow/tfjs-backend-webgl";
import "@tensorflow/tfjs-converter";
import * as cocoSsd from "@tensorflow-models/coco-ssd";

const videoEl = document.getElementById("video");
const canvasEl = document.getElementById("overlay");
const statusEl = document.getElementById("status-indicator");
const ctx = canvasEl.getContext("2d", { willReadFrequently: false });

let model = null;
let running = false;
let lastDetectTime = 0;
const DETECT_INTERVAL_MS = 180; // balance performance / responsiveness

async function initCamera() {
  const constraints = {
    audio: false,
    video: {
      facingMode: "environment",
      width: { ideal: 1280 },
      height: { ideal: 720 }
    }
  };

  const stream = await navigator.mediaDevices.getUserMedia(constraints);
  videoEl.srcObject = stream;

  return new Promise((resolve) => {
    videoEl.onloadedmetadata = () => {
      resizeCanvas();
      resolve();
    };
  });
}

function resizeCanvas() {
  const rect = canvasEl.getBoundingClientRect();
  canvasEl.width = rect.width * window.devicePixelRatio;
  canvasEl.height = rect.height * window.devicePixelRatio;
  ctx.setTransform(window.devicePixelRatio, 0, 0, window.devicePixelRatio, 0, 0);
}

async function initModel() {
  await tf.setBackend("webgl");
  await tf.ready();
  model = await cocoSsd.load({ base: "lite_mobilenet_v2" });
  statusEl.classList.add("ready");
}

function drawFrame(detections) {
  const { videoWidth: vw, videoHeight: vh } = videoEl;
  if (!vw || !vh) return;

  const canvasRect = canvasEl.getBoundingClientRect();
  const canvasWidth = canvasRect.width;
  const canvasHeight = canvasRect.height;

  // Clear
  ctx.clearRect(0, 0, canvasWidth, canvasHeight);

  // Draw mirrored video into canvas
  ctx.save();
  ctx.translate(canvasWidth, 0);
  ctx.scale(-1, 1);
  const videoAspect = vw / vh;
  const canvasAspect = canvasWidth / canvasHeight;
  let drawWidth, drawHeight, offsetX, offsetY;

  if (videoAspect > canvasAspect) {
    // video wider than canvas
    drawHeight = canvasHeight;
    drawWidth = videoAspect * drawHeight;
    offsetX = (drawWidth - canvasWidth) / 2;
    offsetY = 0;
  } else {
    // video taller than canvas
    drawWidth = canvasWidth;
    drawHeight = drawWidth / videoAspect;
    offsetX = 0;
    offsetY = (drawHeight - canvasHeight) / 2;
  }

  ctx.drawImage(videoEl, -offsetX, -offsetY, drawWidth, drawHeight);
  ctx.restore();

  // If no detections, done
  if (!detections || detections.length === 0) return;

  // Filter to persons only
  const persons = detections.filter((d) => d.class === "person");
  if (persons.length === 0) return;

  // Coordinate mapping from video space to canvas space (considering fit & mirror)
  const scaleX = drawWidth / vw;
  const scaleY = drawHeight / vh;

  ctx.save();
  ctx.translate(canvasWidth, 0);
  ctx.scale(-1, 1);

  persons.forEach((p) => {
    const [x, y, w, h] = p.bbox;
    const cxVideo = x + w / 2;
    const cyVideo = y + h / 2;

    // Map to drawn video coordinates
    const cx = cxVideo * scaleX - offsetX;
    const cy = cyVideo * scaleY - offsetY;

    // Draw dot
    const radius = Math.max(4, Math.min(canvasWidth, canvasHeight) * 0.01);
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(0, 255, 120, 0.9)";
    ctx.shadowColor = "rgba(0, 255, 120, 0.9)";
    ctx.shadowBlur = 10;
    ctx.fill();
  });

  ctx.restore();
}

async function detectLoop(timestamp) {
  if (!running) return;

  // Animation frame
  const detectionsPromise =
    model &&
    (timestamp - lastDetectTime > DETECT_INTERVAL_MS
      ? model.detect(videoEl).catch(() => [])
      : null);

  let detections = [];
  if (detectionsPromise) {
    lastDetectTime = timestamp;
    detections = await detectionsPromise;
  }

  drawFrame(detections);
  requestAnimationFrame(detectLoop);
}

async function start() {
  try {
    await initCamera();
    await initModel();
    running = true;
    requestAnimationFrame(detectLoop);
  } catch (err) {
    console.error(err);
  }
}

window.addEventListener("resize", resizeCanvas);
start();