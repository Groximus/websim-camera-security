import * as tf from "@tensorflow/tfjs";
import * as cocoSsd from "@tensorflow-models/coco-ssd";

const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d", { willReadFrequently: false });

let model = null;
let stream = null;
let running = false;

async function setupCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    console.error("Camera not supported");
    return;
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "environment",
        width: { ideal: 1280 },
        height: { ideal: 720 }
      },
      audio: false
    });

    video.srcObject = stream;

    return new Promise((resolve) => {
      video.onloadedmetadata = () => {
        resizeCanvas();
        resolve();
      };
    });
  } catch (err) {
    console.error("Error accessing camera:", err);
  }
}

function resizeCanvas() {
  const rect = video.getBoundingClientRect();
  overlay.width = rect.width * window.devicePixelRatio;
  overlay.height = rect.height * window.devicePixelRatio;

  ctx.setTransform(window.devicePixelRatio, 0, 0, window.devicePixelRatio, 0, 0);
}

window.addEventListener("resize", () => {
  resizeCanvas();
});

async function loadModel() {
  model = await cocoSsd.load({ base: "lite_mobilenet_v2" });
}

function drawCenters(predictions) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  const videoWidth = video.videoWidth;
  const videoHeight = video.videoHeight;

  if (!videoWidth || !videoHeight) return;

  const dpr = window.devicePixelRatio || 1;
  const displayWidth = overlay.width / dpr;
  const displayHeight = overlay.height / dpr;

  const videoAspect = videoWidth / videoHeight;
  const displayAspect = displayWidth / displayHeight;

  let scale, offsetX, offsetY;

  if (displayAspect > videoAspect) {
    // video fills height, crop width
    scale = displayHeight / videoHeight;
    const scaledWidth = videoWidth * scale;
    offsetX = (displayWidth - scaledWidth) / 2;
    offsetY = 0;
  } else {
    // video fills width, crop height
    scale = displayWidth / videoWidth;
    offsetX = 0;
    const scaledHeight = videoHeight * scale;
    offsetY = (displayHeight - scaledHeight) / 2;
  }

  predictions.forEach((p) => {
    if (p.class !== "person") return;

    const [x, y, width, height] = p.bbox;

    // Approximate human center of mass slightly below geometric center
    const centerX = x + width / 2;
    const centerY = y + height * 0.56;

    const displayX = offsetX + centerX * scale;
    const displayY = offsetY + centerY * scale;

    const baseSize = Math.min(displayWidth, displayHeight);
    const radius = baseSize * 0.006; // smaller, tighter dot

    ctx.beginPath();
    ctx.arc(displayX, displayY, radius, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(0, 220, 80, 0.9)";
    ctx.fill();

    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "rgba(0, 255, 120, 0.95)";
    ctx.stroke();
  });
}

async function detectFrame() {
  if (!running || !model || video.readyState < 2) {
    requestAnimationFrame(detectFrame);
    return;
  }

  try {
    const predictions = await model.detect(video, 6);
    drawCenters(predictions);
  } catch (err) {
    console.error("Detection error:", err);
  }

  requestAnimationFrame(detectFrame);
}

async function main() {
  await setupCamera();
  await tf.ready();
  await loadModel();

  running = true;
  detectFrame();
}

main().catch((e) => console.error(e));