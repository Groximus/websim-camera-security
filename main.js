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
  const dpr = window.devicePixelRatio || 1;

  // Only resize once the video metadata (dimensions) are available
  if (!video.videoWidth || !video.videoHeight) return;

  // Match the canvas internal resolution to the video's intrinsic resolution
  overlay.width = video.videoWidth * dpr;
  overlay.height = video.videoHeight * dpr;

  // Set transform so drawing uses video pixel coordinates
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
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

  const personPredictions = predictions.filter((p) => p.class === "person");

  personPredictions.forEach((p, index) => {
    const id = index + 1;
    const [x, y, width, height] = p.bbox;
    const centerX = x + width / 2;
    const centerY = y + height / 2;

    // Draw directly in video pixel coordinates; canvas is matched to video
    const radius =
      (Math.max(videoWidth, videoHeight) * 0.0025 + 1) * dpr * 0.7;

    // Dot
    ctx.beginPath();
    ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(0, 220, 80, 0.85)";
    ctx.fill();

    ctx.lineWidth = 2 * dpr;
    ctx.strokeStyle = "rgba(0, 255, 120, 0.9)";
    ctx.stroke();

    // ID label
    const label = `ID: ${id}`;
    ctx.font = `${12 * dpr}px system-ui, -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif`;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";

    const labelX = centerX + radius * 1.4;
    const labelY = centerY;

    // Outline for readability
    ctx.lineWidth = 3 * dpr;
    ctx.strokeStyle = "rgba(0, 0, 0, 0.8)";
    ctx.strokeText(label, labelX, labelY);

    // Text fill
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, labelX, labelY);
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