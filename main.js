import * as tf from "@tensorflow/tfjs";
import * as cocoSsd from "@tensorflow-models/coco-ssd";

const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d", { willReadFrequently: false });

let model = null;
let stream = null;
let running = false;

// Person re-identification / tracking config
const MAX_TRACK_AGE_MS = 4000; // how long to keep a track without seeing it again
const APPEARANCE_SIM_THRESHOLD = 0.86; // how similar appearance must be to re-associate
const IOU_THRESHOLD = 0.05; // minimum bbox overlap to consider for matching

// Tracked persons store
let trackedPersons = [];
let nextPersonId = 1;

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

function drawCenters(tracked) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  const videoWidth = video.videoWidth;
  const videoHeight = video.videoHeight;

  if (!videoWidth || !videoHeight) return;

  const dpr = window.devicePixelRatio || 1;

  tracked.forEach((track) => {
    const { id, bbox } = track;
    const [x, y, width, height] = bbox;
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

function cosineSimilarity(a, b) {
  const len = Math.min(a.length, b.length);
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i++) {
    const va = a[i];
    const vb = b[i];
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

function iou(bboxA, bboxB) {
  const [ax, ay, aw, ah] = bboxA;
  const [bx, by, bw, bh] = bboxB;

  const ax2 = ax + aw;
  const ay2 = ay + ah;
  const bx2 = bx + bw;
  const by2 = by + bh;

  const interX1 = Math.max(ax, bx);
  const interY1 = Math.max(ay, by);
  const interX2 = Math.min(ax2, bx2);
  const interY2 = Math.min(ay2, by2);

  const interW = Math.max(0, interX2 - interX1);
  const interH = Math.max(0, interY2 - interY1);
  const interArea = interW * interH;

  const areaA = aw * ah;
  const areaB = bw * bh;
  const union = areaA + areaB - interArea;
  if (union <= 0) return 0;
  return interArea / union;
}

function computeAppearanceDescriptor(bbox) {
  const [x, y, width, height] = bbox;

  // Clamp and round to avoid out-of-bounds issues
  const vx = Math.max(0, Math.floor(x));
  const vy = Math.max(0, Math.floor(y));
  const vw = Math.max(1, Math.floor(width));
  const vh = Math.max(1, Math.floor(height));

  // Use a small, fixed spatial resolution for compact descriptor
  const TARGET_SIZE = 32;

  const descriptor = tf.tidy(() => {
    const frame = tf.browser.fromPixels(video);
    const clampedW = Math.min(vw, frame.shape[1] - vx);
    const clampedH = Math.min(vh, frame.shape[0] - vy);

    const cropped = frame.slice([vy, vx, 0], [clampedH, clampedW, 3]);
    const resized = tf.image.resizeBilinear(cropped, [TARGET_SIZE, TARGET_SIZE], true);

    // Convert to float [0,1] and flatten
    const normalized = resized.toFloat().div(255);
    const gray = normalized.mean(2); // grayscale
    const flat = gray.flatten();

    // L2 normalize
    const eps = 1e-8;
    const norm = flat.norm().add(eps);
    const normalizedFlat = flat.div(norm);

    return normalizedFlat.dataSync();
  });

  // Copy out to a regular Float32Array so tensors can be disposed
  return new Float32Array(descriptor);
}

function updateTrackAppearance(track, newDescriptor) {
  // Exponential moving average of appearance to make descriptor robust
  const alpha = 0.4;
  const old = track.descriptor;
  const len = Math.min(old.length, newDescriptor.length);
  const merged = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    merged[i] = alpha * newDescriptor[i] + (1 - alpha) * old[i];
  }
  track.descriptor = merged;
}

function assignPersonIds(predictions, timestamp) {
  const personPredictions = predictions.filter((p) => p.class === "person");

  // Age out tracks that haven't been seen recently
  trackedPersons = trackedPersons.filter(
    (t) => timestamp - t.lastSeenTime <= MAX_TRACK_AGE_MS
  );

  const matches = [];
  const usedTrackIndices = new Set();

  for (const p of personPredictions) {
    const descriptor = computeAppearanceDescriptor(p.bbox);

    let bestTrackIndex = -1;
    let bestScore = -Infinity;

    for (let i = 0; i < trackedPersons.length; i++) {
      if (usedTrackIndices.has(i)) continue;
      const track = trackedPersons[i];

      const overlap = iou(p.bbox, track.bbox);
      if (overlap < IOU_THRESHOLD) continue;

      const sim = cosineSimilarity(descriptor, track.descriptor);
      if (sim > bestScore) {
        bestScore = sim;
        bestTrackIndex = i;
      }
    }

    let track;
    if (bestTrackIndex !== -1 && bestScore >= APPEARANCE_SIM_THRESHOLD) {
      // Re-associate with existing track
      track = trackedPersons[bestTrackIndex];
      usedTrackIndices.add(bestTrackIndex);
      updateTrackAppearance(track, descriptor);
      track.bbox = p.bbox.slice();
      track.lastSeenTime = timestamp;
    } else {
      // New person
      track = {
        id: nextPersonId++,
        descriptor,
        bbox: p.bbox.slice(),
        lastSeenTime: timestamp
      };
      trackedPersons.push(track);
    }

    matches.push({
      id: track.id,
      bbox: track.bbox
    });
  }

  return matches;
}

async function detectFrame() {
  if (!running || !model || video.readyState < 2) {
    requestAnimationFrame(detectFrame);
    return;
  }

  try {
    const predictions = await model.detect(video, 6);
    const now = performance.now();
    const tracked = assignPersonIds(predictions, now);
    drawCenters(tracked);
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