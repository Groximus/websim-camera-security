import * as tf from "@tensorflow/tfjs";
import * as cocoSsd from "@tensorflow-models/coco-ssd";

const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d", { willReadFrequently: false });
const lineToolBtn = document.getElementById("line-tool-btn");
const counterEl = document.getElementById("counter");

let model = null;
let stream = null;
let running = false;

let lineToolActive = false;
let linePoints = [];
let lineSegment = null; // { p1: {x,y}, p2: {x,y} }
let crossings = 0;
let personsOnLine = new Set();
let lastCountTimeById = new Map();
let lastCountInfoById = new Map(); // id -> { x, y, minMove, areaSize }
let previousDetections = []; // [{ id, x, y }]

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

function updateCounterDisplay() {
  if (counterEl) {
    counterEl.textContent = `Count: ${crossings}`;
  }
}

function getCanvasCoordinates(evt) {
  const rect = overlay.getBoundingClientRect();
  const clientX =
    evt.touches && evt.touches.length ? evt.touches[0].clientX : evt.clientX;
  const clientY =
    evt.touches && evt.touches.length ? evt.touches[0].clientY : evt.clientY;

  const xNorm = (clientX - rect.left) / rect.width;
  const yNorm = (clientY - rect.top) / rect.height;

  const x = xNorm * video.videoWidth;
  const y = yNorm * video.videoHeight;
  return { x, y };
}

function handleLineToolPointer(evt) {
  if (!lineToolActive) return;
  evt.preventDefault();

  const point = getCanvasCoordinates(evt);
  if (!point) return;

  linePoints.push(point);

  if (linePoints.length === 2) {
    lineSegment = {
      p1: linePoints[0],
      p2: linePoints[1]
    };
    linePoints = [];
    personsOnLine.clear();
    lineToolActive = false;
    lineToolBtn.classList.remove("active");
    overlay.style.cursor = "default";
  }
}

function setupLineTool() {
  if (!lineToolBtn) return;

  lineToolBtn.addEventListener("click", () => {
    lineToolActive = !lineToolActive;
    linePoints = [];
    personsOnLine.clear();

    if (lineToolActive) {
      lineSegment = null;
      lineToolBtn.classList.add("active");
      overlay.style.cursor = "crosshair";
    } else {
      lineToolBtn.classList.remove("active");
      overlay.style.cursor = "default";
    }
  });

  overlay.addEventListener("click", handleLineToolPointer);
  overlay.addEventListener("touchstart", handleLineToolPointer, {
    passive: false
  });
}

window.addEventListener("resize", () => {
  resizeCanvas();
});

async function loadModel() {
  model = await cocoSsd.load({ base: "lite_mobilenet_v2" });
}

function pointToSegmentDistance(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  if (dx === 0 && dy === 0) {
    const ddx = px - x1;
    const ddy = py - y1;
    return Math.sqrt(ddx * ddx + ddy * ddy);
  }
  const t =
    ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy);
  const clampedT = Math.max(0, Math.min(1, t));
  const projX = x1 + clampedT * dx;
  const projY = y1 + clampedT * dy;
  const ddx = px - projX;
  const ddy = py - projY;
  return Math.sqrt(ddx * ddx + ddy * ddy);
}

function drawLineIfAny() {
  if (!lineSegment) return;

  const { p1, p2 } = lineSegment;
  ctx.beginPath();
  ctx.moveTo(p1.x, p1.y);
  ctx.lineTo(p2.x, p2.y);
  ctx.lineWidth = 12;
  ctx.strokeStyle = "rgba(0, 180, 255, 0.9)";
  ctx.stroke();
}

function drawCenters(predictions) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  const videoWidth = video.videoWidth;
  const videoHeight = video.videoHeight;

  if (!videoWidth || !videoHeight) return;

  const dpr = window.devicePixelRatio || 1;

  const personPredictions = predictions.filter((p) => p.class === "person");
  const currentlyOnLine = new Set();

  // Build current centers
  const current = personPredictions.map((p) => {
    const [x, y, width, height] = p.bbox;
    const centerX = x + width / 2;
    const centerY = y + height / 2;
    return { prediction: p, x: centerX, y: centerY, id: null };
  });

  // Assign IDs by proximity to previousDetections
  if (previousDetections.length === 0) {
    current.forEach((c, i) => {
      c.id = i + 1;
    });
  } else {
    const usedPrev = new Set();

    // Greedy nearest-neighbor matching
    current.forEach((c) => {
      let bestIdx = -1;
      let bestDistSq = Infinity;
      previousDetections.forEach((prev, idx) => {
        if (usedPrev.has(idx)) return;
        const dx = c.x - prev.x;
        const dy = c.y - prev.y;
        const distSq = dx * dx + dy * dy;
        if (distSq < bestDistSq) {
          bestDistSq = distSq;
          bestIdx = idx;
        }
      });
      if (bestIdx >= 0) {
        usedPrev.add(bestIdx);
        c.id = previousDetections[bestIdx].id;
      }
    });

    // Any remaining without id get new ids after the max previous id
    let maxPrevId =
      previousDetections.length > 0
        ? Math.max(...previousDetections.map((p) => p.id))
        : 0;
    current.forEach((c) => {
      if (c.id == null) {
        maxPrevId += 1;
        c.id = maxPrevId;
      }
    });
  }

  // Normalize IDs so they are 1..N for the number of persons this frame
  const uniqueIds = Array.from(new Set(current.map((c) => c.id))).sort(
    (a, b) => a - b
  );
  const idRemap = new Map();
  uniqueIds.forEach((oldId, idx) => {
    idRemap.set(oldId, idx + 1);
  });
  current.forEach((c) => {
    c.id = idRemap.get(c.id);
  });

  // Remap cooldown / no-count info maps to new IDs
  const newLastCountTimeById = new Map();
  lastCountTimeById.forEach((value, oldId) => {
    const newId = idRemap.get(oldId);
    if (newId != null) {
      newLastCountTimeById.set(newId, value);
    }
  });
  lastCountTimeById = newLastCountTimeById;

  const newLastCountInfoById = new Map();
  lastCountInfoById.forEach((value, oldId) => {
    const newId = idRemap.get(oldId);
    if (newId != null) {
      newLastCountInfoById.set(newId, value);
    }
  });
  lastCountInfoById = newLastCountInfoById;

  // Update previousDetections for next frame
  previousDetections = current.map((c) => ({
    id: c.id,
    x: c.x,
    y: c.y
  }));

  // Now draw everything using the stabilized IDs
  current.forEach((c) => {
    const { x: centerX, y: centerY, id } = c;

    const radius =
      (Math.max(videoWidth, videoHeight) * 0.0025 + 1) * dpr * 3.5;

    // Draw "no count" area if this ID has a last counted position
    const lastInfo = lastCountInfoById.get(id);
    if (lastInfo) {
      const { x: lx, y: ly, areaSize } = lastInfo;
      const half = areaSize / 2;
      ctx.beginPath();
      ctx.lineWidth = 2 * dpr;
      ctx.strokeStyle = "rgba(80, 160, 255, 0.9)";
      ctx.rect(lx - half, ly - half, areaSize, areaSize);
      ctx.stroke();
    }

    // Check line crossing
    const key = `${Math.round(centerX)}:${Math.round(centerY)}`;
    let nearLine = false;
    if (lineSegment) {
      const { p1, p2 } = lineSegment;
      const dist = pointToSegmentDistance(
        centerX,
        centerY,
        p1.x,
        p1.y,
        p2.x,
        p2.y
      );
      const threshold = radius * 1.4;
      if (dist <= threshold) {
        nearLine = true;
      }
    }

    if (nearLine) {
      currentlyOnLine.add(key);
      if (!personsOnLine.has(key)) {
        const now = performance.now();
        const lastTime = lastCountTimeById.get(id) || 0;

        // Check minimum movement from the last counted position
        const lastInfoForMove = lastCountInfoById.get(id);
        let movedEnough = true;
        if (lastInfoForMove) {
          const dx = centerX - lastInfoForMove.x;
          const dy = centerY - lastInfoForMove.y;
          const distSq = dx * dx + dy * dy;
          if (distSq < lastInfoForMove.minMove * lastInfoForMove.minMove) {
            movedEnough = false;
          }
        }

        if (now - lastTime >= 2000 && movedEnough) {
          personsOnLine.add(key);
          crossings += 1;
          lastCountTimeById.set(id, now);

          // Store last counted position and "no count" area size
          const areaSize = radius * 4;
          const minMove = radius * 2;
          lastCountInfoById.set(id, {
            x: centerX,
            y: centerY,
            minMove,
            areaSize
          });

          updateCounterDisplay();
        }
      }
    }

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

    ctx.lineWidth = 3 * dpr;
    ctx.strokeStyle = "rgba(0, 0, 0, 0.8)";
    ctx.strokeText(label, labelX, labelY);

    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, labelX, labelY);
  });

  // Remove persons that are no longer on the line
  personsOnLine.forEach((key) => {
    if (!currentlyOnLine.has(key)) {
      personsOnLine.delete(key);
    }
  });

  // Draw line on top
  drawLineIfAny();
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

  setupLineTool();
  updateCounterDisplay();

  running = true;
  detectFrame();
}

main().catch((e) => console.error(e));