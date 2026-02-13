import * as tf from "@tensorflow/tfjs";
import * as cocoSsd from "@tensorflow-models/coco-ssd";

const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d", { willReadFrequently: false });
const lineToolBtn = document.getElementById("line-tool-btn");
const eraseToolBtn = document.getElementById("erase-tool-btn");
const topButtons = document.getElementById("top-buttons");
const counterContainerEl = document.getElementById("counter");
const newLineToolBtn = document.getElementById("new-line-tool-btn");
const deleteLineToolBtn = document.getElementById("delete-line-tool-btn");
const deviceCameraBtn = document.getElementById("device-camera-btn");
const youtubeLiveBtn = document.getElementById("youtube-live-btn");
const youtubeFrame = document.getElementById("youtube-frame");

let model = null;
let stream = null;
let running = false;
let currentSource = "camera"; // "camera" or "youtube"

// Line tools and line placement
const lineTools = []; // { id, color, crossings, personsOnLine, lastCountTimeById, lastCountInfoById }
let activeToolId = 1;
let lineToolActive = false;
let eraseToolActive = false;
let linePoints = [];
let lineSegments = []; // array of { p1: {x,y}, p2: {x,y}, toolId }
let hoveredLine = { index: -1, toolId: null };
const toolButtons = new Map();
const toolColors = [
  "#00B4FF",
  "#FFB400",
  "#FF4080",
  "#40FF80",
  "#FF7040",
  "#A040FF",
  "#40E0D0"
];

// ID / tracking
let personsOnLineGlobalKeyCounter = 0;
let idRegions = new Map(); // id -> { x, y, width, height, lastSeen }
let nextPersonId = 1;
let freeIds = []; // pool of reusable IDs whose purple regions have expired

// Durations & cooldown (global for all tools)
let detectionDurationMs = 3000; // ms the blue "no count" square stays active
let purpleRegionDurationMs = 5000; // ms the purple ID region stays after last seen
let lineCooldownMs = 2000; // ms cooldown between counts per ID

// UI-controlled sizing parameters
let purpleSizeMultiplier = 4; // controls purple rectangle size
let lineWidth = 12; // controls main line width
let dotSizeMultiplier = 3.5; // controls dot radius scaling
let detectionSquareMultiplier = 4; // controls blue "no count" square size

// Detection configuration tuned for far-away full bodies
const detectionConfig = {
  baseCanvasWidth: 640,
  baseCanvasHeight: 360,
  // Higher max detections because we aggregate across tiles
  maxDetectionsPerTile: 5,
  scoreThreshold: 0.35,
  iouThreshold: 0.4,
  // Multi-scale tiles: full frame + coarse grid crops for zoomed-in views
  gridRows: 2,
  gridCols: 2,
  gridOverlap: 0.25
};

let offscreenCanvas = null;
let offscreenCtx = null;

function ensureOffscreenCanvas() {
  if (!offscreenCanvas) {
    offscreenCanvas = document.createElement("canvas");
    offscreenCanvas.width = detectionConfig.baseCanvasWidth;
    offscreenCanvas.height = detectionConfig.baseCanvasHeight;
    offscreenCtx = offscreenCanvas.getContext("2d", {
      willReadFrequently: false
    });
    offscreenCtx.imageSmoothingEnabled = true;
  }
}

function stopMediaStream(s) {
  if (!s) return;
  s.getTracks().forEach((t) => {
    try {
      t.stop();
    } catch (e) {
      console.warn("Error stopping track", e);
    }
  });
}

async function setupCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    console.error("Camera not supported");
    return;
  }

  try {
    const cameraStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "environment",
        width: { ideal: 1920 },
        height: { ideal: 1080 }
      },
      audio: false
    });

    stopMediaStream(stream);
    stream = cameraStream;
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

async function setupScreenCapture() {
  if (
    !navigator.mediaDevices ||
    typeof navigator.mediaDevices.getDisplayMedia !== "function"
  ) {
    console.error(
      "Screen capture (getDisplayMedia) is not supported in this browser."
    );
    return;
  }

  try {
    const displayStream = await navigator.mediaDevices.getDisplayMedia({
      video: {
        frameRate: { ideal: 30, max: 60 }
      },
      audio: false
    });

    stopMediaStream(stream);
    stream = displayStream;
    video.srcObject = stream;

    return new Promise((resolve) => {
      video.onloadedmetadata = () => {
        resizeCanvas();
        resolve();
      };
    });
  } catch (err) {
    console.error("Error accessing screen capture:", err);
  }
}

function resizeCanvas() {
  const dpr = window.devicePixelRatio || 1;

  if (!video.videoWidth || !video.videoHeight) return;

  overlay.width = video.videoWidth * dpr;
  overlay.height = video.videoHeight * dpr;

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function renderCounters() {
  if (!counterContainerEl) return;
  if (lineTools.length === 0) {
    counterContainerEl.textContent = "";
    return;
  }
  const parts = lineTools.map(
    (tool) =>
      `<span style="color:${tool.color}">Count ${tool.id}: ${tool.crossings}</span>`
  );
  counterContainerEl.innerHTML = parts.join("&nbsp;&nbsp;&nbsp;");
}

function getActiveTool() {
  return lineTools.find((t) => t.id === activeToolId) || lineTools[0];
}

function setActiveTool(toolId) {
  activeToolId = toolId;

  // Update active state of the small tool selector buttons
  toolButtons.forEach((btn, id) => {
    if (id === toolId) {
      btn.classList.add("active-tool");
    } else {
      btn.classList.remove("active-tool");
    }
  });

  // Update the main line tool button label to match the selected tool
  if (lineToolBtn) {
    lineToolBtn.textContent = `Line tool ${toolId}`;
  }
}

function createToolButton(tool) {
  if (!topButtons) return;
  const btn = document.createElement("button");
  btn.type = "button";
  btn.textContent = `Tool ${tool.id}`;
  btn.classList.add("line-tool-selector");
  btn.style.borderBottom = `3px solid ${tool.color}`;
  btn.style.color = tool.color;
  topButtons.appendChild(btn);
  toolButtons.set(tool.id, btn);

  btn.addEventListener("click", () => {
    setActiveTool(tool.id);
    // turning off drawing/erase modes when switching tools keeps it simple
    lineToolActive = false;
    eraseToolActive = false;
    if (lineToolBtn) lineToolBtn.classList.remove("active");
    if (eraseToolBtn) eraseToolBtn.classList.remove("active");
    overlay.style.cursor = "default";
  });
}

function getCanvasCoordinates(evt) {
  const rect = overlay.getBoundingClientRect();
  const clientX =
    evt.touches && evt.touches.length ? evt.touches[0].clientX : evt.clientX;
  const clientY =
    evt.touches && evt.touches.length ? evt.touches[0].clientY : evt.clientY;

  const xInElement = clientX - rect.left;
  const yInElement = clientY - rect.top;

  const videoWidth = video.videoWidth;
  const videoHeight = video.videoHeight;
  if (!videoWidth || !videoHeight) return null;

  const scale = Math.max(rect.width / videoWidth, rect.height / videoHeight);
  const displayedWidth = videoWidth * scale;
  const displayedHeight = videoHeight * scale;
  const offsetX = (rect.width - displayedWidth) / 2;
  const offsetY = (rect.height - displayedHeight) / 2;

  const x = (xInElement - offsetX) / scale;
  const y = (yInElement - offsetY) / scale;

  return { x, y };
}

function handleLineToolPointer(evt) {
  if (!lineToolActive) return;
  evt.preventDefault();

  const point = getCanvasCoordinates(evt);
  if (!point) return;

  linePoints.push(point);

  if (linePoints.length === 2) {
    const newSegment = {
      p1: linePoints[0],
      p2: linePoints[1],
      toolId: activeToolId
    };
    lineSegments.push(newSegment);
    linePoints = [];
    const tool = getActiveTool();
    if (tool) {
      tool.personsOnLine.clear();
    }
    lineToolActive = false;
    lineToolBtn.classList.remove("active");
    overlay.style.cursor = "default";
  }
}

function setupLineTool() {
  if (lineToolBtn) {
    lineToolBtn.addEventListener("click", () => {
      lineToolActive = !lineToolActive;
      if (lineToolActive) {
        eraseToolActive = false;
        if (eraseToolBtn) eraseToolBtn.classList.remove("active");
        linePoints = [];
        const tool = getActiveTool();
        if (tool) {
          tool.personsOnLine.clear();
        }
        overlay.style.cursor = "crosshair";
        lineToolBtn.classList.add("active");
      } else {
        lineToolBtn.classList.remove("active");
        overlay.style.cursor = "default";
      }
    });
  }

  if (eraseToolBtn) {
    eraseToolBtn.addEventListener("click", () => {
      eraseToolActive = !eraseToolActive;
      hoveredLine.index = -1;
      hoveredLine.toolId = null;
      if (eraseToolActive) {
        lineToolActive = false;
        linePoints = [];
        if (lineToolBtn) lineToolBtn.classList.remove("active");
        overlay.style.cursor = "pointer";
        eraseToolBtn.classList.add("active");
      } else {
        overlay.style.cursor = "default";
        eraseToolBtn.classList.remove("active");
      }
    });
  }

  overlay.addEventListener("click", (evt) => {
    if (lineToolActive) {
      handleLineToolPointer(evt);
    } else if (eraseToolActive) {
      if (hoveredLine.index >= 0 && hoveredLine.index < lineSegments.length) {
        const removed = lineSegments.splice(hoveredLine.index, 1)[0];
        hoveredLine.index = -1;
        hoveredLine.toolId = null;
        const tool = lineTools.find((t) => t.id === removed.toolId);
        if (tool) {
          tool.personsOnLine.clear();
        }
      }
    }
  });

  overlay.addEventListener(
    "touchstart",
    (evt) => {
      if (lineToolActive) {
        handleLineToolPointer(evt);
      }
    },
    {
      passive: false
    }
  );

  overlay.addEventListener("mousemove", (evt) => {
    if (!eraseToolActive || lineSegments.length === 0) {
      if (hoveredLine.index !== -1) {
        hoveredLine.index = -1;
        hoveredLine.toolId = null;
      }
      return;
    }
    const point = getCanvasCoordinates(evt);
    if (!point) return;

    const { x, y } = point;
    let nearestIndex = -1;
    let nearestDist = Infinity;

    for (let i = 0; i < lineSegments.length; i++) {
      const seg = lineSegments[i];
      const dist = pointToSegmentDistance(
        x,
        y,
        seg.p1.x,
        seg.p1.y,
        seg.p2.x,
        seg.p2.y
      );
      if (dist < nearestDist) {
        nearestDist = dist;
        nearestIndex = i;
      }
    }

    const threshold = 20;
    if (nearestDist <= threshold) {
      hoveredLine.index = nearestIndex;
      hoveredLine.toolId = lineSegments[nearestIndex].toolId;
    } else {
      hoveredLine.index = -1;
      hoveredLine.toolId = null;
    }
  });
}

window.addEventListener("resize", () => {
  resizeCanvas();
});

async function loadModel() {
  // Use the heavier, more accurate backbone for better far-range detection
  model = await cocoSsd.load({ base: "mobilenet_v2" });
}

async function setSource(source) {
  currentSource = source;

  if (deviceCameraBtn && youtubeLiveBtn) {
    if (source === "camera") {
      deviceCameraBtn.classList.add("active-source");
      youtubeLiveBtn.classList.remove("active-source");
    } else {
      youtubeLiveBtn.classList.add("active-source");
      deviceCameraBtn.classList.remove("active-source");
    }
  }

  // Always render overlay on top of the active video element
  if (video) video.style.display = "block";
  if (overlay) overlay.style.display = "block";
  // Hide the iframe to avoid recursive capture / confusion
  if (youtubeFrame) youtubeFrame.style.display = "none";

  if (source === "camera") {
    await setupCamera();
  } else if (source === "youtube") {
    // Use screen capture as a robust workaround to get frames from YouTube Live.
    await setupScreenCapture();
  }
}

function pointToSegmentDistance(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  if (dx === 0 && dy === 0) {
    const ddx = px - x1;
    const ddy = py - y1;
    return Math.sqrt(ddx * ddx + ddy * ddy);
  }
  const t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy);
  const clampedT = Math.max(0, Math.min(1, t));
  const projX = x1 + clampedT * dx;
  const projY = y1 + clampedT * dy;
  const ddx = px - projX;
  const ddy = py - projY;
  return Math.sqrt(ddx * ddx + ddy * ddy);
}

function drawLinesIfAny() {
  if (lineSegments && lineSegments.length > 0) {
    lineSegments.forEach((segment, index) => {
      const { p1, p2, toolId } = segment;
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.lineWidth = lineWidth;

      const tool = lineTools.find((t) => t.id === toolId);
      const baseColor = tool ? tool.color : "#00B4FF";

      if (
        eraseToolActive &&
        index === hoveredLine.index &&
        hoveredLine.toolId === toolId
      ) {
        ctx.strokeStyle = "rgba(255, 80, 80, 0.7)";
      } else {
        ctx.strokeStyle = baseColor;
      }
      ctx.stroke();
    });
  }

  // Draw placeholder for the first point when placing a new line
  if (lineToolActive && linePoints.length === 1) {
    const dpr = window.devicePixelRatio || 1;
    const { x, y } = linePoints[0];
    const radius = Math.max(4, lineWidth * 0.4);

    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(0, 180, 255, 0.4)";
    ctx.fill();

    ctx.lineWidth = 2 * dpr;
    ctx.strokeStyle = "rgba(0, 180, 255, 0.9)";
    ctx.stroke();
  }
}

// --- Multi-scale, security-camera-style detection utilities ---

/**
 * Build a list of crops (in video pixel coordinates) that cover the frame
 * with some overlap so far-away people occupy more of each crop.
 */
function buildDetectionCrops(videoWidth, videoHeight) {
  const crops = [];

  // Always include the full frame as a coarse pass
  crops.push({
    x: 0,
    y: 0,
    width: videoWidth,
    height: videoHeight,
    scaleTag: "full"
  });

  const rows = detectionConfig.gridRows;
  const cols = detectionConfig.gridCols;
  const overlap = detectionConfig.gridOverlap;

  const tileWidth = videoWidth / cols;
  const tileHeight = videoHeight / rows;
  const stepX = tileWidth * (1 - overlap);
  const stepY = tileHeight * (1 - overlap);

  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      const startX = Math.max(
        0,
        Math.min(videoWidth - tileWidth, col * stepX)
      );
      const startY = Math.max(
        0,
        Math.min(videoHeight - tileHeight, row * stepY)
      );
      crops.push({
        x: startX,
        y: startY,
        width: tileWidth,
        height: tileHeight,
        scaleTag: `grid-${row}-${col}`
      });
    }
  }

  return crops;
}

/**
 * Basic IoU between two [x, y, w, h] boxes in the same coordinate space.
 */
function iou(boxA, boxB) {
  const [ax, ay, aw, ah] = boxA;
  const [bx, by, bw, bh] = boxB;

  const x1 = Math.max(ax, bx);
  const y1 = Math.max(ay, by);
  const x2 = Math.min(ax + aw, bx + bw);
  const y2 = Math.min(ay + ah, by + bh);

  const interW = Math.max(0, x2 - x1);
  const interH = Math.max(0, y2 - y1);
  const interArea = interW * interH;

  if (interArea <= 0) return 0;

  const areaA = aw * ah;
  const areaB = bw * bh;
  return interArea / (areaA + areaB - interArea);
}

/**
 * Non-maximum suppression for global predictions to avoid duplicates
 * from overlapping tiles and full-frame detection.
 */
function nonMaxSuppression(predictions) {
  const sorted = [...predictions].sort((a, b) => b.score - a.score);
  const kept = [];

  for (let i = 0; i < sorted.length; i++) {
    const candidate = sorted[i];
    let shouldKeep = true;

    for (let j = 0; j < kept.length; j++) {
      const existing = kept[j];
      if (iou(candidate.bbox, existing.bbox) > detectionConfig.iouThreshold) {
        shouldKeep = false;
        break;
      }
    }

    if (shouldKeep) {
      kept.push(candidate);
    }
  }

  return kept;
}

/**
 * Run multi-scale tiled detection on the current video frame, returning
 * a merged list of predictions in *video coordinate space*.
 */
async function runMultiScaleDetection() {
  if (!model || video.readyState < 2) return [];

  const videoWidth = video.videoWidth;
  const videoHeight = video.videoHeight;
  if (!videoWidth || !videoHeight) return [];

  ensureOffscreenCanvas();

  const canvasW = detectionConfig.baseCanvasWidth;
  const canvasH = detectionConfig.baseCanvasHeight;

  const crops = buildDetectionCrops(videoWidth, videoHeight);
  const allPredictionsGlobal = [];

  for (let i = 0; i < crops.length; i++) {
    const crop = crops[i];
    const { x, y, width, height } = crop;

    // Draw the crop into the offscreen canvas, scaled to a canonical size
    offscreenCtx.save();
    offscreenCtx.clearRect(0, 0, canvasW, canvasH);

    // Mild contrast enhancement to help distant silhouettes
    offscreenCtx.filter = "contrast(115%) brightness(105%)";
    offscreenCtx.drawImage(
      video,
      x,
      y,
      width,
      height,
      0,
      0,
      canvasW,
      canvasH
    );
    offscreenCtx.restore();

    // Run detection on this zoomed region
    let tilePredictions = [];
    try {
      tilePredictions = await model.detect(
        offscreenCanvas,
        detectionConfig.maxDetectionsPerTile
      );
    } catch (err) {
      console.error("Detection error on tile:", err);
      continue;
    }

    const scaleX = width / canvasW;
    const scaleY = height / canvasH;

    for (let p of tilePredictions) {
      if (p.class !== "person") continue;
      if (p.score < detectionConfig.scoreThreshold) continue;

      const [bx, by, bw, bh] = p.bbox;

      const globalX = x + bx * scaleX;
      const globalY = y + by * scaleY;
      const globalW = bw * scaleX;
      const globalH = bh * scaleY;

      allPredictionsGlobal.push({
        ...p,
        bbox: [globalX, globalY, globalW, globalH],
        _tile: crop.scaleTag
      });
    }
  }

  if (allPredictionsGlobal.length === 0) return [];

  return nonMaxSuppression(allPredictionsGlobal);
}

function drawCenters(predictions) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  const videoWidth = video.videoWidth;
  const videoHeight = video.videoHeight;
  if (!videoWidth || !videoHeight) return;

  const dpr = window.devicePixelRatio || 1;
  const nowTime = performance.now();

  const personPredictions = predictions.filter((p) => p.class === "person");

  // Build current centers
  const current = personPredictions.map((p) => {
    const [x, y, width, height] = p.bbox;
    const centerX = x + width / 2;
    const centerY = y + height / 2;
    return { prediction: p, x: centerX, y: centerY, id: null };
  });

  // Assign IDs based on staying inside existing ID regions
  const usedIds = new Set();
  current.forEach((c) => {
    let bestId = null;
    let bestDistSq = Infinity;

    idRegions.forEach((region, id) => {
      if (usedIds.has(id)) return;
      if (nowTime - region.lastSeen > purpleRegionDurationMs) return;

      const halfW = region.width / 2;
      const halfH = region.height / 2;
      const dx = c.x - region.x;
      const dy = c.y - region.y;

      if (Math.abs(dx) <= halfW && Math.abs(dy) <= halfH) {
        const distSq = dx * dx + dy * dy;
        if (distSq < bestDistSq) {
          bestDistSq = distSq;
          bestId = id;
        }
      }
    });

    if (bestId == null) {
      if (freeIds.length > 0) {
        let minIndex = 0;
        let minValue = freeIds[0];
        for (let i = 1; i < freeIds.length; i++) {
          if (freeIds[i] < minValue) {
            minValue = freeIds[i];
            minIndex = i;
          }
        }
        bestId = minValue;
        freeIds.splice(minIndex, 1);
      } else {
        bestId = nextPersonId++;
      }
    }

    usedIds.add(bestId);
    c.id = bestId;
  });

  // Prepare new regions for this frame
  const newIdRegions = new Map();

  // For tracking current "on line" status per tool
  const newCurrentlyOnLineByTool = new Map();
  lineTools.forEach((tool) => {
    newCurrentlyOnLineByTool.set(tool.id, new Set());
  });

  // Draw per-person items and handle counting
  current.forEach((c) => {
    const { x: centerX, y: centerY, id } = c;

    const radius =
      (Math.max(videoWidth, videoHeight) * 0.0025 + 1) * dpr * dotSizeMultiplier;

    // Purple region around this dot used for ID consistency
    const regionHalfSize = radius * purpleSizeMultiplier;
    newIdRegions.set(id, {
      x: centerX,
      y: centerY,
      width: regionHalfSize * 2,
      height: regionHalfSize * 2,
      lastSeen: nowTime
    });

    // Draw "no count" areas for this ID for each tool (blue squares)
    lineTools.forEach((tool) => {
      const lastInfo = tool.lastCountInfoById.get(id);
      if (lastInfo) {
        if (nowTime - lastInfo.createdAt <= detectionDurationMs) {
          const { x: lx, y: ly, areaSize } = lastInfo;
          const half = areaSize / 2;
          ctx.beginPath();
          ctx.lineWidth = 2 * dpr;
          ctx.strokeStyle = "rgba(80, 160, 255, 0.9)";
          ctx.rect(lx - half, ly - half, areaSize, areaSize);
          ctx.stroke();
        } else {
          tool.lastCountInfoById.delete(id);
        }
      }
    });

    // Draw purple rectangle for ID region around the dot
    ctx.beginPath();
    ctx.lineWidth = 2 * dpr;
    ctx.strokeStyle = "rgba(180, 80, 255, 0.95)";
    ctx.rect(
      centerX - regionHalfSize,
      centerY - regionHalfSize,
      regionHalfSize * 2,
      regionHalfSize * 2
    );
    ctx.stroke();

    // Determine which tools this person is near a line for
    const nearToolIds = new Set();
    if (lineSegments && lineSegments.length > 0) {
      const threshold = radius * 1.4;
      for (let i = 0; i < lineSegments.length; i++) {
        const seg = lineSegments[i];
        const dist = pointToSegmentDistance(
          centerX,
          centerY,
          seg.p1.x,
          seg.p1.y,
          seg.p2.x,
          seg.p2.y
        );
        if (dist <= threshold) {
          nearToolIds.add(seg.toolId);
        }
      }
    }

    // Counting per tool
    lineTools.forEach((tool) => {
      const presenceKey = `${id}:${tool.id}`;
      const currentlySet = newCurrentlyOnLineByTool.get(tool.id);

      if (nearToolIds.has(tool.id)) {
        currentlySet.add(presenceKey);
        if (!tool.personsOnLine.has(presenceKey)) {
          const now = nowTime;
          const lastTime = tool.lastCountTimeById.get(id) || 0;

          let movedEnough = true;
          const lastInfoForMove = tool.lastCountInfoById.get(id);
          if (
            lastInfoForMove &&
            nowTime - lastInfoForMove.createdAt <= detectionDurationMs
          ) {
            const dx = centerX - lastInfoForMove.x;
            const dy = centerY - lastInfoForMove.y;
            const distSq = dx * dx + dy * dy;
            if (distSq < lastInfoForMove.minMove * lastInfoForMove.minMove) {
              movedEnough = false;
            }
          }

          if (now - lastTime >= lineCooldownMs && movedEnough) {
            tool.personsOnLine.add(presenceKey);
            tool.crossings += 1;
            tool.lastCountTimeById.set(id, now);

            const areaSize = radius * detectionSquareMultiplier;
            const minMove = radius * 2;
            tool.lastCountInfoById.set(id, {
              x: centerX,
              y: centerY,
              minMove,
              areaSize,
              createdAt: now
            });

            renderCounters();
          }
        }
      }
    });

    // Draw the dot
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

  // Draw lingering purple regions
  idRegions.forEach((region, id) => {
    if (newIdRegions.has(id)) return;
    if (nowTime - region.lastSeen > purpleRegionDurationMs) return;

    newIdRegions.set(id, region);

    const { x, y, width, height } = region;
    ctx.beginPath();
    ctx.lineWidth = 2 * dpr;
    ctx.strokeStyle = "rgba(180, 80, 255, 0.5)";
    ctx.rect(x - width / 2, y - height / 2, width, height);
    ctx.stroke();
  });

  // Release IDs whose regions expired
  idRegions.forEach((region, id) => {
    if (newIdRegions.has(id)) return;
    if (nowTime - region.lastSeen <= purpleRegionDurationMs) return;
    if (!freeIds.includes(id)) {
      freeIds.push(id);
    }
  });

  // Update personsOnLine sets based on current frame
  lineTools.forEach((tool) => {
    const currentlySet = newCurrentlyOnLineByTool.get(tool.id);
    const toRemove = [];
    tool.personsOnLine.forEach((key) => {
      if (!currentlySet.has(key)) {
        toRemove.push(key);
      }
    });
    toRemove.forEach((key) => tool.personsOnLine.delete(key));
  });

  idRegions = newIdRegions;

  drawLinesIfAny();
}

async function detectFrame() {
  if (!running || !model || video.readyState < 2) {
    requestAnimationFrame(detectFrame);
    return;
  }

  try {
    const predictions = await runMultiScaleDetection();
    drawCenters(predictions);
  } catch (err) {
    console.error("Detection error:", err);
  }

  requestAnimationFrame(detectFrame);
}

function setupLineToolManagement() {
  // Initial tool
  const firstColor = toolColors[0 % toolColors.length];
  const firstTool = {
    id: 1,
    color: firstColor,
    crossings: 0,
    personsOnLine: new Set(),
    lastCountTimeById: new Map(),
    lastCountInfoById: new Map()
  };
  lineTools.push(firstTool);
  createToolButton(firstTool);
  setActiveTool(1);
  renderCounters();

  if (newLineToolBtn) {
    newLineToolBtn.addEventListener("click", () => {
      const newId = lineTools.length + 1;
      const color = toolColors[(newId - 1) % toolColors.length];
      const tool = {
        id: newId,
        color,
        crossings: 0,
        personsOnLine: new Set(),
        lastCountTimeById: new Map(),
        lastCountInfoById: new Map()
      };
      lineTools.push(tool);
      createToolButton(tool);
      setActiveTool(newId);
      lineToolActive = false;
      if (lineToolBtn) lineToolBtn.classList.remove("active");
      overlay.style.cursor = "default";
      renderCounters();
    });
  }

  if (deleteLineToolBtn) {
    deleteLineToolBtn.addEventListener("click", () => {
      if (lineTools.length <= 1) {
        return; // always keep at least one line tool
      }
      const removed = lineTools.pop();
      // Remove all segments belonging to this tool
      lineSegments = lineSegments.filter((seg) => seg.toolId !== removed.id);
      hoveredLine.index = -1;
      hoveredLine.toolId = null;

      // Remove its button
      const btn = toolButtons.get(removed.id);
      if (btn && btn.parentNode) {
        btn.parentNode.removeChild(btn);
      }
      toolButtons.delete(removed.id);

      // Switch active tool to the last remaining
      const lastTool = lineTools[lineTools.length - 1];
      setActiveTool(lastTool.id);
      lineToolActive = false;
      if (lineToolBtn) lineToolBtn.classList.remove("active");
      overlay.style.cursor = "default";
      renderCounters();
    });
  }
}

async function main() {
  await tf.ready();
  await loadModel();

  setupLineToolManagement();
  setupLineTool();

  // Hook up slider controls
  const purpleSizeInput = document.getElementById("purple-size");
  const lineWidthInput = document.getElementById("line-width");
  const dotSizeInput = document.getElementById("dot-size");
  const squareSizeInput = document.getElementById("square-size");
  const detectionDurationInput = document.getElementById("detection-duration");
  const purpleDurationInput = document.getElementById("purple-duration");
  const lineCooldownInput = document.getElementById("line-cooldown");
  const resetCounterBtn = document.getElementById("reset-counter-btn");
  const deleteLinesBtn = document.getElementById("delete-lines-btn");

  const purpleSizeValueEl = document.getElementById("purple-size-value");
  const lineWidthValueEl = document.getElementById("line-width-value");
  const dotSizeValueEl = document.getElementById("dot-size-value");
  const squareSizeValueEl = document.getElementById("square-size-value");
  const detectionDurationValueEl = document.getElementById(
    "detection-duration-value"
  );
  const purpleDurationValueEl = document.getElementById(
    "purple-duration-value"
  );
  const lineCooldownValueEl = document.getElementById("line-cooldown-value");

  if (purpleSizeInput) {
    const update = () => {
      if (purpleSizeValueEl)
        purpleSizeValueEl.textContent = purpleSizeInput.value;
    };
    purpleSizeInput.addEventListener("input", (e) => {
      purpleSizeMultiplier =
        parseFloat(e.target.value) || purpleSizeMultiplier;
      update();
    });
    update();
  }

  if (lineWidthInput) {
    const update = () => {
      if (lineWidthValueEl) lineWidthValueEl.textContent = lineWidthInput.value;
    };
    lineWidthInput.addEventListener("input", (e) => {
      lineWidth = parseFloat(e.target.value) || lineWidth;
      update();
    });
    update();
  }

  if (dotSizeInput) {
    const update = () => {
      if (dotSizeValueEl) dotSizeValueEl.textContent = dotSizeInput.value;
    };
    dotSizeInput.addEventListener("input", (e) => {
      dotSizeMultiplier = parseFloat(e.target.value) || dotSizeMultiplier;
      update();
    });
    update();
  }

  if (squareSizeInput) {
    const update = () => {
      if (squareSizeValueEl)
        squareSizeValueEl.textContent = squareSizeInput.value;
    };
    squareSizeInput.addEventListener("input", (e) => {
      detectionSquareMultiplier =
        parseFloat(e.target.value) || detectionSquareMultiplier;
      update();
    });
    update();
  }

  if (detectionDurationInput) {
    const update = () => {
      if (detectionDurationValueEl)
        detectionDurationValueEl.textContent =
          detectionDurationInput.value;
      detectionDurationMs =
        (parseFloat(detectionDurationInput.value) || 0) * 1000;
    };
    detectionDurationInput.addEventListener("input", () => {
      update();
    });
    update();
  }

  if (purpleDurationInput) {
    const update = () => {
      if (purpleDurationValueEl)
        purpleDurationValueEl.textContent = purpleDurationInput.value;
      purpleRegionDurationMs =
        (parseFloat(purpleDurationInput.value) || 0) * 1000;
    };
    purpleDurationInput.addEventListener("input", () => {
      update();
    });
    update();
  }

  if (lineCooldownInput) {
    const update = () => {
      if (lineCooldownValueEl)
        lineCooldownValueEl.textContent = lineCooldownInput.value;
      lineCooldownMs = (parseFloat(lineCooldownInput.value) || 0) * 1000;
    };
    lineCooldownInput.addEventListener("input", () => {
      update();
    });
    update();
  }

  if (resetCounterBtn) {
    resetCounterBtn.addEventListener("click", () => {
      lineTools.forEach((tool) => {
        tool.crossings = 0;
        tool.personsOnLine.clear();
        tool.lastCountTimeById.clear();
        tool.lastCountInfoById.clear();
      });
      renderCounters();
    });
  }

  if (deleteLinesBtn) {
    deleteLinesBtn.addEventListener("click", () => {
      lineSegments = [];
      hoveredLine.index = -1;
      hoveredLine.toolId = null;
      lineTools.forEach((tool) => {
        tool.personsOnLine.clear();
      });
    });
  }

  // Camera source controls
  if (deviceCameraBtn) {
    deviceCameraBtn.addEventListener("click", () => {
      if (currentSource !== "camera") {
        setSource("camera");
      }
    });
  }
  if (youtubeLiveBtn) {
    youtubeLiveBtn.addEventListener("click", () => {
      if (currentSource !== "youtube") {
        setSource("youtube");
      }
    });
  }

  // Start on camera by default
  setSource("camera");

  running = true;
  detectFrame();
}

main().catch((e) => console.error(e));