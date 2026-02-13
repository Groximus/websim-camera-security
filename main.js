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
        width: { ideal: 1280 },
        height: { ideal: 720 }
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
  // Use full mobilenet_v2 for better far-distance detection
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

async function performEnhancedDetection() {
  // Create temporary canvas for preprocessing
  const tempCanvas = document.createElement("canvas");
  const tempCtx = tempCanvas.getContext("2d", { willReadFrequently: true });
  
  const videoWidth = video.videoWidth;
  const videoHeight = video.videoHeight;
  
  if (!videoWidth || !videoHeight) return [];
  
  tempCanvas.width = videoWidth;
  tempCanvas.height = videoHeight;
  
  // Draw current video frame
  tempCtx.drawImage(video, 0, 0, videoWidth, videoHeight);
  
  // Advanced preprocessing for security camera scenarios
  const imageData = tempCtx.getImageData(0, 0, videoWidth, videoHeight);
  const data = imageData.data;
  
  // Step 1: Adaptive histogram equalization for better contrast
  const histogram = new Array(256).fill(0);
  for (let i = 0; i < data.length; i += 4) {
    const gray = Math.floor(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
    histogram[gray]++;
  }
  
  const cdf = new Array(256).fill(0);
  cdf[0] = histogram[0];
  for (let i = 1; i < 256; i++) {
    cdf[i] = cdf[i - 1] + histogram[i];
  }
  
  const total = videoWidth * videoHeight;
  const cdfMin = cdf.find(v => v > 0) || 0;
  
  // Step 2: Apply contrast enhancement with adaptive equalization
  const contrastFactor = 1.4;
  const brightnessFactor = 1.2;
  const sharpenStrength = 0.3;
  
  for (let i = 0; i < data.length; i += 4) {
    const gray = Math.floor(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
    const equalized = ((cdf[gray] - cdfMin) / (total - cdfMin)) * 255;
    const boost = (equalized - gray) * 0.3;
    
    // Enhanced contrast and brightness per channel
    data[i] = ((data[i] + boost - 128) * contrastFactor + 128) * brightnessFactor;
    data[i + 1] = ((data[i + 1] + boost - 128) * contrastFactor + 128) * brightnessFactor;
    data[i + 2] = ((data[i + 2] + boost - 128) * contrastFactor + 128) * brightnessFactor;
    
    // Clamp values
    data[i] = Math.min(255, Math.max(0, data[i]));
    data[i + 1] = Math.min(255, Math.max(0, data[i + 1]));
    data[i + 2] = Math.min(255, Math.max(0, data[i + 2]));
  }
  
  // Step 3: Edge sharpening for far-distance detail enhancement
  const sharpened = new Uint8ClampedArray(data.length);
  const width = videoWidth;
  const sharpenKernel = [
    0, -1, 0,
    -1, 5, -1,
    0, -1, 0
  ];
  
  for (let y = 1; y < videoHeight - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let ky = -1; ky <= 1; ky++) {
          for (let kx = -1; kx <= 1; kx++) {
            const idx = ((y + ky) * width + (x + kx)) * 4 + c;
            const kernelIdx = (ky + 1) * 3 + (kx + 1);
            sum += data[idx] * sharpenKernel[kernelIdx];
          }
        }
        const currentIdx = (y * width + x) * 4 + c;
        sharpened[currentIdx] = data[currentIdx] * (1 - sharpenStrength) + sum * sharpenStrength;
      }
      const alphaIdx = (y * width + x) * 4 + 3;
      sharpened[alphaIdx] = data[alphaIdx];
    }
  }
  
  // Copy edges
  for (let x = 0; x < width; x++) {
    for (let c = 0; c < 4; c++) {
      sharpened[x * 4 + c] = data[x * 4 + c];
      sharpened[((videoHeight - 1) * width + x) * 4 + c] = data[((videoHeight - 1) * width + x) * 4 + c];
    }
  }
  for (let y = 0; y < videoHeight; y++) {
    for (let c = 0; c < 4; c++) {
      sharpened[y * width * 4 + c] = data[y * width * 4 + c];
      sharpened[(y * width + width - 1) * 4 + c] = data[(y * width + width - 1) * 4 + c];
    }
  }
  
  imageData.data.set(sharpened);
  tempCtx.putImageData(imageData, 0, 0);
  
  // Detect with enhanced image - very high max detections and very low threshold
  const predictions = await model.detect(tempCanvas, 50);
  
  // Filter for persons with very low threshold for maximum detection
  const personPredictions = predictions.filter(p => {
    if (p.class !== "person") return false;
    // Very low threshold (0.15) to catch far-away and non-facing people
    return p.score >= 0.15;
  });
  
  // Minimal filtering to allow all orientations and distances
  const filteredPredictions = personPredictions.filter(p => {
    const [x, y, width, height] = p.bbox;
    const aspectRatio = height / width;
    
    // Much more lenient aspect ratio to catch people at any angle
    // Side view, back view can have different ratios
    if (aspectRatio < 0.3) return false; // Only filter extreme cases
    
    // Very small minimum size to catch distant people
    const minSize = Math.min(videoWidth, videoHeight) * 0.01; // 1% of frame
    if (width < minSize || height < minSize) return false;
    
    // Allow very small detections for far-away people
    const maxSize = Math.max(videoWidth, videoHeight) * 1.5;
    if (width > maxSize || height > maxSize) return false;
    
    return true;
  });
  
  return filteredPredictions;
}

function drawCenters(predictions) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  const videoWidth = video.videoWidth;
  const videoHeight = video.videoHeight;
  if (!videoWidth || !videoHeight) return;

  const dpr = window.devicePixelRatio || 1;
  const nowTime = performance.now();

  const personPredictions = predictions;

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
    // Enhanced detection for security camera scenarios
    const predictions = await performEnhancedDetection();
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