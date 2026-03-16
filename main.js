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
const toggleUiBtn = document.getElementById("toggle-ui-btn");

let model = null;
let stream = null;
let running = false;
let currentSource = "camera"; // "camera" or "youtube"

// Line tools and line placement
const lineTools = []; // { id, color, crossings, personsOnLine, lastCountTimeById, lastCountInfoById, side }
let activeToolId = 1;
let lineToolActive = false;
let eraseToolActive = false;
let linePoints = [];
let lineSegments = []; // array of { p1: {x,y}, p2: {x,y}, toolId }
let hoveredLine = { index: -1, toolId: null };
const toolButtons = new Map();
const lineSideControls = new Map();
const manualCountControls = new Map();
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

class DotTracker {
  constructor() {
    // Per-ID state of the rendered dots
    this.dots = new Map(); // id -> { x, y, vx, vy, targetX, targetY, lastSeen }

    // Historical detection traces used to build smooth targets
    // id -> [ { x, y, time } ... ] (most recent last)
    this.history = new Map();

    // Spring-damper parameters tuned for very smooth motion
    this.stiffness = 0.015;
    this.damping = 0.12;

    // History-based smoothing configuration
    this.maxHistoryDetections = 5; // how many past detections (excluding current) to consider
    this.historyBlendFactor = 0.5; // 0 => snap to latest, 1 => evenly weight history
  }

  /**
   * Configure how many previous detections and how strongly they affect smoothing.
   * maxHistoryDetections: integer >= 0
   * historyBlendFactor: 0..1 (0 = latest only, 1 = strong influence from older detections)
   */
  setHistoryConfig(maxHistoryDetections, historyBlendFactor) {
    this.maxHistoryDetections = Math.max(0, Math.floor(maxHistoryDetections || 0));
    this.historyBlendFactor = Math.min(
      3,
      Math.max(0, Number.isFinite(historyBlendFactor) ? historyBlendFactor : this.historyBlendFactor)
    );
  }

  /**
   * Internal helper: given a history array (oldest..newest), compute a smoothed
   * target position using up to maxHistoryDetections+1 samples and a geometric
   * weighting controlled by historyBlendFactor.
   */
  computeSmoothedTarget(historyArr) {
    if (!historyArr || historyArr.length === 0) {
      return null;
    }

    // Determine how many samples we will use (newest samples only)
    const maxSamples = Math.min(
      historyArr.length,
      this.maxHistoryDetections + 1 // current + N previous
    );
    if (maxSamples <= 1 || this.historyBlendFactor === 0) {
      // Either no history requested, or smoothing disabled: use latest point
      const latest = historyArr[historyArr.length - 1];
      return { x: latest.x, y: latest.y };
    }

    // Take the last maxSamples entries
    const startIndex = historyArr.length - maxSamples;

    // Geometric weighting: newer samples get more weight as blendFactor -> 0,
    // older samples get more weight as blendFactor -> 1.
    // Effective ratio is mapped from blendFactor into (0.2 .. 0.9)
    const minRatio = 0.2;
    const maxRatio = 0.9;
    const r = minRatio + (maxRatio - minRatio) * this.historyBlendFactor;

    let weightSum = 0;
    let sumX = 0;
    let sumY = 0;
    let currentWeight = 1;

    for (let i = historyArr.length - 1; i >= startIndex; i--) {
      const sample = historyArr[i];
      weightSum += currentWeight;
      sumX += sample.x * currentWeight;
      sumY += sample.y * currentWeight;
      currentWeight *= r;
    }

    if (weightSum === 0) {
      const latest = historyArr[historyArr.length - 1];
      return { x: latest.x, y: latest.y };
    }

    return {
      x: sumX / weightSum,
      y: sumY / weightSum
    };
  }

  /**
   * Update target positions from freshly detected centers.
   * centers: array of { id, x, y }
   */
  updateTargetsFromCenters(centers, now) {
    for (const c of centers) {
      // Append the latest detection into the history buffer
      const existingHistory = this.history.get(c.id) || [];
      existingHistory.push({ x: c.x, y: c.y, time: now });

      // Enforce a hard cap on history length to avoid unbounded growth
      const hardCap = 64;
      if (existingHistory.length > hardCap) {
        existingHistory.splice(0, existingHistory.length - hardCap);
      }
      this.history.set(c.id, existingHistory);

      // Compute a smoothed target position from the recent history
      const smoothed = this.computeSmoothedTarget(existingHistory);
      const targetX = smoothed ? smoothed.x : c.x;
      const targetY = smoothed ? smoothed.y : c.y;

      const existingDot = this.dots.get(c.id);
      if (!existingDot) {
        // New dot: start at the smoothed position with zero velocity
        this.dots.set(c.id, {
          x: targetX,
          y: targetY,
          vx: 0,
          vy: 0,
          targetX,
          targetY,
          lastSeen: now
        });
      } else {
        // Existing dot: update target to the smoothed position, physics handles the motion
        existingDot.targetX = targetX;
        existingDot.targetY = targetY;
        existingDot.lastSeen = now;
      }
    }
  }

  /**
   * Advance all dots using a spring-damper integration step.
   * deltaMs: time since last frame in milliseconds
   */
  step(deltaMs) {
    if (deltaMs <= 0 || this.dots.size === 0) return;

    // Normalize delta to a 60fps baseline so the tuning stays stable
    const normalized = deltaMs / 16.67;

    this.dots.forEach((dot) => {
      const dx = dot.targetX - dot.x;
      const dy = dot.targetY - dot.y;

      // Critically damped-ish spring towards the target
      const ax = dx * this.stiffness - dot.vx * this.damping;
      const ay = dy * this.stiffness - dot.vy * this.damping;

      dot.vx += ax * normalized;
      dot.vy += ay * normalized;

      dot.x += dot.vx * normalized;
      dot.y += dot.vy * normalized;
    });
  }

  /**
   * Get all dots that should still be rendered based on persistence.
   * This also lightly cleans up stale histories.
   */
  getRenderableDots(now, persistenceMs) {
    const result = [];
    const staleIds = [];

    this.dots.forEach((dot, id) => {
      if (now - dot.lastSeen <= persistenceMs) {
        result.push({
          id,
          x: dot.x,
          y: dot.y,
          lastSeen: dot.lastSeen
        });
      } else {
        staleIds.push(id);
      }
    });

    // Clean up any histories that belong to dots no longer rendered
    for (const id of staleIds) {
      this.dots.delete(id);
      this.history.delete(id);
    }

    return result;
  }

  clearAll() {
    this.dots.clear();
    this.history.clear();
  }
}

// Dot interpolation and persistence
const dotTracker = new DotTracker();
let dotPersistenceMs = 2000; // how long to keep dots visible after last detection
let dotHistoryLength = 10; // how many previous detections to use for smoothing
let dotHistorySmoothing = 1; // strength of historical influence (0..3)
let directionHistoryLength = 20; // how many recent updates to use for direction arrow
let rotationDegrees = 0; // rotation angle for squares in degrees
dotTracker.setHistoryConfig(dotHistoryLength, dotHistorySmoothing);

// Durations & cooldown (global for all tools)
let detectionDurationMs = 3000; // ms the blue "no count" square stays active
let purpleRegionDurationMs = 5000; // ms the purple ID region stays after last seen
let lineCooldownMs = 2000; // ms cooldown between counts per ID

// Detection tuning parameters
let detectionThreshold = 0.05; // minimum score for person detection
let maxDetections = 30; // maximum number of detections per frame
let contrastFactor = 1.3; // contrast enhancement factor
let brightnessFactor = 1.15; // brightness enhancement factor

// Detection tick rate (ms between detection runs)
let detectionIntervalMs = 50;
let lastDetectionTime = 0;
let lastFrameTime = 0;

// UI-controlled sizing parameters
let purpleSizeMultiplier = 25; // controls purple rectangle size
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
        updateContainerAspectRatio();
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
        updateContainerAspectRatio();
        resizeCanvas();
        resolve();
      };
    });
  } catch (err) {
    console.error("Error accessing screen capture:", err);
  }
}

function updateContainerAspectRatio() {
  if (!video.videoWidth || !video.videoHeight) return;

  const aspectRatio = video.videoWidth / video.videoHeight;
  const cameraContainer = document.getElementById("camera-container");
  if (cameraContainer) {
    cameraContainer.style.aspectRatio = `${aspectRatio}`;
  }
}

function resizeCanvas() {
  const dpr = window.devicePixelRatio || 1;

  if (!video.videoWidth || !video.videoHeight) return;

  updateContainerAspectRatio();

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

function createLineSideControl(tool) {
  const container = document.getElementById("line-side-controls");
  if (!container) return;

  const wrapper = document.createElement("div");
  wrapper.className = "line-side-control";
  wrapper.dataset.toolId = String(tool.id);

  const label = document.createElement("span");
  label.className = "line-side-control-label";
  label.textContent = `Line ${tool.id}`;

  const leftBtn = document.createElement("button");
  leftBtn.type = "button";
  leftBtn.className = "line-side-toggle-btn";
  leftBtn.textContent = "Left";

  const rightBtn = document.createElement("button");
  rightBtn.type = "button";
  rightBtn.className = "line-side-toggle-btn";
  rightBtn.textContent = "Right";

  const updateActive = () => {
    if (tool.side === "left") {
      leftBtn.classList.add("active");
      rightBtn.classList.remove("active");
    } else {
      rightBtn.classList.add("active");
      leftBtn.classList.remove("active");
    }
  };

  leftBtn.addEventListener("click", () => {
    tool.side = "left";
    updateActive();
  });

  rightBtn.addEventListener("click", () => {
    tool.side = "right";
    updateActive();
  });

  updateActive();
  wrapper.appendChild(label);
  wrapper.appendChild(leftBtn);
  wrapper.appendChild(rightBtn);
  container.appendChild(wrapper);
  lineSideControls.set(tool.id, wrapper);
}

function createManualCountControl(tool) {
  const container = document.getElementById("manual-count-controls");
  if (!container) return;

  const wrapper = document.createElement("div");
  wrapper.className = "manual-count-control";
  wrapper.dataset.toolId = String(tool.id);

  const label = document.createElement("span");
  label.className = "manual-count-label";
  label.textContent = `Count ${tool.id}`;

  const valueEl = document.createElement("span");
  valueEl.className = "manual-count-value";
  valueEl.textContent = String(tool.crossings ?? 0);

  const minusBtn = document.createElement("button");
  minusBtn.type = "button";
  minusBtn.className = "manual-count-btn";
  minusBtn.textContent = "-";

  const plusBtn = document.createElement("button");
  plusBtn.type = "button";
  plusBtn.className = "manual-count-btn";
  plusBtn.textContent = "+";

  const updateValue = () => {
    valueEl.textContent = String(tool.crossings);
    renderCounters();
  };

  minusBtn.addEventListener("click", () => {
    tool.crossings = Math.max(0, (tool.crossings || 0) - 1);
    updateValue();
  });

  plusBtn.addEventListener("click", () => {
    tool.crossings = (tool.crossings || 0) + 1;
    updateValue();
  });

  wrapper.appendChild(label);
  wrapper.appendChild(minusBtn);
  wrapper.appendChild(valueEl);
  wrapper.appendChild(plusBtn);

  container.appendChild(wrapper);
  manualCountControls.set(tool.id, { wrapper, valueEl });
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
  updateContainerAspectRatio();
  resizeCanvas();
});

// Monitor video dimension changes (for YouTube or dynamic sources)
video.addEventListener("resize", () => {
  updateContainerAspectRatio();
  resizeCanvas();
});

// Additional safeguard for video dimension changes
setInterval(() => {
  if (video.videoWidth && video.videoHeight) {
    const cameraContainer = document.getElementById("camera-container");
    if (cameraContainer) {
      const currentAspect = cameraContainer.style.aspectRatio;
      const videoAspect = `${video.videoWidth / video.videoHeight}`;
      if (currentAspect !== videoAspect) {
        updateContainerAspectRatio();
        resizeCanvas();
      }
    }
  }
}, 1000);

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

      // Draw direction arrow for this line from its center, 90° to the line
      if (tool) {
        const cx = (p1.x + p2.x) / 2;
        const cy = (p1.y + p2.y) / 2;
        const dx = p2.x - p1.x;
        const dy = p2.y - p1.y;
        const len = Math.hypot(dx, dy);
        if (len > 1e-3) {
          const ux = dx / len;
          const uy = dy / len;
          // Left normal is (-uy, ux), right normal is (uy, -ux)
          const nx = tool.side === "right" ? uy : -uy;
          const ny = tool.side === "right" ? -ux : ux;

          const arrowLength = Math.min(40, len * 0.25);
          const ex = cx + nx * arrowLength;
          const ey = cy + ny * arrowLength;

          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(ex, ey);
          ctx.lineWidth = Math.max(2, lineWidth * 0.4);
          ctx.strokeStyle = baseColor;
          ctx.stroke();

          // Arrowhead
          const headLength = Math.max(6, lineWidth * 0.6);
          const angle = Math.atan2(ny, nx);
          const leftX = ex - headLength * Math.cos(angle - Math.PI / 6);
          const leftY = ey - headLength * Math.sin(angle - Math.PI / 6);
          const rightX = ex - headLength * Math.cos(angle + Math.PI / 6);
          const rightY = ey - headLength * Math.sin(angle + Math.PI / 6);

          ctx.beginPath();
          ctx.moveTo(ex, ey);
          ctx.lineTo(leftX, leftY);
          ctx.moveTo(ex, ey);
          ctx.lineTo(rightX, rightY);
          ctx.stroke();
        }
      }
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

  // Apply preprocessing for better far-distance detection
  const imageData = tempCtx.getImageData(0, 0, videoWidth, videoHeight);
  const data = imageData.data;

  // Enhance contrast and brightness for better detection
  const localContrast = contrastFactor;
  const localBrightness = brightnessFactor;

  for (let i = 0; i < data.length; i += 4) {
    // Apply contrast and brightness
    data[i] = ((data[i] - 128) * localContrast + 128) * localBrightness;
    data[i + 1] =
      ((data[i + 1] - 128) * localContrast + 128) * localBrightness;
    data[i + 2] =
      ((data[i + 2] - 128) * localContrast + 128) * localBrightness;

    // Clamp values
    data[i] = Math.min(255, Math.max(0, data[i]));
    data[i + 1] = Math.min(255, Math.max(0, data[i + 1]));
    data[i + 2] = Math.min(255, Math.max(0, data[i + 2]));
  }

  tempCtx.putImageData(imageData, 0, 0);

  // Detect with enhanced image using configurable maxDetections
  const predictions = await model.detect(tempCanvas, maxDetections);

  // Filter for persons using configurable detectionThreshold
  const personPredictions = predictions.filter((p) => {
    if (p.class !== "person") return false;
    return p.score >= detectionThreshold;
  });

  // Additional filtering for full-body detections (security camera perspective)
  const filteredPredictions = personPredictions.filter((p) => {
    const [x, y, width, height] = p.bbox;
    const aspectRatio = height / width;

    // Full body typically has height > width (aspect ratio > 1)
    // But we're lenient to catch various poses and distances
    if (aspectRatio < 0.5) return false; // Too wide, likely not full body

    // Size filtering - ensure detection is reasonable
    const minSize = Math.min(videoWidth, videoHeight) * 0.02; // At least 2% of frame
    if (width < minSize || height < minSize) return false;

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

  if (lastFrameTime === 0) {
    lastFrameTime = nowTime;
  }
  const deltaMs = nowTime - lastFrameTime;
  lastFrameTime = nowTime;

  const personPredictions = predictions;

  // Build current centers from fresh detections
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

  // Feed detections into the physics-based dot tracker
  dotTracker.updateTargetsFromCenters(
    current.map((c) => ({ id: c.id, x: c.x, y: c.y })),
    nowTime
  );
  dotTracker.step(deltaMs);

  // Prepare new regions for this frame
  const newIdRegions = new Map();

  // For tracking current "on line" status per tool
  const newCurrentlyOnLineByTool = new Map();
  lineTools.forEach((tool) => {
    newCurrentlyOnLineByTool.set(tool.id, new Set());
  });

  // Collect all dots to draw (including persisting ones) from tracker
  const dotsToDraw = dotTracker.getRenderableDots(nowTime, dotPersistenceMs);

  // Precompute line direction normals per tool (based on first segment) for side-aware counting
  const toolNormals = new Map();
  lineTools.forEach((tool) => {
    const seg = lineSegments.find((s) => s.toolId === tool.id);
    if (!seg) return;
    const dx = seg.p2.x - seg.p1.x;
    const dy = seg.p2.y - seg.p1.y;
    const len = Math.hypot(dx, dy);
    if (len <= 1e-3) return;
    const ux = dx / len;
    const uy = dy / len;
    const nx = tool.side === "right" ? uy : -uy;
    const ny = tool.side === "right" ? -ux : ux;
    toolNormals.set(tool.id, { x: nx, y: ny });
  });

  // Map of person movement direction vectors (normalized) by id
  const personDirections = new Map();

  // Draw per-person items and handle counting
  dotsToDraw.forEach((c) => {
    const { id, x: centerX, y: centerY } = c;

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

          ctx.save();
          ctx.translate(lx, ly);
          ctx.rotate((rotationDegrees * Math.PI) / 180);
          ctx.translate(-lx, -ly);

          ctx.beginPath();
          ctx.lineWidth = 2 * dpr;
          ctx.strokeStyle = "rgba(80, 160, 255, 0.9)";
          ctx.rect(lx - half, ly - half, areaSize, areaSize);
          ctx.stroke();

          ctx.restore();
        } else {
          tool.lastCountInfoById.delete(id);
        }
      }
    });

    // Draw purple rectangle for ID region around the dot
    ctx.save();
    ctx.translate(centerX, centerY);
    ctx.rotate((rotationDegrees * Math.PI) / 180);
    ctx.translate(-centerX, -centerY);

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

    ctx.restore();

    // Draw movement direction arrow based on recent history
    if (directionHistoryLength > 0 && dotTracker.history) {
      const historyArr = dotTracker.history.get(id);
      if (historyArr && historyArr.length > 1) {
        const useCount = Math.min(directionHistoryLength, historyArr.length);
        const first = historyArr[historyArr.length - useCount];
        const last = historyArr[historyArr.length - 1];
        const dx = last.x - first.x;
        const dy = last.y - first.y;
        const len = Math.hypot(dx, dy);

        if (len > 1e-2) {
          const nx = dx / len;
          const ny = dy / len;

          // Store normalized movement direction for side-aware counting
          personDirections.set(id, { x: nx, y: ny });

          const arrowLength = radius * 3;
          const endX = centerX + nx * arrowLength;
          const endY = centerY + ny * arrowLength;

          ctx.save();
          ctx.beginPath();
          ctx.lineWidth = 2 * dpr;
          ctx.strokeStyle = "rgba(0, 255, 160, 0.9)";
          ctx.moveTo(centerX, centerY);
          ctx.lineTo(endX, endY);
          ctx.stroke();

          // Arrowhead
          const headLength = radius * 1.2;
          const angle = Math.atan2(ny, nx);
          const leftX =
            endX - headLength * Math.cos(angle - Math.PI / 6);
          const leftY =
            endY - headLength * Math.sin(angle - Math.PI / 6);
          const rightX =
            endX - headLength * Math.cos(angle + Math.PI / 6);
          const rightY =
            endY - headLength * Math.sin(angle + Math.PI / 6);

          ctx.beginPath();
          ctx.moveTo(endX, endY);
          ctx.lineTo(leftX, leftY);
          ctx.moveTo(endX, endY);
          ctx.lineTo(rightX, rightY);
          ctx.stroke();
          ctx.restore();
        }
      }
    }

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

          // Require person's movement direction to be similar to line's side arrow
          const dir = personDirections.get(id);
          const normal = toolNormals.get(tool.id);
          let directionMatches = false;
          if (dir && normal) {
            const dot = dir.x * normal.x + dir.y * normal.y;
            // Similar but not identical: require strong positive alignment (within ~45°)
            directionMatches = dot > Math.cos(Math.PI / 4);
          }

          if (!directionMatches) {
            return;
          }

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

    ctx.save();
    ctx.translate(x, y);
    ctx.rotate((rotationDegrees * Math.PI) / 180);
    ctx.translate(-x, -y);

    ctx.beginPath();
    ctx.lineWidth = 2 * dpr;
    ctx.strokeStyle = "rgba(180, 80, 255, 0.5)";
    ctx.rect(x - width / 2, y - height / 2, width, height);
    ctx.stroke();

    ctx.restore();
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

  const now = performance.now();
  let predictions = [];

  if (now - lastDetectionTime >= detectionIntervalMs) {
    lastDetectionTime = now;
    try {
      // Enhanced detection for security camera scenarios
      predictions = await performEnhancedDetection();
    } catch (err) {
      console.error("Detection error:", err);
    }
  }

  // Always redraw overlay (lines, lingering regions, etc.)
  drawCenters(predictions);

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
    lastCountInfoById: new Map(),
    side: "left"
  };
  lineTools.push(firstTool);
  createToolButton(firstTool);
  createLineSideControl(firstTool);
  createManualCountControl(firstTool);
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
        lastCountInfoById: new Map(),
        side: "left"
      };
      lineTools.push(tool);
      createToolButton(tool);
      createLineSideControl(tool);
      createManualCountControl(tool);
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

      // Remove its side control
      const sideCtrl = lineSideControls.get(removed.id);
      if (sideCtrl && sideCtrl.parentNode) {
        sideCtrl.parentNode.removeChild(sideCtrl);
      }
      lineSideControls.delete(removed.id);

      // Remove its manual count control
      const manualCtrl = manualCountControls.get(removed.id);
      if (manualCtrl && manualCtrl.wrapper && manualCtrl.wrapper.parentNode) {
        manualCtrl.wrapper.parentNode.removeChild(manualCtrl.wrapper);
      }
      manualCountControls.delete(removed.id);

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
  const detectionThresholdInput = document.getElementById(
    "detection-threshold"
  );
  const maxDetectionsInput = document.getElementById("max-detections");
  const contrastFactorInput = document.getElementById("contrast-factor");
  const brightnessFactorInput = document.getElementById("brightness-factor");
  const tickRateInput = document.getElementById("tick-rate");
  const dotPersistenceInput = document.getElementById("dot-persistence");
  const dotHistoryLengthInput = document.getElementById("dot-history-length");
  const dotHistorySmoothingInput = document.getElementById("dot-history-smoothing");
  const directionHistoryLengthInput = document.getElementById("direction-history-length");
  const rotationInput = document.getElementById("rotation");
  const resetCounterBtn = document.getElementById("reset-counter-btn");
  const deleteLinesBtn = document.getElementById("delete-lines-btn");
  const deleteDotsBtn = document.getElementById("delete-dots-btn");
  const controlsEl = document.getElementById("controls");
  const cameraControlsEl = document.getElementById("camera-controls");
  const manualCountControlsEl = document.getElementById("manual-count-controls");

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
  const detectionThresholdValueEl = document.getElementById(
    "detection-threshold-value"
  );
  const maxDetectionsValueEl = document.getElementById(
    "max-detections-value"
  );
  const contrastFactorValueEl = document.getElementById(
    "contrast-factor-value"
  );
  const brightnessFactorValueEl = document.getElementById(
    "brightness-factor-value"
  );
  const tickRateValueEl = document.getElementById("tick-rate-value");
  const dotPersistenceValueEl = document.getElementById("dot-persistence-value");
  const dotHistoryLengthValueEl = document.getElementById("dot-history-length-value");
  const dotHistorySmoothingValueEl = document.getElementById("dot-history-smoothing-value");
  const directionHistoryLengthValueEl = document.getElementById("direction-history-length-value");
  const rotationValueEl = document.getElementById("rotation-value");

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
      detectionSquareMultiplier =
        parseFloat(squareSizeInput.value) || detectionSquareMultiplier;
    };
    squareSizeInput.addEventListener("input", () => {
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

  if (detectionThresholdInput) {
    const update = () => {
      if (detectionThresholdValueEl)
        detectionThresholdValueEl.textContent =
          Number(detectionThresholdInput.value).toFixed(2);
      detectionThreshold =
        parseFloat(detectionThresholdInput.value) || detectionThreshold;
    };
    detectionThresholdInput.addEventListener("input", () => {
      update();
    });
    update();
  }

  if (maxDetectionsInput) {
    const update = () => {
      if (maxDetectionsValueEl)
        maxDetectionsValueEl.textContent = maxDetectionsInput.value;
      maxDetections =
        parseInt(maxDetectionsInput.value, 10) || maxDetections;
    };
    maxDetectionsInput.addEventListener("input", () => {
      update();
    });
    update();
  }

  if (contrastFactorInput) {
    const update = () => {
      if (contrastFactorValueEl)
        contrastFactorValueEl.textContent =
          Number(contrastFactorInput.value).toFixed(2);
      contrastFactor =
        parseFloat(contrastFactorInput.value) || contrastFactor;
    };
    contrastFactorInput.addEventListener("input", () => {
      update();
    });
    update();
  }

  if (brightnessFactorInput) {
    const update = () => {
      if (brightnessFactorValueEl)
        brightnessFactorValueEl.textContent =
          Number(brightnessFactorInput.value).toFixed(2);
      brightnessFactor =
        parseFloat(brightnessFactorInput.value) || brightnessFactor;
    };
    brightnessFactorInput.addEventListener("input", () => {
      update();
    });
    update();
  }

  if (tickRateInput) {
    const update = () => {
      const val = parseInt(tickRateInput.value, 10);
      if (tickRateValueEl) tickRateValueEl.textContent = `${val}`;
      detectionIntervalMs = Number.isFinite(val) ? val : detectionIntervalMs;
    };
    tickRateInput.addEventListener("input", () => {
      update();
    });
    update();
  }

  if (dotPersistenceInput) {
    const update = () => {
      const val = parseInt(dotPersistenceInput.value, 10);
      if (dotPersistenceValueEl) dotPersistenceValueEl.textContent = `${val}`;
      dotPersistenceMs = Number.isFinite(val) ? val : dotPersistenceMs;
    };
    dotPersistenceInput.addEventListener("input", () => {
      update();
    });
    update();
  }

  if (dotHistoryLengthInput) {
    const update = () => {
      const val = parseInt(dotHistoryLengthInput.value, 10);
      const safeVal = Number.isFinite(val) ? Math.max(0, Math.min(50, val)) : dotHistoryLength;
      dotHistoryLength = safeVal;
      if (dotHistoryLengthValueEl) dotHistoryLengthValueEl.textContent = `${safeVal}`;
      dotTracker.setHistoryConfig(dotHistoryLength, dotHistorySmoothing);
    };
    dotHistoryLengthInput.addEventListener("input", () => {
      update();
    });
    update();
  }

  if (dotHistorySmoothingInput) {
    const update = () => {
      const raw = parseFloat(dotHistorySmoothingInput.value);
      const safeVal = Number.isFinite(raw) ? Math.max(0, Math.min(3, raw)) : dotHistorySmoothing;
      dotHistorySmoothing = safeVal;
      if (dotHistorySmoothingValueEl)
        dotHistorySmoothingValueEl.textContent = safeVal.toFixed(2);
      dotTracker.setHistoryConfig(dotHistoryLength, dotHistorySmoothing);
    };
    dotHistorySmoothingInput.addEventListener("input", () => {
      update();
    });
    update();
  }

  if (directionHistoryLengthInput) {
    const update = () => {
      const val = parseInt(directionHistoryLengthInput.value, 10);
      const safeVal = Number.isFinite(val)
        ? Math.max(0, Math.min(20, val))
        : directionHistoryLength;
      directionHistoryLength = safeVal;
      if (directionHistoryLengthValueEl) {
        directionHistoryLengthValueEl.textContent = `${safeVal}`;
      }
    };
    directionHistoryLengthInput.addEventListener("input", () => {
      update();
    });
    update();
  }

  if (rotationInput) {
    const update = () => {
      const val = parseInt(rotationInput.value, 10);
      rotationDegrees = Number.isFinite(val) ? val : 0;
      if (rotationValueEl) rotationValueEl.textContent = `${rotationDegrees}°`;
    };
    rotationInput.addEventListener("input", () => {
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

  if (deleteDotsBtn) {
    deleteDotsBtn.addEventListener("click", () => {
      dotTracker.clearAll();
      idRegions.clear();
      freeIds = [];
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

  // Toggle UI visibility for performance
  if (toggleUiBtn) {
    let uiHidden = false;
    toggleUiBtn.addEventListener("click", () => {
      uiHidden = !uiHidden;

      if (controlsEl) {
        controlsEl.classList.toggle("hidden", uiHidden);
      }
      if (cameraControlsEl) {
        cameraControlsEl.classList.toggle("hidden", uiHidden);
      }
      if (manualCountControlsEl) {
        manualCountControlsEl.classList.toggle("hidden", uiHidden);
      }
      if (topButtons) {
        topButtons.classList.toggle("hidden", uiHidden);
      }

      toggleUiBtn.textContent = uiHidden ? "Show controls" : "Hide controls";
    });
  }

  // Start on camera by default
  setSource("camera");

  running = true;
  detectFrame();
}

main().catch((e) => console.error(e));