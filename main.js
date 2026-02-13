/**
 * Q: Is this system ready to reliably detect a person's entire body, even when the person
 *    is facing away from the camera? Are there better options, and how could this be improved?
 *
 * A: In its current form, this system uses the COCO‑SSD model ("person" class) on top of
 *    preprocessed frames (contrast/brightness adjustments) and then applies additional size
 *    and aspect‑ratio filters. That combination is generally good at detecting people as full
 *    bounding boxes in many everyday poses and viewpoints, including some back‑facing cases,
 *    but it is **not** a perfect "full‑body, any‑pose, any‑orientation" detector. There are
 *    several reasons for this, and also several improvement paths:
 *
 * 1) What this system is actually doing
 *    - The model: COCO‑SSD is a general object detector trained on the COCO dataset. It has a
 *      single "person" class and predicts coarse bounding boxes around people, not detailed
 *      skeletons or body parts. It can detect people from the front, side, and often from the
 *      back, but its performance depends heavily on:
 *        • distance and scale (very small people far away are harder),
 *        • occlusion (partially hidden people are harder),
 *        • pose (extreme poses or unusual viewpoints can fail),
 *        • lighting and contrast.
 *    - Preprocessing: The code boosts contrast and brightness to help the detector see people
 *      that are far away or in low‑contrast scenes. This can help in some security‑camera
 *      style scenarios, but it is a heuristic — it will also sometimes amplify noise,
 *      reflections, shadows or background clutter.
 *    - Post‑filtering: After detection, the code rejects boxes that are too small or too wide
 *      (aspect ratio limit). This is meant to bias the system toward more "full‑body" shapes,
 *      but it can also remove valid detections:
 *        • very close people (where you only see upper body),
 *        • people sitting or bending,
 *        • people partially behind objects or at image borders.
 *    - Tracking and smoothing: The logic around IDs, purple regions and the DotTracker is
 *      about temporal stability (keeping IDs consistent, smoothing positions, keeping dots
 *      visible between frames). This improves visual consistency and counting robustness but
 *      does **not** change what the underlying model can and cannot detect; it only smooths
 *      what is already detected.
 *
 *    Bottom line: the system is "good enough" for many practical cases where people are
 *    reasonably visible and not too small, but it is not a specialized full‑body, any‑pose,
 *    any‑orientation solution. Back‑facing people can be detected if they roughly look like a
 *    person in the training data, but failures will happen, especially at long distances,
 *    severe occlusions, or unusual camera angles.
 *
 * 2) Limitations with back‑facing and full‑body detection
 *    - Dataset bias: COCO is rich but still biased toward typical pictures, with many
 *      front/side views and fewer security‑camera‑style top‑down views or people very far
 *      away. This bias carries over to the model.
 *    - Bounding boxes vs. keypoints: COCO‑SSD only gives you a rectangle; it does not
 *      explicitly model the skeleton or orientation of the body. That means:
 *        • It cannot distinguish "person from back" vs "person from front"; it just says
 *          "person".
 *        • It has no notion of whether the entire body is visible; it may fire on partial
 *          bodies (upper‑body, legs only, etc.) if the pattern looks like "person" to it.
 *    - Scale: At long range (small people, e.g., < 2–3% of the frame height), the person
 *      class becomes fuzzy; the model starts confusing people with background structures, or
 *      simply misses them altogether.
 *    - Thresholding and post‑filters: The detectionThreshold, maxDetections, and the custom
 *      aspect ratio + size filters are a trade‑off between:
 *        • fewer false positives (boxes that are not people),
 *        • fewer missed people (especially in weird angles or low‑quality parts of the image).
 *      Changing those values via the UI can help in some scenes but cannot overcome the
 *      fundamental capacity of the model itself.
 *
 * 3) Improvements you can make *within this architecture* (prompt‑level / parameter‑level)
 *    Even without swapping the model, you can improve behavior by tuning how the existing
 *    pipeline is used:
 *
 *    a) Adjust detection thresholds for your scenario
 *       - Lower detectionThreshold (e.g., 0.05 → 0.02–0.03) to catch more distant or
 *         back‑facing people, accepting more false positives; then:
 *         • Use stronger post‑processing (for example, remove boxes that never persist over
 *           several frames).
 *         • Use the dot history and persistence to keep only consistent detections.
 *       - Increase detectionThreshold if you care more about avoiding false detections than
 *         catching every single person.
 *
 *    b) Make filters adaptive rather than fixed
 *       - Instead of fixed aspect ratio and size filters, you can:
 *         • Compute statistics over time (average bounding‑box shape/size for valid people in
 *           a scene) and adapt the filter ranges to that scene.
 *         • Use different filters for near vs far portions of the image (e.g. top vs bottom
 *           of the frame in a fixed surveillance camera).
 *       - This can help keep full bodies while not throwing away plausible back‑facing or
 *         partially occluded poses that still look like "person" to the model.
 *
 *    c) Use temporal consistency more aggressively
 *       - The code already uses ID regions and history smoothing for the dots. You can extend
 *         this idea to detections themselves:
 *         • Require that a candidate person be seen in N consecutive frames (or K out of M)
 *           before being counted or visualized.
 *         • Fuse detections over time: if a person is intermittently detected because they
 *           are partially occluded or back‑facing, temporal fusion can keep them "alive" in
 *           your logic and avoid flicker.
 *       - This does not magically detect people that never appear, but it makes marginal,
 *         unstable detections much more usable and improves practical robustness.
 *
 *    d) Resolution and region-of-interest strategies
 *       - If the camera resolution is high, you can:
 *         • Downscale the full frame moderately for speed (as done implicitly by the model),
 *           but also run an additional pass on regions where motion is detected or where
 *           people were previously seen.
 *         • Dynamically crop and re‑run detection on high‑interest regions (e.g., around
 *           existing ID regions) to better recover full bodies and handle partial occlusions.
 *       - This can help with far‑away people, especially back‑facing, because you can give
 *         those areas more pixels without blowing up compute cost everywhere.
 *
 * 4) Stronger model‑level alternatives (better than just parameter tuning)
 *    If you want **substantially** better handling of full bodies and back‑facing people,
 *    the most impactful step is to change the underlying model or add complementary models:
 *
 *    a) Move from COCO‑SSD to a modern, larger detector
 *       - Options in the browser (via TF.js or WebGPU / WebAssembly backends) include:
 *         • EfficientDet‑based person detectors or more recent YOLO derivatives converted
 *           for browser use.
 *         • Specialized "person‑only" detectors that are trained on more surveillance‑style
 *           data (if available).
 *       - Benefits:
 *         • Better recall of small and distant people.
 *         • More robust to pose variation (front, side, back).
 *       - Trade‑offs:
 *         • Heavier computation; you must balance model size with your desired tick rate.
 *         • Potentially more complex loading and optimization steps.
 *
 *    b) Add keypoint / pose estimation on top of person boxes
 *       - You can run a pose estimation model (e.g., MoveNet, BlazePose, or PoseNet) on each
 *         detected person box. This yields a skeleton (keypoints: head, shoulders, hips, etc.).
 *       - Advantages:
 *         • You can verify that a detection really looks like a human body by checking
 *           geometric consistency of keypoints.
 *         • You can analyze orientation (facing away vs facing toward the camera) using
 *           relative locations of shoulders, hips, etc.
 *         • You can detect partial visibility: if only upper body is visible, the keypoint
 *           pattern still makes sense, and you can adapt your logic accordingly.
 *       - This combination (object detector + pose estimator) is much closer to a
 *         "full‑body, any‑pose" system, though still naturally limited by image quality.
 *
 *    c) Use multi‑scale or tiling detection
 *       - For camera views with very small, distant people (typical ceiling‑mounted security
 *         cameras), you can:
 *         • Run detection on multiple scales (e.g., full frame + crops that are upsampled).
 *         • Use overlapping tiles to ensure small persons still occupy enough pixels.
 *       - This substantially helps small or far‑away people, regardless of orientation, but
 *         it increases computation. You can mitigate this by lowering tick rate or making
 *         multi‑scale detection conditional (only when movement is detected).
 *
 *    d) Domain‑specific training or fine‑tuning
 *       - For the best results, especially in tightly constrained environments (particular
 *         corridors, entrances, or rooms), training or fine‑tuning a model on **your own**
 *         camera data yields the biggest improvement:
 *         • Capture many examples of people in your target viewpoints (front, side, back),
 *           distances, and lighting.
 *         • Label them and fine‑tune an existing detector (e.g., a YOLO or EfficientDet model)
 *           to your scenario.
 *       - This directly teaches the model that "person from behind at long distance in this
 *         specific camera" is a valid pattern, improving recall where generic models fail.
 *
 * 5) How to make this particular implementation more "professional"
 *    Beyond raw detection quality, you can make the overall system more robust and production‑like:
 *
 *    - Structured configuration:
 *      Move detectionThreshold, maxDetections, pre‑processing parameters, and history/persistence
 *      parameters into a clearly versioned config object. This makes it easier to keep multiple
 *      presets (e.g., "close‑range indoor", "long‑range outdoor", "night mode") and switch
 *      between them programmatically or via UI.
 *
 *    - Confidence‑aware tracking:
 *      Store not only the center positions but also the detection confidence and bounding box
 *      size in the trackers, and give more weight (in smoothing and ID updates) to high
 *      confidence, well‑sized detections. Low‑confidence boxes can still be used to keep a
 *      track alive, but with less impact on the dot position.
 *
 *    - Per‑region logic:
 *      You can define logical zones (e.g., entry lines near the bottom of the frame, far
 *      zones near the top) and apply different thresholds or persistence times in those zones.
 *      For example:
 *        • In far zones, accept slightly lower confidence but require more temporal evidence.
 *        • In near zones, require higher confidence but fewer frames.
 *
 *    - Better handling of occlusions:
 *      Use predicted motion (from the dot velocities) and last known bounding boxes to keep an
 *      ID alive even when a person walks briefly behind an obstacle; resume tracking when the
 *      model redetects them nearby. This makes back‑facing and sideways movement through
 *      crowded areas more consistently tracked.
 *
 * In summary: This system is a solid starting point and can detect entire bodies and
 * back‑facing people in **many** cases, but it is not guaranteed or specialized for "always
 * full‑body, any orientation" detection. To move toward that level, you should (1) carefully
 * tune thresholds and filters for your exact camera setup, (2) lean more on temporal
 * consistency and multi‑scale strategies, and (3) consider upgrading the underlying model
 * and/or adding pose estimation, or even training a domain‑specific person detector if you
 * need maximum reliability in your particular environment.
 */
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

 // Temporal consistency for detections themselves
 // Require N consecutive detections before visualizing / counting,
 // and drop unstable tracks after a timeout.
let minConsecutiveDetections = 1;
let detectionStabilityTimeoutMs = 2000;
const detectionStability = new Map(); // id -> { count, lastSeen }

 // Temporal fusion window: how long (in ms) to keep using the last
 // known position of a disappeared detection to drive the tracker.
 // 0 disables fusion; higher values keep tracks alive across gaps.
 let detectionFusionWindowMs = 500;

 // Additional multiplier to control how aggressively temporal fusion is applied.
 // 0 = no fusion (even if window > 0), 1 = as configured, >1 = more aggressive / longer fusion.
 let detectionFusionAggressiveness = 1;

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
  const filteredPredictions = personPredictions.filter(p => {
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

  // Update temporal stability for detections themselves:
  // count how many consecutive detection frames each ID has been seen in.
  const seenThisFrame = new Set();
  if (current.length > 0) {
    current.forEach((c) => {
      const existing = detectionStability.get(c.id) || { count: 0, lastSeen: 0 };
      existing.count += 1;
      existing.lastSeen = nowTime;
      detectionStability.set(c.id, existing);
      seenThisFrame.add(c.id);
    });

    // Drop stale entries whose last detection is too old (controls how long
    // unstable or disappeared detections influence the visualization).
    detectionStability.forEach((state, id) => {
      if (nowTime - state.lastSeen > detectionStabilityTimeoutMs) {
        detectionStability.delete(id);
      }
    });
  }

  // Only forward detections that have reached the required stability.
  const stableCurrent = current.filter((c) => {
    const state = detectionStability.get(c.id);
    if (!state) {
      // If we have no state (e.g. just created and timeout is 0), require at least 1 frame.
      return minConsecutiveDetections <= 1;
    }
    return state.count >= minConsecutiveDetections;
  });

  // Build a temporally fused set of centers for the tracker:
  // use stable detections plus, optionally, recent ID regions for IDs
  // that temporarily disappeared but are still within the fusion window.
  const fusedForTracker = [...stableCurrent];

  const effectiveFusionWindow =
    detectionFusionWindowMs * Math.max(0, detectionFusionAggressiveness);

  if (effectiveFusionWindow > 0) {
    idRegions.forEach((region, id) => {
      const state = detectionStability.get(id);
      if (!state) return;
      // Skip if we already have a real detection for this ID in this frame
      if (seenThisFrame.has(id)) return;
      // Only fuse if the last *real* detection is recent enough
      if (nowTime - state.lastSeen > effectiveFusionWindow) return;

      fusedForTracker.push({
        prediction: null,
        x: region.x,
        y: region.y,
        id
      });
    });
  }

  // Feed fused, temporally consistent centers into the physics-based dot tracker
  dotTracker.updateTargetsFromCenters(
    fusedForTracker.map((c) => ({ id: c.id, x: c.x, y: c.y })),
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
  const minConsecutiveDetectionsInput = document.getElementById("min-consecutive-detections");
  const detectionStabilityTimeoutInput = document.getElementById("detection-stability-timeout");
  const detectionFusionWindowInput = document.getElementById("detection-fusion-window");
  const detectionFusionAggressivenessInput = document.getElementById("detection-fusion-aggressiveness");
  const resetCounterBtn = document.getElementById("reset-counter-btn");
  const deleteLinesBtn = document.getElementById("delete-lines-btn");
  const controlsEl = document.getElementById("controls");
  const cameraControlsEl = document.getElementById("camera-controls");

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
  const minConsecutiveDetectionsValueEl = document.getElementById("min-consecutive-detections-value");
  const detectionStabilityTimeoutValueEl = document.getElementById("detection-stability-timeout-value");
  const detectionFusionWindowValueEl = document.getElementById("detection-fusion-window-value");
  const detectionFusionAggressivenessValueEl = document.getElementById("detection-fusion-aggressiveness-value");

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

  if (minConsecutiveDetectionsInput) {
    const update = () => {
      const val = parseInt(minConsecutiveDetectionsInput.value, 10);
      const safeVal = Number.isFinite(val) ? Math.max(1, Math.min(10, val)) : minConsecutiveDetections;
      minConsecutiveDetections = safeVal;
      if (minConsecutiveDetectionsValueEl) {
        minConsecutiveDetectionsValueEl.textContent = `${safeVal}`;
      }
    };
    minConsecutiveDetectionsInput.addEventListener("input", update);
    update();
  }

  if (detectionStabilityTimeoutInput) {
    const update = () => {
      const val = parseInt(detectionStabilityTimeoutInput.value, 10);
      const safeVal = Number.isFinite(val) ? Math.max(0, Math.min(5000, val)) : detectionStabilityTimeoutMs;
      detectionStabilityTimeoutMs = safeVal;
      if (detectionStabilityTimeoutValueEl) {
        detectionStabilityTimeoutValueEl.textContent = `${safeVal}`;
      }
    };
    detectionStabilityTimeoutInput.addEventListener("input", update);
    update();
  }

  if (detectionFusionWindowInput) {
    const update = () => {
      const val = parseInt(detectionFusionWindowInput.value, 10);
      const safeVal = Number.isFinite(val) ? Math.max(0, Math.min(5000, val)) : detectionFusionWindowMs;
      detectionFusionWindowMs = safeVal;
      if (detectionFusionWindowValueEl) {
        detectionFusionWindowValueEl.textContent = `${safeVal}`;
      }
    };
    detectionFusionWindowInput.addEventListener("input", update);
    update();
  }

  if (detectionFusionAggressivenessInput) {
    const update = () => {
      const raw = parseFloat(detectionFusionAggressivenessInput.value);
      const safeVal = Number.isFinite(raw) ? Math.max(0, Math.min(3, raw)) : detectionFusionAggressiveness;
      detectionFusionAggressiveness = safeVal;
      if (detectionFusionAggressivenessValueEl) {
        detectionFusionAggressivenessValueEl.textContent = safeVal.toFixed(2);
      }
    };
    detectionFusionAggressivenessInput.addEventListener("input", update);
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