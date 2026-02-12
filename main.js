import * as tf from "@tensorflow/tfjs";
import * as cocoSsd from "@tensorflow-models/coco-ssd";

const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d", { willReadFrequently: false });

let model = null;
let stream = null;
let running = false;

// Person re-identification system
class PersonReIdentification {
  constructor() {
    this.knownPersons = new Map(); // Map<id, {embedding, lastSeen, activeFrames}>
    this.nextId = 1;
    this.similarityThreshold = 0.65; // Cosine similarity threshold for matching
    this.inactivityThreshold = 90; // Frames before a person is considered "left"
    this.frameCount = 0;
    this.minDetectionConfidence = 0.6; // Higher confidence for whole person detection
    this.minDetectionArea = 0.02; // Minimum 2% of frame area
  }

  // Extract features from a person detection
  async extractFeatures(videoElement, bbox) {
    return tf.tidy(() => {
      const [x, y, width, height] = bbox;
      
      // Create a canvas to extract the person region
      const canvas = document.createElement('canvas');
      const ctx = canvas.getContext('2d');
      
      // Normalize dimensions
      const videoWidth = videoElement.videoWidth;
      const videoHeight = videoElement.videoHeight;
      
      // Set canvas size to a standard size for consistent feature extraction
      const targetSize = 224;
      canvas.width = targetSize;
      canvas.height = targetSize;
      
      // Draw the person crop, scaled to target size
      ctx.drawImage(
        videoElement,
        x, y, width, height,
        0, 0, targetSize, targetSize
      );
      
      // Convert to tensor
      const tensor = tf.browser.fromPixels(canvas);
      
      // Normalize to [-1, 1] range (MobileNet preprocessing)
      const normalized = tensor.toFloat()
        .div(127.5)
        .sub(1.0);
      
      // Add batch dimension
      const batched = normalized.expandDims(0);
      
      // Get the base model from coco-ssd and extract features
      // We'll use the pre-final layer for embeddings
      const baseModel = model.model;
      
      // Get feature vector by running through the model up to a certain layer
      // For MobileNetV2, we want features before the final classification
      let features;
      if (baseModel.layers && baseModel.layers.length > 0) {
        // Find a good intermediate layer for features
        const layerName = baseModel.layers[baseModel.layers.length - 2]?.name || 
                         baseModel.layers[baseModel.layers.length - 3]?.name;
        
        if (layerName) {
          const featureModel = tf.model({
            inputs: baseModel.input,
            outputs: baseModel.getLayer(layerName).output
          });
          features = featureModel.predict(batched);
        } else {
          // Fallback: use the full model prediction as features
          features = baseModel.predict(batched);
        }
      } else {
        // Ultimate fallback: use simple features from the image
        features = batched;
      }
      
      // Flatten and normalize the feature vector
      const flattened = features.reshape([-1]);
      const normalized_features = tf.div(
        flattened,
        tf.norm(flattened).add(1e-6)
      );
      
      // Return as a regular array for storage
      return normalized_features.arraySync();
    });
  }

  // Calculate cosine similarity between two feature vectors
  cosineSimilarity(vec1, vec2) {
    if (vec1.length !== vec2.length) return 0;
    
    let dotProduct = 0;
    let norm1 = 0;
    let norm2 = 0;
    
    for (let i = 0; i < vec1.length; i++) {
      dotProduct += vec1[i] * vec2[i];
      norm1 += vec1[i] * vec1[i];
      norm2 += vec2[i] * vec2[i];
    }
    
    const denominator = Math.sqrt(norm1) * Math.sqrt(norm2);
    if (denominator === 0) return 0;
    
    return dotProduct / denominator;
  }

  // Find matching person or create new ID
  async identifyPerson(videoElement, detection) {
    const { bbox, score } = detection;
    const [x, y, width, height] = bbox;
    
    // Filter out low confidence or small detections (partial persons)
    const videoArea = videoElement.videoWidth * videoElement.videoHeight;
    const detectionArea = width * height;
    const areaRatio = detectionArea / videoArea;
    
    if (score < this.minDetectionConfidence || areaRatio < this.minDetectionArea) {
      return null; // Skip partial or low-confidence detections
    }
    
    // Extract features for this detection
    const features = await this.extractFeatures(videoElement, bbox);
    
    // Compare against all known persons
    let bestMatch = null;
    let bestSimilarity = 0;
    
    for (const [id, person] of this.knownPersons.entries()) {
      const similarity = this.cosineSimilarity(features, person.embedding);
      
      if (similarity > bestSimilarity && similarity > this.similarityThreshold) {
        bestSimilarity = similarity;
        bestMatch = id;
      }
    }
    
    // Update frame count
    this.frameCount++;
    
    if (bestMatch !== null) {
      // Update existing person
      const person = this.knownPersons.get(bestMatch);
      
      // Update embedding with exponential moving average for robustness
      const alpha = 0.3; // Weight for new observation
      for (let i = 0; i < features.length; i++) {
        person.embedding[i] = alpha * features[i] + (1 - alpha) * person.embedding[i];
      }
      
      person.lastSeen = this.frameCount;
      person.activeFrames++;
      person.currentBbox = bbox;
      
      return bestMatch;
    } else {
      // Create new person
      const newId = this.nextId++;
      this.knownPersons.set(newId, {
        embedding: features,
        lastSeen: this.frameCount,
        activeFrames: 1,
        currentBbox: bbox
      });
      
      return newId;
    }
  }

  // Clean up inactive persons
  cleanupInactivePersons() {
    for (const [id, person] of this.knownPersons.entries()) {
      const framesInactive = this.frameCount - person.lastSeen;
      
      // Mark person as inactive but keep in memory for re-identification
      if (framesInactive > this.inactivityThreshold) {
        person.currentBbox = null; // Not currently visible
      }
    }
  }

  // Get currently active person IDs with their bboxes
  getActivePersons() {
    const active = [];
    for (const [id, person] of this.knownPersons.entries()) {
      if (person.currentBbox) {
        active.push({ id, bbox: person.currentBbox });
      }
    }
    return active;
  }

  // Reset all current bboxes at start of frame
  resetCurrentFrame() {
    for (const [id, person] of this.knownPersons.entries()) {
      person.currentBbox = null;
    }
  }
}

const personReID = new PersonReIdentification();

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
  console.log("Model loaded successfully");
}

function drawCenters(activePersons) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  const videoWidth = video.videoWidth;
  const videoHeight = video.videoHeight;

  if (!videoWidth || !videoHeight) return;

  const dpr = window.devicePixelRatio || 1;

  activePersons.forEach(({ id, bbox }) => {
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

async function detectFrame() {
  if (!running || !model || video.readyState < 2) {
    requestAnimationFrame(detectFrame);
    return;
  }

  try {
    // Detect all objects
    const predictions = await model.detect(video, 10); // Increased max detections
    
    // Filter for person detections only
    const personPredictions = predictions.filter((p) => p.class === "person");
    
    // Reset current frame tracking
    personReID.resetCurrentFrame();
    
    // Identify each person and assign/update their ID
    for (const detection of personPredictions) {
      const id = await personReID.identifyPerson(video, detection);
      // ID assignment is handled internally
    }
    
    // Clean up persons who haven't been seen recently
    personReID.cleanupInactivePersons();
    
    // Get currently active persons to draw
    const activePersons = personReID.getActivePersons();
    
    // Draw the centers with persistent IDs
    drawCenters(activePersons);
    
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