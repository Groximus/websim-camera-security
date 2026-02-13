<<<<<<< SEARCH
const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d", { willReadFrequently: false });
const lineToolBtn = document.getElementById("line-tool-btn");
const eraseToolBtn = document.getElementById("erase-tool-btn");
const topButtons = document.getElementById("top-buttons");
const counterContainerEl = document.getElementById("counter");
const newLineToolBtn = document.getElementById("new-line-tool-btn");
const deleteLineToolBtn = document.getElementById("delete-line-tool-btn");

<<<<<<< SEARCH
async function main() {
  await setupCamera();
  await tf.ready();
  await loadModel();

  setupLineToolManagement();
  setupLineTool();

<<<<<<< SEARCH
function resizeCanvas() {
  const dpr = window.devicePixelRatio || 1;

  if (!video.videoWidth || !video.videoHeight) return;

  overlay.width = video.videoWidth * dpr;
  overlay.height = video.videoHeight * dpr;

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

<<<<<<< SEARCH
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

<<<<<<< SEARCH
function drawCenters(predictions) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  const videoWidth = video.videoWidth;
  const videoHeight = video.videoHeight;
  if (!videoWidth || !videoHeight) return;