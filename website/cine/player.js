"use strict";

const byId = (id) => document.getElementById(id);
const scanSelect = byId("scan-select");
const overlaySelect = byId("overlay-select");
const playButton = byId("toggle-play");
const status = byId("player-status");
const errorMessage = byId("player-error");
const planes = [
  { name: "axial", axis: 2 },
  { name: "coronal", axis: 1 },
  { name: "sagittal", axis: 0 },
].map((plane) => ({
  ...plane,
  canvas: byId(plane.name + "-frame"),
  index: byId(plane.name + "-index"),
}));

let scan = null;
let volume = null;
let frameCount = 0;
let sceneRequest = null;
const playback = createCinePlayback(
  drawFrame,
  (playing) => {
    updateControls();
    status.textContent = playing ? "Playing" : "Paused";
  },
  (error) => showError("Playback paused. " + error.message),
);

async function request(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(typeof data.detail === "string" ? data.detail : "The local dashboard could not complete the request.");
  }
  return response;
}

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = !message;
}

function updateControls() {
  playButton.textContent = playback.playing ? "Pause" : "Play";
  playButton.disabled = !scan || frameCount < 2 || !!sceneRequest;
  overlaySelect.disabled = !scan || !!sceneRequest;
}

function clearFrames() {
  for (const { canvas, index } of planes) {
    canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
    index.textContent = "";
  }
}

function drawFrame(position) {
  const slices = volume.shape.map((size) => cineSliceIndex(position, frameCount, size));
  volume.draw(slices, { source: overlaySelect.value });
  for (const { axis, index } of planes) {
    index.textContent = `${volume.sourceIndex(axis, slices[axis]) + 1} / ${scan.shape[axis]}`;
  }
}

function play() {
  if (!scan || sceneRequest) return;
  showError("");
  playback.play();
}

function beginScene() {
  playback.pause();
  sceneRequest?.abort();
  sceneRequest = new AbortController();
  updateControls();
  showError("");
  return sceneRequest;
}

function finishScene(controller) {
  if (sceneRequest !== controller) return;
  sceneRequest = null;
  updateControls();
}

async function loadScan() {
  const option = scanSelect.selectedOptions[0];
  const controller = beginScene();
  const { signal } = controller;
  scan = null;
  volume = null;
  clearFrames();
  byId("scan-origin").textContent = "";
  byId("overlay-legend").hidden = true;
  status.textContent = "Loading scan…";
  try {
    const id = encodeURIComponent(option.value);
    const response = option.dataset.current
      ? await request(`/api/cases/${id}`, { signal })
      : await request(`/api/examples/${id}/load`, { method: "POST", signal });
    const loaded = await response.json();
    if (signal.aborted) return;
    status.textContent = "Buffering scan…";
    const canvases = [];
    for (const {axis, canvas} of planes) canvases[axis] = canvas;
    const loadedVolume = await loadCineVolume(loaded, canvases, signal);
    if (signal.aborted) return;
    const source = loaded.has_prediction ? "prediction" : "ct";
    const count = cineFrameCount(loadedVolume.shape);
    const first = Math.floor((count - 1) / 2);
    scan = loaded;
    volume = loadedVolume;
    frameCount = count;
    playback.reset(count, first);
    overlaySelect.querySelector('[value="prediction"]').disabled = !scan.has_prediction;
    overlaySelect.querySelector('[value="reference"]').disabled = !scan.has_reference;
    overlaySelect.value = source;
    drawFrame(first);
    byId("scan-origin").textContent = `${scan.name} · ${scan.prediction_origin}`;
    byId("overlay-legend").hidden = source === "ct";
    status.textContent = count > 1 ? "Paused" : "Single slice";
  } catch (error) {
    if (signal.aborted) return;
    status.textContent = "Scan unavailable";
    showError("Could not open this scan. " + error.message);
  } finally {
    finishScene(controller);
  }
}

function changeOverlay() {
  if (!scan) return;
  if (!playback.playing) drawFrame(playback.position);
  byId("overlay-legend").hidden = overlaySelect.value === "ct";
}

async function start() {
  try {
    const response = await request("/api/project");
    const project = await response.json();
    const options = project.examples.map(({ id }) => new Option(id, id));
    const current = new URLSearchParams(location.search).get("case");
    if (current) {
      const option = new Option("Dashboard scan", current);
      option.dataset.current = "true";
      options.unshift(option);
    }
    if (!options.length) {
      scanSelect.replaceChildren(new Option("No scans available"));
      status.textContent = "Load a CT in Scan workspace to begin.";
      return;
    }
    scanSelect.replaceChildren(...options);
    scanSelect.disabled = false;
    await loadScan();
  } catch (error) {
    status.textContent = "Dashboard unavailable";
    showError(error.message);
  }
}

playButton.addEventListener("click", () => playback.playing ? playback.pause() : play());
scanSelect.addEventListener("change", loadScan);
overlaySelect.addEventListener("change", changeOverlay);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) playback.pause();
});
start();
