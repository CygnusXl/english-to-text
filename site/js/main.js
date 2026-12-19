import { preparePage, cropLine, normalizeLine, createRecognizer, MAX_SIDE } from "./pipeline.js";
import { TextCorrector } from "./correct.js";

const $ = (id) => document.getElementById(id);
const tick = () => new Promise((r) => setTimeout(r, 0));

const state = { cv: null, ort: null, recognizer: null, corrector: null, bitmap: null, rotation: 0, rawLines: [], busy: false };

function setStatus(key, text, kind) {
  $("st-" + key).textContent = text;
  $("dot-" + key).className = "dot " + (kind || "");
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error("Could not load " + src));
    document.head.appendChild(s);
  });
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

// ---- start-up: load the three parts in parallel ----------------------------------------------

async function loadImageTools() {
  setStatus("cv", "loading…", "busy");
  await loadScript("vendor/opencv.js");
  let cv = window.cv;
  if (cv && typeof cv.then === "function") cv = await cv;
  if (!cv.Mat) await new Promise((resolve) => { cv.onRuntimeInitialized = resolve; });
  state.cv = cv;
  setStatus("cv", "ready", "ok");
}

async function loadRecognizer() {
  setStatus("model", "loading…", "busy");
  const metaResponse = await fetch("model/model.json");
  if (!metaResponse.ok) {
    setStatus("model", "no trained model added yet", "bad");
    $("no-model").hidden = false;
    return;
  }
  const meta = await metaResponse.json();
  await loadScript("vendor/ort.wasm.min.js");
  const ort = window.ort;
  ort.env.wasm.wasmPaths = new URL("vendor/", document.baseURI).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  state.ort = ort;
  const response = await fetch("model/model.onnx");
  if (!response.ok) throw new Error("model/model.onnx is missing");
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    if (total) setStatus("model", `downloading ${Math.round((100 * received) / total)}%`, "busy");
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) { bytes.set(c, offset); offset += c.length; }
  setStatus("model", "starting…", "busy");
  state.recognizer = await createRecognizer(ort, bytes, meta);
  setStatus("model", "ready", "ok");
}

async function loadDictionary() {
  setStatus("dict", "loading…", "busy");
  const response = await fetch("data/frequency_dictionary_en_82_765.txt");
  if (!response.ok) throw new Error("dictionary missing");
  state.corrector = new TextCorrector(await response.text());
  setStatus("dict", "ready", "ok");
}

function guard(name, key, fn) {
  return fn().catch((error) => {
    console.error(name, error);
    setStatus(key, "failed: " + error.message, "bad");
  });
}

const ready = Promise.all([
  guard("opencv", "cv", loadImageTools),
  guard("model", "model", loadRecognizer),
  guard("dictionary", "dict", loadDictionary),
]).then(updateRunButton);

function updateRunButton() {
  $("run").disabled = !(state.cv && state.bitmap) || state.busy;
}

// ---- choosing and showing the image ----------------------------------------------------------

async function loadFile(file) {
  showError("");
  $("sample-truth").hidden = true;
  if (!file || !file.type.startsWith("image/")) return showError("Please choose an image file (JPG, PNG, ...).");
  try {
    try {
      state.bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
    } catch {
      state.bitmap = await createImageBitmap(file);
    }
  } catch {
    return showError("This image could not be opened. Try a JPG or PNG.");
  }
  state.rotation = 0;
  $("preview-wrap").hidden = false;
  $("result-card").hidden = true;
  drawPreview();
  updateRunButton();
}

/** Draw the (rotated) image, scaled so the longest side is at most MAX_SIDE, onto the preview canvas. */
function drawPreview() {
  const bmp = state.bitmap;
  const quarter = state.rotation % 2 === 1;
  const srcW = quarter ? bmp.height : bmp.width;
  const srcH = quarter ? bmp.width : bmp.height;
  const scale = Math.min(1, MAX_SIDE / Math.max(srcW, srcH));
  const canvas = $("preview");
  canvas.width = Math.round(srcW * scale);
  canvas.height = Math.round(srcH * scale);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.save();
  ctx.translate(canvas.width / 2, canvas.height / 2);
  ctx.rotate((state.rotation * Math.PI) / 2);
  ctx.drawImage(bmp, (-bmp.width * scale) / 2, (-bmp.height * scale) / 2, bmp.width * scale, bmp.height * scale);
  ctx.restore();
}

$("file").addEventListener("change", (e) => { $("sample").value = ""; loadFile(e.target.files[0]); });
$("sample").addEventListener("change", async (e) => {
  const id = e.target.value;
  if (!id) return;
  try {
    const [img, txt] = await Promise.all([fetch(`samples/${id}.jpg`), fetch(`samples/${id}.txt`)]);
    if (!img.ok) throw new Error("missing sample");
    await loadFile(new File([await img.blob()], `${id}.jpg`, { type: "image/jpeg" }));
    if (txt.ok) { $("truth").textContent = (await txt.text()).trim(); $("sample-truth").hidden = false; }
  } catch {
    showError("The sample page could not be loaded.");
  }
});
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => loadFile(e.dataTransfer.files[0]));
$("rot-left").addEventListener("click", () => { state.rotation = (state.rotation + 3) % 4; drawPreview(); });
$("rot-right").addEventListener("click", () => { state.rotation = (state.rotation + 1) % 4; drawPreview(); });

// ---- reading the page ------------------------------------------------------------------------

function setProgress(percent, text) {
  $("progress-wrap").hidden = false;
  $("progress").value = percent;
  $("progress-text").textContent = text;
}

function grayToCanvas(cv, gray, boxes, canvas) {
  const rgba = new cv.Mat();
  cv.cvtColor(gray, rgba, cv.COLOR_GRAY2RGBA);
  canvas.width = gray.cols;
  canvas.height = gray.rows;
  const ctx = canvas.getContext("2d");
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba.data), gray.cols, gray.rows), 0, 0);
  rgba.delete();
  ctx.lineWidth = Math.max(2, gray.cols / 500);
  ctx.font = `${Math.max(14, Math.round(gray.cols / 70))}px sans-serif`;
  boxes.forEach((b, i) => {
    ctx.strokeStyle = "#d62828";
    ctx.fillStyle = "#d62828";
    ctx.strokeRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
    ctx.fillText(String(i + 1), b.x0, Math.max(14, b.y0 - 4));
  });
}

function renderText() {
  const fix = $("fix").checked && state.corrector;
  const lines = state.rawLines.map((l) => (fix ? state.corrector.fixText(l) : l));
  $("text").value = lines.join("\n");
}

async function run() {
  if (state.busy) return;
  state.busy = true;
  updateRunButton();
  showError("");
  $("result-card").hidden = true;
  const started = performance.now();
  let page = null;
  try {
    setProgress(2, "Cleaning and straightening the page…");
    await tick();
    const canvas = $("preview");
    const rgba = canvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, canvas.width, canvas.height).data;
    page = preparePage(state.cv, rgba, canvas.width, canvas.height);
    grayToCanvas(state.cv, page.gray, page.boxes, $("boxes"));
    const n = page.boxes.length;
    if (!n) throw new Error("No text lines were found. Try a clearer photo with dark ink on light paper.");
    $("result-card").hidden = false;

    if (!state.recognizer) {
      $("text").value = "";
      $("result-summary").textContent = `Found ${n} text line${n === 1 ? "" : "s"}, but no trained model is installed, so they cannot be read yet.`;
      setProgress(100, "Done (no recognizer).");
      return;
    }

    const inputs = page.boxes.map((box) => {
      const crop = cropLine(state.cv, page.gray, box);
      const arr = normalizeLine(state.cv, crop, state.recognizer.meta.img_w, state.recognizer.meta.img_h);
      crop.delete();
      return arr;
    });

    state.rawLines = [];
    const BATCH = 4;
    const readStart = performance.now();
    for (let i = 0; i < n; i += BATCH) {
      const done = i;
      const elapsed = (performance.now() - readStart) / 1000;
      const eta = done ? Math.round((elapsed / done) * (n - done)) : null;
      setProgress(5 + (90 * done) / n, `Reading line ${Math.min(done + 1, n)} of ${n}` + (eta !== null ? ` (about ${eta} s left)` : ""));
      await tick();
      state.rawLines.push(...(await state.recognizer.recognize(inputs.slice(i, i + BATCH))));
      renderText();
    }
    const seconds = Math.round((performance.now() - started) / 1000);
    $("result-summary").textContent = `Read ${n} line${n === 1 ? "" : "s"} in ${seconds} s. Check the text and fix any mistakes below.`;
    setProgress(100, "Done.");
  } catch (error) {
    console.error(error);
    showError(error.message || String(error));
  } finally {
    if (page) { page.gray.delete(); page.ink.delete(); }
    state.busy = false;
    updateRunButton();
  }
}

$("run").addEventListener("click", run);
$("fix").addEventListener("change", () => {
  if (!state.corrector) { $("fix").checked = false; return showError("The dictionary is not loaded."); }
  renderText();
});
$("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("text").value); $("copy").textContent = "Copied"; }
  catch { $("text").select(); document.execCommand("copy"); $("copy").textContent = "Copied"; }
  setTimeout(() => ($("copy").textContent = "Copy text"), 1500);
});
$("download").addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([$("text").value], { type: "text/plain" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: "handwriting.txt" });
  a.click();
  URL.revokeObjectURL(url);
});

// Handy for tests: lets a script wait until start-up has finished.
window.__ready = ready;
